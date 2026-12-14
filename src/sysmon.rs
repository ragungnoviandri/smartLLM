use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Live snapshot of host CPU, RAM, Network, and NVIDIA GPU (VRAM / temp / utilization).
#[derive(Debug, Clone, Default)]
pub struct SystemStats {
    pub cpu_percent: f32,
    pub ram_used_gb: f64,
    pub ram_total_gb: f64,
    pub ram_percent: f32,
    pub gpu_name: Option<String>,
    pub vram_used_gb: f64,
    pub vram_total_gb: f64,
    pub vram_percent: f32,
    pub gpu_temp_c: Option<u32>,
    pub gpu_util_percent: Option<u32>,
    pub net_rx_bps: f64,
    pub net_tx_bps: f64,
}

/// Formats a byte-per-second rate into `B/s`, `KB/s`, `MB/s`, or `GB/s`.
pub fn format_speed_bps(bps: f64) -> String {
    let bps = bps.max(0.0);
    if bps >= 1_073_741_824.0 {
        format!("{:.2} GB/s", bps / 1_073_741_824.0)
    } else if bps >= 1_048_576.0 {
        format!("{:.2} MB/s", bps / 1_048_576.0)
    } else if bps >= 1024.0 {
        format!("{:.1} KB/s", bps / 1024.0)
    } else {
        format!("{:.0} B/s", bps)
    }
}

#[cfg(target_os = "windows")]
mod win_impl {
    use std::ffi::{c_char, c_void, CStr};
    use std::mem::{size_of, transmute};
    use std::time::Instant;

    use super::SystemStats;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MibIfRow {
        wsz_name: [u16; 256],
        dw_index: u32,
        dw_type: u32,
        dw_mtu: u32,
        dw_speed: u32,
        dw_phys_addr_len: u32,
        b_phys_addr: [u8; 8],
        dw_admin_status: u32,
        dw_oper_status: u32,
        dw_last_change: u32,
        dw_in_octets: u32,
        dw_in_ucast_pkts: u32,
        dw_in_nucast_pkts: u32,
        dw_in_discards: u32,
        dw_in_errors: u32,
        dw_in_unknown_protos: u32,
        dw_out_octets: u32,
        dw_out_ucast_pkts: u32,
        dw_out_nucast_pkts: u32,
        dw_out_discards: u32,
        dw_out_errors: u32,
        dw_out_qlen: u32,
        dw_descr_len: u32,
        b_descr: [u8; 256],
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetIfTable(p_if_table: *mut u8, pdw_size: *mut u32, b_order: i32) -> u32;
    }

    fn read_net_octets() -> Option<(u32, u32)> {
        let mut buf_size: u32 = 0;
        // First call queries required buffer size.
        let _ = unsafe { GetIfTable(std::ptr::null_mut(), &mut buf_size, 0) };
        if buf_size < 4 {
            return None;
        }
        let mut buf = vec![0u8; buf_size as usize];
        let rc = unsafe { GetIfTable(buf.as_mut_ptr(), &mut buf_size, 0) };
        if rc != 0 {
            return None;
        }
        let num_entries = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let row_size = size_of::<MibIfRow>();
        let mut total_in: u32 = 0;
        let mut total_out: u32 = 0;
        for i in 0..num_entries {
            let offset = 4 + i * row_size;
            if offset + row_size > buf.len() {
                break;
            }
            // SAFETY: `offset + row_size <= buf.len()`; `read_unaligned` safely reads `MibIfRow`.
            let row = unsafe { std::ptr::read_unaligned(buf.as_ptr().add(offset) as *const MibIfRow) };
            // Skip software loopback (24) and inactive interfaces.
            if row.dw_type == 24 || row.dw_oper_status < 4 {
                continue;
            }
            total_in = total_in.wrapping_add(row.dw_in_octets);
            total_out = total_out.wrapping_add(row.dw_out_octets);
        }
        Some((total_in, total_out))
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn to_u64(self) -> u64 {
            ((self.high as u64) << 32) | (self.low as u64)
        }
    }

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetSystemTimes(
            lp_idle_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct NvmlUtilization {
        gpu: u32,
        memory: u32,
    }

    type NvmlInitFn = unsafe extern "C" fn() -> i32;
    type NvmlShutdownFn = unsafe extern "C" fn() -> i32;
    type NvmlDeviceByIndexFn = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
    type NvmlMemInfoFn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;
    type NvmlTempFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
    type NvmlUtilFn = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> i32;
    type NvmlNameFn = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;

    struct NvmlHandle {
        module: *mut c_void,
        device: *mut c_void,
        gpu_name: Option<String>,
        shutdown: NvmlShutdownFn,
        get_mem_info: NvmlMemInfoFn,
        get_temp: Option<NvmlTempFn>,
        get_util: Option<NvmlUtilFn>,
    }

    // SAFETY: `NvmlHandle` is owned exclusively by the single `SystemMonitor` background thread.
    unsafe impl Send for NvmlHandle {}

    impl NvmlHandle {
        fn try_load() -> Option<Self> {
            unsafe {
                let module = LoadLibraryA(c"nvml.dll".as_ptr());
                if module.is_null() {
                    return None;
                }
                let init_sym = GetProcAddress(module, c"nvmlInit_v2".as_ptr());
                let shutdown_sym = GetProcAddress(module, c"nvmlShutdown".as_ptr());
                let dev_sym = GetProcAddress(module, c"nvmlDeviceGetHandleByIndex_v2".as_ptr());
                let mem_sym = GetProcAddress(module, c"nvmlDeviceGetMemoryInfo".as_ptr());
                if init_sym.is_null()
                    || shutdown_sym.is_null()
                    || dev_sym.is_null()
                    || mem_sym.is_null()
                {
                    FreeLibrary(module);
                    return None;
                }

                let init: NvmlInitFn = transmute(init_sym);
                let shutdown: NvmlShutdownFn = transmute(shutdown_sym);
                let dev_by_idx: NvmlDeviceByIndexFn = transmute(dev_sym);
                let get_mem_info: NvmlMemInfoFn = transmute(mem_sym);

                if init() != 0 {
                    FreeLibrary(module);
                    return None;
                }

                let mut device: *mut c_void = std::ptr::null_mut();
                if dev_by_idx(0, &mut device) != 0 || device.is_null() {
                    shutdown();
                    FreeLibrary(module);
                    return None;
                }

                let temp_sym = GetProcAddress(module, c"nvmlDeviceGetTemperature".as_ptr());
                let get_temp = if temp_sym.is_null() {
                    None
                } else {
                    Some(transmute::<*mut c_void, NvmlTempFn>(temp_sym))
                };

                let util_sym = GetProcAddress(module, c"nvmlDeviceGetUtilizationRates".as_ptr());
                let get_util = if util_sym.is_null() {
                    None
                } else {
                    Some(transmute::<*mut c_void, NvmlUtilFn>(util_sym))
                };

                let name_sym = GetProcAddress(module, c"nvmlDeviceGetName".as_ptr());
                let gpu_name = if !name_sym.is_null() {
                    let get_name: NvmlNameFn = transmute(name_sym);
                    let mut buf = [0 as c_char; 96];
                    if get_name(device, buf.as_mut_ptr(), buf.len() as u32) == 0 {
                        CStr::from_ptr(buf.as_ptr())
                            .to_str()
                            .ok()
                            .map(str::to_string)
                    } else {
                        None
                    }
                } else {
                    None
                };

                Some(Self {
                    module,
                    device,
                    gpu_name,
                    shutdown,
                    get_mem_info,
                    get_temp,
                    get_util,
                })
            }
        }

        fn sample_into(&self, stats: &mut SystemStats) {
            stats.gpu_name = self.gpu_name.clone();
            let mut mem = NvmlMemory::default();
            // SAFETY: `self.device` is valid for the lifetime of `NvmlHandle`.
            if unsafe { (self.get_mem_info)(self.device, &mut mem) } == 0 && mem.total > 0 {
                const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                stats.vram_used_gb = mem.used as f64 / GIB;
                stats.vram_total_gb = mem.total as f64 / GIB;
                stats.vram_percent = ((mem.used as f64 / mem.total as f64) * 100.0) as f32;
            }
            if let Some(get_temp) = self.get_temp {
                let mut temp = 0u32;
                // NVML_TEMPERATURE_GPU = 0
                if unsafe { get_temp(self.device, 0, &mut temp) } == 0 {
                    stats.gpu_temp_c = Some(temp);
                }
            }
            if let Some(get_util) = self.get_util {
                let mut util = NvmlUtilization::default();
                if unsafe { get_util(self.device, &mut util) } == 0 {
                    stats.gpu_util_percent = Some(util.gpu);
                }
            }
        }
    }

    impl Drop for NvmlHandle {
        fn drop(&mut self) {
            unsafe {
                (self.shutdown)();
                FreeLibrary(self.module);
            }
        }
    }

    pub struct PlatformSampler {
        prev_cpu: Option<(u64, u64, u64)>,
        prev_net: Option<(u32, u32, Instant)>,
        nvml: Option<NvmlHandle>,
    }

    impl PlatformSampler {
        pub fn new() -> Self {
            let mut s = Self {
                prev_cpu: None,
                prev_net: read_net_octets().map(|(rx, tx)| (rx, tx, Instant::now())),
                nvml: NvmlHandle::try_load(),
            };
            // Prime CPU times so the next sample has a valid delta.
            let _ = s.read_cpu_percent();
            s
        }

        fn read_cpu_percent(&mut self) -> f32 {
            let mut idle = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
                return 0.0;
            }
            let curr = (idle.to_u64(), kernel.to_u64(), user.to_u64());
            let pct = if let Some((p_idle, p_kern, p_user)) = self.prev_cpu {
                let d_idle = curr.0.saturating_sub(p_idle);
                let d_kern = curr.1.saturating_sub(p_kern);
                let d_user = curr.2.saturating_sub(p_user);
                let total = d_kern.saturating_add(d_user);
                if total == 0 {
                    0.0
                } else {
                    let busy = total.saturating_sub(d_idle);
                    ((busy as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32
                }
            } else {
                0.0
            };
            self.prev_cpu = Some(curr);
            pct
        }

        pub fn sample(&mut self) -> SystemStats {
            let mut stats = SystemStats {
                cpu_percent: self.read_cpu_percent(),
                ..Default::default()
            };

            let mut mem = MemoryStatusEx {
                dw_length: size_of::<MemoryStatusEx>() as u32,
                dw_memory_load: 0,
                ull_total_phys: 0,
                ull_avail_phys: 0,
                ull_total_page_file: 0,
                ull_avail_page_file: 0,
                ull_total_virtual: 0,
                ull_avail_virtual: 0,
                ull_avail_extended_virtual: 0,
            };
            if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ull_total_phys > 0 {
                const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                let used = mem.ull_total_phys.saturating_sub(mem.ull_avail_phys);
                stats.ram_total_gb = mem.ull_total_phys as f64 / GIB;
                stats.ram_used_gb = used as f64 / GIB;
                stats.ram_percent = ((used as f64 / mem.ull_total_phys as f64) * 100.0) as f32;
            }

            if let Some(nvml) = &self.nvml {
                nvml.sample_into(&mut stats);
            }

            if let Some((rx, tx)) = read_net_octets() {
                let now = Instant::now();
                if let Some((prev_rx, prev_tx, prev_t)) = self.prev_net {
                    let dt = now.duration_since(prev_t).as_secs_f64();
                    if dt > 0.05 {
                        stats.net_rx_bps = rx.wrapping_sub(prev_rx) as f64 / dt;
                        stats.net_tx_bps = tx.wrapping_sub(prev_tx) as f64 / dt;
                    }
                }
                self.prev_net = Some((rx, tx, now));
            }

            stats
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod win_impl {
    use super::SystemStats;

    pub struct PlatformSampler;

    impl PlatformSampler {
        pub fn new() -> Self {
            Self
        }

        pub fn sample(&mut self) -> SystemStats {
            SystemStats::default()
        }
    }
}

/// Lightweight background monitor polling CPU, RAM, and NVIDIA VRAM/temperature.
pub struct SystemMonitor {
    latest: Arc<Mutex<SystemStats>>,
    stop: Arc<AtomicBool>,
}

impl SystemMonitor {
    /// Starts a background polling thread that updates `SystemStats` every `interval`.
    pub fn start(interval: Duration) -> Self {
        let mut sampler = win_impl::PlatformSampler::new();
        let initial = sampler.sample();
        let latest = Arc::new(Mutex::new(initial));
        let stop = Arc::new(AtomicBool::new(false));

        let latest_bg = Arc::clone(&latest);
        let stop_bg = Arc::clone(&stop);

        thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                thread::sleep(interval);
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let next = sampler.sample();
                if let Ok(mut guard) = latest_bg.lock() {
                    *guard = next;
                }
            }
        });

        Self { latest, stop }
    }

    /// Returns the most recently sampled `SystemStats`.
    pub fn snapshot(&self) -> SystemStats {
        self.latest
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl Drop for SystemMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sysmon_reads_system_memory() {
        let mon = SystemMonitor::start(Duration::from_secs(5));
        let snap = mon.snapshot();
        #[cfg(target_os = "windows")]
        {
            assert!(snap.ram_total_gb > 0.0, "expected positive system RAM");
            assert!(snap.ram_used_gb >= 0.0 && snap.ram_used_gb <= snap.ram_total_gb + 0.1);
            assert!((0.0..=100.0).contains(&snap.cpu_percent));
        }
        #[cfg(not(target_os = "windows"))]
        let _ = snap;
    }
}
