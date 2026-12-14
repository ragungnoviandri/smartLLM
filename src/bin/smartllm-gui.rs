#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::env;
use std::path::{Path, PathBuf};

#[cfg(target_os = "windows")]
mod single_instance {
    use std::ffi::c_void;

    const ERROR_ALREADY_EXISTS: u32 = 183;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            lp_mutex_attributes: *mut c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn GetLastError() -> u32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn IsWindow(hwnd: isize) -> i32;
        fn IsIconic(hwnd: isize) -> i32;
        fn ShowWindow(hwnd: isize, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: isize) -> i32;
    }

    pub struct SingleInstanceGuard {
        handle: *mut c_void,
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `CreateMutexW`.
                unsafe {
                    CloseHandle(self.handle);
                }
            }
        }
    }

    /// Acquires a named OS mutex. If another instance is already running, brings its window
    /// to the foreground (even if hidden in the system tray) and returns `None`.
    pub fn acquire_or_focus_existing() -> Option<SingleInstanceGuard> {
        let mut name_utf16: Vec<u16> = "Local\\smartLLM_SingleInstance_Mutex"
            .encode_utf16()
            .collect();
        name_utf16.push(0);

        // SAFETY: Valid null-terminated UTF-16 mutex name.
        let handle = unsafe { CreateMutexW(std::ptr::null_mut(), 0, name_utf16.as_ptr()) };
        if handle.is_null() {
            return Some(SingleInstanceGuard { handle });
        }

        let last_err = unsafe { GetLastError() };
        if last_err == ERROR_ALREADY_EXISTS {
            if let Some(hwnd) = smart_llm::gui::load_running_hwnd() {
                unsafe {
                    if IsWindow(hwnd) != 0 {
                        let cmd = if IsIconic(hwnd) != 0 {
                            SW_RESTORE
                        } else {
                            SW_SHOW
                        };
                        ShowWindow(hwnd, cmd);
                        SetForegroundWindow(hwnd);
                    }
                }
            }
            unsafe {
                CloseHandle(handle);
            }
            return None;
        }

        Some(SingleInstanceGuard { handle })
    }
}

fn main() -> eframe::Result<()> {
    #[cfg(target_os = "windows")]
    let _instance_guard = match single_instance::acquire_or_focus_existing() {
        Some(g) => g,
        None => return Ok(()),
    };

    tracing_subscriber::fmt::init();

    // Ensure `assets/smartllm.ico` exists on disk for desktop shortcuts / Windows resources.
    let ico_path = Path::new("assets/smartllm.ico");
    if !ico_path.exists() {
        let _ = smart_llm::gui::icon::write_ico_file(ico_path);
    }

    let mut manifest: Option<PathBuf> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--manifest" {
            if let Some(p) = args.next() {
                manifest = Some(PathBuf::from(p));
            }
        }
    }

    smart_llm::gui::run_gui(manifest)
}
