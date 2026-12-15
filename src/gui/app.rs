use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(not(target_os = "windows"))]
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{self, Color32, RichText, Stroke, ViewportCommand};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::catalog::{
    self, CatalogEvent, CatalogModel, DownloadProgress, HfSearchItem, LocalModelEntry,
    LocalModelStatus,
};
use crate::memory::pinned_pool::{PinnedPool, PinnedPoolConfig};
use crate::memory::sharder::{generate_dummy_moe_shards, Tier3ShardStore};
use crate::memory::{ShardKey, ShardKind, MIN_ALIGNMENT_BYTES};
use crate::metrics::MetricsCollector;
use crate::sysmon::{format_speed_bps, SystemMonitor};

use super::{
    icon, load_app_settings, save_app_settings, save_running_hwnd, save_window_state, AppSettings,
    WindowState,
};

#[cfg(target_os = "windows")]
mod win32_tray {
    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;

    #[link(name = "user32")]
    extern "system" {
        fn ShowWindow(hwnd: isize, n_cmd_show: i32) -> i32;
        fn SetForegroundWindow(hwnd: isize) -> i32;
        fn IsWindowVisible(hwnd: isize) -> i32;
        fn IsIconic(hwnd: isize) -> i32;
    }

    pub fn is_visible(hwnd: isize) -> bool {
        if hwnd == 0 {
            return true;
        }
        // SAFETY: `hwnd` is a valid top-level Win32 window handle obtained from `CreationContext`.
        unsafe { IsWindowVisible(hwnd) != 0 && IsIconic(hwnd) == 0 }
    }

    pub fn show_and_focus(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        // SAFETY: Direct Win32 window visibility/focus calls bypass eframe's dormant hidden loop.
        unsafe {
            let cmd = if IsIconic(hwnd) != 0 {
                SW_RESTORE
            } else {
                SW_SHOW
            };
            ShowWindow(hwnd, cmd);
            SetForegroundWindow(hwnd);
        }
    }

    pub fn hide(hwnd: isize) {
        if hwnd == 0 {
            return;
        }
        // SAFETY: Direct Win32 `SW_HIDE` hides the window without freezing the event loop for future `ShowWindow`.
        unsafe {
            ShowWindow(hwnd, SW_HIDE);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Dashboard,
    Chat,
    Library,
    Catalog,
}

#[derive(Debug, Clone)]
struct ChatMessage {
    is_user: bool,
    content: String,
    meta: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CatalogSizeFilter {
    #[default]
    All,
    Under2Gb,
    Under8Gb,
    Under20Gb,
    Over20Gb,
}

impl CatalogSizeFilter {
    fn label(self) -> &'static str {
        match self {
            Self::All => "Semua Ukuran",
            Self::Under2Gb => "≤ 2 GB (Super Ringan)",
            Self::Under8Gb => "≤ 8 GB (Muat 8 GB VRAM)",
            Self::Under20Gb => "≤ 20 GB (Hybrid RAM)",
            Self::Over20Gb => "> 20 GB (Model Besar)",
        }
    }

    fn matches(self, size_gb: f64) -> bool {
        if self == Self::All {
            return true;
        }
        if size_gb <= 0.0 {
            return false;
        }
        match self {
            Self::All => true,
            Self::Under2Gb => size_gb <= 2.0,
            Self::Under8Gb => size_gb <= 8.0,
            Self::Under20Gb => size_gb <= 20.0,
            Self::Over20Gb => size_gb > 20.0,
        }
    }
}

#[derive(Debug, Clone)]
enum ChatStreamEvent {
    Token(String),
    Done(Result<crate::engine::model_runner::GenerationResult, String>),
}

#[derive(Debug, Clone, Copy)]
enum TrayCommand {
    ShownFromTray,
    HiddenToTray,
    LoadDummy,
    Quit,
}

fn round_up_alignment(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value.max(align)
    } else {
        value + (align - rem)
    }
}

#[cfg(target_os = "windows")]
mod win32_time {
    #[repr(C)]
    #[derive(Default)]
    struct SystemTimeWin {
        w_year: u16,
        w_month: u16,
        w_day_of_week: u16,
        w_day: u16,
        w_hour: u16,
        w_minute: u16,
        w_second: u16,
        w_milliseconds: u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(lp_system_time: *mut SystemTimeWin);
    }

    pub fn local_hms() -> (u16, u16, u16) {
        let mut st = SystemTimeWin::default();
        // SAFETY: `st` is a stack-allocated Win32 `SYSTEMTIME` struct passed by valid mutable pointer.
        unsafe {
            GetLocalTime(&mut st);
        }
        (st.w_hour, st.w_minute, st.w_second)
    }
}

fn short_timestamp() -> String {
    #[cfg(target_os = "windows")]
    {
        let (h, m, s) = win32_time::local_hms();
        return format!("{h:02}:{m:02}:{s:02}");
    }
    #[cfg(not(target_os = "windows"))]
    {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() % 86_400)
            .unwrap_or(0);
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        format!("{h:02}:{m:02}:{s:02}")
    }
}

fn friendly_shard_label(key: ShardKey) -> String {
    match (key.kind, key.expert_id) {
        (ShardKind::RoutedExpert, Some(eid)) => format!("Layer {} • Expert #{eid}", key.layer_id),
        (ShardKind::RoutedExpert, None) => format!("Layer {} • Expert", key.layer_id),
        (ShardKind::Attention, _) => format!("Layer {} • Attention", key.layer_id),
        (ShardKind::Router, _) => format!("Layer {} • Router", key.layer_id),
        (ShardKind::Norm, _) => format!("Layer {} • Norm", key.layer_id),
        (ShardKind::SharedExpert, _) => format!("Layer {} • Shared Expert", key.layer_id),
        (ShardKind::DenseLayer, _) => format!("Layer {} • Dense", key.layer_id),
        (ShardKind::Embedding, _) => "Embedding".to_string(),
        (ShardKind::LmHead, _) => "LM Head".to_string(),
    }
}

fn compact_shard_label(key: ShardKey) -> String {
    match (key.kind, key.expert_id) {
        (ShardKind::RoutedExpert, Some(eid)) => format!("L{} • Exp {eid}", key.layer_id),
        (ShardKind::RoutedExpert, None) => format!("L{} • Exp", key.layer_id),
        (ShardKind::Attention, _) => format!("L{} • Attn", key.layer_id),
        (ShardKind::Router, _) => format!("L{} • Router", key.layer_id),
        (ShardKind::Norm, _) => format!("L{} • Norm", key.layer_id),
        (ShardKind::SharedExpert, _) => format!("L{} • Shared", key.layer_id),
        (ShardKind::DenseLayer, _) => format!("L{} • Dense", key.layer_id),
        (ShardKind::Embedding, _) => "Embed".to_string(),
        (ShardKind::LmHead, _) => "Head".to_string(),
    }
}

fn extract_win32_hwnd(handle_source: &impl HasWindowHandle) -> isize {
    if let Ok(wh) = handle_source.window_handle() {
        if let RawWindowHandle::Win32(win32) = wh.as_raw() {
            return win32.hwnd.get();
        }
    }
    0
}

const MAX_CONCURRENT_DOWNLOADS: usize = 2;
const MAX_DOWNLOAD_QUEUE: usize = 5;

struct ActiveDownload {
    repo: String,
    progress: DownloadProgress,
    cancel: Arc<AtomicBool>,
    started_at: Instant,
}

fn format_elapsed(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

struct TrayStatusItems {
    header: MenuItem,
    cpu: MenuItem,
    ram: MenuItem,
    vram: MenuItem,
    net: MenuItem,
    cache: MenuItem,
}

pub struct SmartLlmGuiApp {
    tray_icon: Option<TrayIcon>,
    tray_status: TrayStatusItems,
    tray_rx: mpsc::Receiver<TrayCommand>,
    hwnd: Arc<AtomicIsize>,
    is_visible: Arc<AtomicBool>,
    quit_requested: Arc<AtomicBool>,
    egui_ctx_slot: Arc<Mutex<Option<egui::Context>>>,

    sysmon: SystemMonitor,
    last_tray_refresh: Instant,
    last_window_state: Option<WindowState>,

    manifest_input: String,
    num_slots: usize,
    decay_gamma: f64,
    sim_step: u64,

    metrics: Arc<MetricsCollector>,
    store: Option<Tier3ShardStore>,
    pool: Option<PinnedPool>,
    logs: Vec<String>,
    server_logs: Vec<String>,
    server_log_tx: mpsc::Sender<String>,
    server_log_rx: mpsc::Receiver<String>,

    active_tab: ActiveTab,
    catalog_models: Vec<CatalogModel>,
    download_root_dir: String,
    hf_search_query: String,
    catalog_size_filter: CatalogSizeFilter,
    hf_search_busy: bool,
    hf_search_results: Vec<HfSearchItem>,
    hf_search_status: Option<(String, bool)>,
    catalog_tx: mpsc::Sender<CatalogEvent>,
    catalog_rx: mpsc::Receiver<CatalogEvent>,
    active_downloads: Vec<ActiveDownload>,
    last_download_progress: HashMap<String, DownloadProgress>,
    download_queue: VecDeque<String>,
    sharding_busy: bool,
    catalog_status: Option<(String, bool, Instant)>,
    local_library: Vec<LocalModelEntry>,
    confirm_delete_path: Option<PathBuf>,
    start_in_tray: bool,
    pending_hide_on_start: bool,
    server_port: u16,
    vram_budget_gb: f32,
    ram_budget_gb: f32,
    compute_backend: crate::engine::model_runner::ComputeBackend,
    auto_start_server: bool,
    server_child: Option<std::process::Child>,

    chat_messages: Vec<ChatMessage>,
    chat_input: String,
    chat_max_tokens: usize,
    chat_temperature: f32,
    last_tok_per_sec: f32,
    chat_busy: bool,
    chat_cancel: Arc<AtomicBool>,
    chat_tx: mpsc::Sender<ChatStreamEvent>,
    chat_rx: mpsc::Receiver<ChatStreamEvent>,
}

impl SmartLlmGuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_manifest: Option<PathBuf>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(11, 17, 32);
        visuals.window_fill = Color32::from_rgb(15, 23, 42);
        visuals.extreme_bg_color = Color32::from_rgb(8, 13, 25);
        visuals.selection.bg_fill = Color32::from_rgb(14, 116, 144);
        cc.egui_ctx.set_visuals(visuals);

        let initial_hwnd = extract_win32_hwnd(cc);
        save_running_hwnd(initial_hwnd);
        let hwnd = Arc::new(AtomicIsize::new(initial_hwnd));
        let is_visible = Arc::new(AtomicBool::new(true));
        let quit_requested = Arc::new(AtomicBool::new(false));
        let egui_ctx_slot = Arc::new(Mutex::new(Some(cc.egui_ctx.clone())));
        let (tray_tx, tray_rx) = mpsc::channel();

        let (tray_icon, tray_status, tray_status_log) = Self::init_tray(
            &tray_tx,
            &hwnd,
            &is_visible,
            &quit_requested,
            &egui_ctx_slot,
        );

        let settings = load_app_settings();
        let manifest_input = initial_manifest
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| settings.last_manifest_path.clone());

        let (catalog_tx, catalog_rx) = mpsc::channel();
        let (chat_tx, chat_rx) = mpsc::channel();
        let (server_log_tx, server_log_rx) = mpsc::channel();
        let catalog_models =
            match catalog::load_catalog(Some(Path::new("catalog/models_catalog.json"))) {
                Ok(cat) => cat.models,
                Err(_) => Vec::new(),
            };
        let active_tab = match settings.last_tab.as_str() {
            "chat" => ActiveTab::Chat,
            "library" => ActiveTab::Library,
            "catalog" => ActiveTab::Catalog,
            _ => ActiveTab::Dashboard,
        };
        let local_library = catalog::scan_local_library(Path::new(&settings.download_root_dir));

        let mut app = Self {
            tray_icon,
            tray_status,
            tray_rx,
            hwnd,
            is_visible,
            quit_requested,
            egui_ctx_slot,
            sysmon: SystemMonitor::start(Duration::from_secs(2)),
            last_tray_refresh: Instant::now() - Duration::from_secs(10),
            last_window_state: None,
            manifest_input,
            num_slots: settings.num_slots,
            decay_gamma: settings.decay_gamma,
            sim_step: 0,
            metrics: Arc::new(MetricsCollector::new()),
            store: None,
            pool: None,
            logs: vec![
                tray_status_log,
                format!(
                    "[{}] Mulai cepat: klik '1. Buat & Muat Model Uji (Dummy)', lalu '2. Jalankan Simulasi 50 Token'.",
                    short_timestamp()
                ),
            ],
            active_tab,
            catalog_models,
            download_root_dir: settings.download_root_dir,
            hf_search_query: settings.hf_search_query,
            catalog_size_filter: CatalogSizeFilter::All,
            hf_search_busy: false,
            hf_search_results: Vec::new(),
            hf_search_status: None,
            catalog_tx,
            catalog_rx,
            active_downloads: Vec::new(),
            last_download_progress: HashMap::new(),
            download_queue: VecDeque::new(),
            sharding_busy: false,
            catalog_status: None,
            local_library,
            confirm_delete_path: None,
            start_in_tray: settings.start_in_tray,
            pending_hide_on_start: settings.start_in_tray,
            server_port: settings.server_port,
            vram_budget_gb: settings.vram_budget_gb,
            ram_budget_gb: settings.ram_budget_gb,
            compute_backend: settings.compute_backend,
            auto_start_server: settings.auto_start_server,
            server_child: None,
            server_logs: vec![format!(
                "[{}] API Server belum aktif. Klik 'Start Server' di atas untuk melihat log live.",
                short_timestamp()
            )],
            server_log_tx,
            server_log_rx,
            chat_messages: vec![ChatMessage {
                is_user: false,
                content: "Halo! Muat model nyata (misalnya SmolLM2-135M-Instruct dari Library Lokal) lalu kirim pesan di bawah untuk inferensi AI nyata (atau gunakan Dummy MoE untuk simulasi cache).".to_string(),
                meta: Some("System • Fase 3 Ready".to_string()),
            }],
            chat_input: String::new(),
            chat_max_tokens: 32,
            chat_temperature: 0.7,
            last_tok_per_sec: 0.0,
            chat_busy: false,
            chat_cancel: Arc::new(AtomicBool::new(false)),
            chat_tx,
            chat_rx,
        };

        if let Some(path) = initial_manifest {
            app.load_manifest_from_path(path);
        } else {
            let saved_manifest = PathBuf::from(&app.manifest_input);
            if saved_manifest.is_file() {
                app.load_manifest_from_path(saved_manifest);
            }
        }

        if app.start_in_tray && app.hwnd.load(Ordering::Relaxed) != 0 {
            Self::hide_window_to_tray(&app.hwnd, &app.is_visible, &app.egui_ctx_slot);
            app.pending_hide_on_start = false;
        }

        if app.auto_start_server {
            app.start_server();
        }
        app
    }

    fn show_window_from_tray(
        hwnd_ref: &Arc<AtomicIsize>,
        is_visible: &Arc<AtomicBool>,
        ctx_slot: &Arc<Mutex<Option<egui::Context>>>,
    ) {
        is_visible.store(true, Ordering::Relaxed);
        #[cfg(target_os = "windows")]
        {
            win32_tray::show_and_focus(hwnd_ref.load(Ordering::Relaxed));
        }
        #[cfg(not(target_os = "windows"))]
        let _ = hwnd_ref;

        if let Ok(guard) = ctx_slot.lock() {
            if let Some(ctx) = guard.as_ref() {
                #[cfg(not(target_os = "windows"))]
                {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                }
                ctx.request_repaint();
            }
        }
    }

    fn hide_window_to_tray(
        hwnd_ref: &Arc<AtomicIsize>,
        is_visible: &Arc<AtomicBool>,
        ctx_slot: &Arc<Mutex<Option<egui::Context>>>,
    ) {
        is_visible.store(false, Ordering::Relaxed);
        #[cfg(target_os = "windows")]
        {
            win32_tray::hide(hwnd_ref.load(Ordering::Relaxed));
            let _ = ctx_slot;
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = hwnd_ref;
            if let Ok(guard) = ctx_slot.lock() {
                if let Some(ctx) = guard.as_ref() {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(false));
                }
            }
        }
    }

    fn init_tray(
        tray_tx: &mpsc::Sender<TrayCommand>,
        hwnd: &Arc<AtomicIsize>,
        is_visible: &Arc<AtomicBool>,
        quit_requested: &Arc<AtomicBool>,
        egui_ctx_slot: &Arc<Mutex<Option<egui::Context>>>,
    ) -> (Option<TrayIcon>, TrayStatusItems, String) {
        let menu = Menu::new();
        let info_header = MenuItem::new("● smartLLM — Siap", false, None);
        let info_cpu = MenuItem::new("CPU   : --%", false, None);
        let info_ram = MenuItem::new("RAM   : -- / -- GB", false, None);
        let info_vram = MenuItem::new("VRAM  : -- / -- GB", false, None);
        let info_net = MenuItem::new("Net   : ↓ 0 B/s • ↑ 0 B/s", false, None);
        let info_cache = MenuItem::new("Cache : Hit-Rate 0.0%", false, None);

        let show_item = MenuItem::new("Tampilkan Dashboard", true, None);
        let hide_item = MenuItem::new("Sembunyikan ke Tray", true, None);
        let dummy_item = MenuItem::new("Buat & Muat Model Uji (Dummy)", true, None);
        let quit_item = MenuItem::new("Keluar (Quit smartLLM)", true, None);

        let _ = menu.append(&info_header);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&info_cpu);
        let _ = menu.append(&info_ram);
        let _ = menu.append(&info_vram);
        let _ = menu.append(&info_net);
        let _ = menu.append(&info_cache);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&show_item);
        let _ = menu.append(&hide_item);
        let _ = menu.append(&dummy_item);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&quit_item);

        let show_id = show_item.id().clone();
        let hide_id = hide_item.id().clone();
        let dummy_id = dummy_item.id().clone();
        let quit_id = quit_item.id().clone();

        let tray_res: Result<TrayIcon, String> = icon::build_tray_icon()
            .map_err(|e| e.to_string())
            .and_then(|ic| {
                TrayIconBuilder::new()
                    .with_menu(Box::new(menu))
                    .with_menu_on_left_click(false)
                    .with_tooltip("smartLLM — Klik kiri: Buka/Tutup | Klik kanan: Menu")
                    .with_icon(ic)
                    .build()
                    .map_err(|e| e.to_string())
            });

        // Handle tray icon left-click directly via Win32 HWND (menu opens only on right-click).
        let click_tx = tray_tx.clone();
        let click_hwnd = Arc::clone(hwnd);
        let click_visible = Arc::clone(is_visible);
        let click_ctx = Arc::clone(egui_ctx_slot);
        TrayIconEvent::set_event_handler(Some(move |event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                #[cfg(target_os = "windows")]
                let currently_visible = win32_tray::is_visible(click_hwnd.load(Ordering::Relaxed));
                #[cfg(not(target_os = "windows"))]
                let currently_visible = click_visible.load(Ordering::Relaxed);

                if currently_visible {
                    Self::hide_window_to_tray(&click_hwnd, &click_visible, &click_ctx);
                    let _ = click_tx.send(TrayCommand::HiddenToTray);
                } else {
                    Self::show_window_from_tray(&click_hwnd, &click_visible, &click_ctx);
                    let _ = click_tx.send(TrayCommand::ShownFromTray);
                }
            }
        }));

        // Handle tray context menu selections.
        let menu_tx = tray_tx.clone();
        let menu_hwnd = Arc::clone(hwnd);
        let menu_visible = Arc::clone(is_visible);
        let menu_quit = Arc::clone(quit_requested);
        let menu_ctx = Arc::clone(egui_ctx_slot);
        MenuEvent::set_event_handler(Some(Arc::new(move |event: tray_icon::menu::MenuEvent| {
            if event.id == show_id {
                Self::show_window_from_tray(&menu_hwnd, &menu_visible, &menu_ctx);
                let _ = menu_tx.send(TrayCommand::ShownFromTray);
            } else if event.id == hide_id {
                Self::hide_window_to_tray(&menu_hwnd, &menu_visible, &menu_ctx);
                let _ = menu_tx.send(TrayCommand::HiddenToTray);
            } else if event.id == dummy_id {
                Self::show_window_from_tray(&menu_hwnd, &menu_visible, &menu_ctx);
                let _ = menu_tx.send(TrayCommand::LoadDummy);
            } else if event.id == quit_id {
                menu_quit.store(true, Ordering::Relaxed);
                Self::show_window_from_tray(&menu_hwnd, &menu_visible, &menu_ctx);
                let _ = menu_tx.send(TrayCommand::Quit);
                if let Ok(guard) = menu_ctx.lock() {
                    if let Some(ctx) = guard.as_ref() {
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                        ctx.request_repaint();
                    }
                }
            }
        })));

        let tray_status = TrayStatusItems {
            header: info_header,
            cpu: info_cpu,
            ram: info_ram,
            vram: info_vram,
            net: info_net,
            cache: info_cache,
        };

        match tray_res {
            Ok(tray) => (
                Some(tray),
                tray_status,
                format!(
                    "[{}] Ikon system tray aktif (klik kiri: Buka/Tutup | klik kanan: Monitor & Menu).",
                    short_timestamp()
                ),
            ),
            Err(err) => (
                None,
                tray_status,
                format!(
                    "[{}] Peringatan: gagal membuat tray icon ({err}).",
                    short_timestamp()
                ),
            ),
        }
    }

    fn persist_settings(&self) {
        save_app_settings(&AppSettings {
            download_root_dir: self.download_root_dir.clone(),
            last_manifest_path: self.manifest_input.clone(),
            num_slots: self.num_slots,
            decay_gamma: self.decay_gamma,
            start_in_tray: self.start_in_tray,
            last_tab: match self.active_tab {
                ActiveTab::Dashboard => "dashboard".to_string(),
                ActiveTab::Chat => "chat".to_string(),
                ActiveTab::Library => "library".to_string(),
                ActiveTab::Catalog => "catalog".to_string(),
            },
            hf_search_query: self.hf_search_query.clone(),
            server_port: self.server_port,
            vram_budget_gb: self.vram_budget_gb,
            ram_budget_gb: self.ram_budget_gb,
            compute_backend: self.compute_backend,
            auto_start_server: self.auto_start_server,
        });
    }

    fn is_server_running(&mut self) -> bool {
        if let Some(child) = self.server_child.as_mut() {
            match child.try_wait() {
                Ok(None) => return true,
                _ => {
                    self.server_child = None;
                    return false;
                }
            }
        }
        false
    }

    fn start_server(&mut self) {
        if self.is_server_running() {
            self.set_catalog_status("Server sudah berjalan.", false);
            return;
        }
        let exe_name = if cfg!(target_os = "windows") {
            "smart_llm.exe"
        } else {
            "smart_llm"
        };
        let server_exe = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join(exe_name)))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| PathBuf::from(exe_name));

        let mut cmd = std::process::Command::new(&server_exe);
        let backend_arg = match self.compute_backend {
            crate::engine::model_runner::ComputeBackend::Auto => "auto",
            crate::engine::model_runner::ComputeBackend::Cuda => "cuda",
            crate::engine::model_runner::ComputeBackend::Hybrid => "hybrid",
            crate::engine::model_runner::ComputeBackend::CpuOnly => "cpu",
        };
        cmd.arg("--serve")
            .arg("--port")
            .arg(self.server_port.to_string())
            .arg("--vram-gb")
            .arg(format!("{:.1}", self.vram_budget_gb))
            .arg("--ram-gb")
            .arg(format!("{:.1}", self.ram_budget_gb))
            .arg("--backend")
            .arg(backend_arg)
            .arg("--models-dir")
            .arg(self.download_root_dir.trim());
        if Path::new(self.manifest_input.trim()).is_file() {
            cmd.arg("--manifest").arg(self.manifest_input.trim());
        }
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                if let Some(stdout) = child.stdout.take() {
                    let tx = self.server_log_tx.clone();
                    let ctx_slot = Arc::clone(&self.egui_ctx_slot);
                    std::thread::spawn(move || {
                        use std::io::{BufRead, BufReader};
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            let _ = tx.send(format!("[{}] {line}", short_timestamp()));
                            if let Ok(g) = ctx_slot.lock() {
                                if let Some(c) = g.as_ref() {
                                    c.request_repaint();
                                }
                            }
                        }
                    });
                }
                if let Some(stderr) = child.stderr.take() {
                    let tx = self.server_log_tx.clone();
                    let ctx_slot = Arc::clone(&self.egui_ctx_slot);
                    std::thread::spawn(move || {
                        use std::io::{BufRead, BufReader};
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            let _ = tx.send(format!("[{}] [ERR] {line}", short_timestamp()));
                            if let Ok(g) = ctx_slot.lock() {
                                if let Some(c) = g.as_ref() {
                                    c.request_repaint();
                                }
                            }
                        }
                    });
                }
                self.server_child = Some(child);
                let msg = format!(
                    "API Server aktif di http://127.0.0.1:{} (VRAM {:.1} GB • RAM {:.1} GB).",
                    self.server_port, self.vram_budget_gb, self.ram_budget_gb
                );
                self.set_catalog_status(msg.clone(), false);
                self.push_log(msg);
            }
            Err(err) => {
                let msg = format!("Gagal menjalankan '{}': {err}", server_exe.display());
                self.set_catalog_status(msg.clone(), true);
                self.push_log(msg);
            }
        }
    }

    fn stop_server(&mut self) {
        if let Some(mut child) = self.server_child.take() {
            let _ = child.kill();
            let _ = child.wait();
            let msg = "API Server dihentikan.";
            self.set_catalog_status(msg, false);
            self.push_log(msg);
        }
    }

    fn restart_server(&mut self) {
        self.stop_server();
        self.start_server();
    }

    fn set_catalog_status(&mut self, msg: impl Into<String>, is_err: bool) {
        self.catalog_status = Some((msg.into(), is_err, Instant::now()));
    }

    fn refresh_local_library(&mut self) {
        self.local_library = catalog::scan_local_library(Path::new(self.download_root_dir.trim()));
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        self.logs
            .push(format!("[{}] {}", short_timestamp(), msg.into()));
        if self.logs.len() > 200 {
            let excess = self.logs.len() - 200;
            self.logs.drain(0..excess);
        }
    }

    fn load_manifest_from_path(&mut self, path: PathBuf) {
        self.metrics.reset();
        self.sim_step = 0;

        match Tier3ShardStore::open(&path, Arc::clone(&self.metrics)) {
            Ok(store) => {
                let max_bytes = usize::try_from(store.manifest().max_shard_bytes())
                    .unwrap_or(MIN_ALIGNMENT_BYTES);
                // Cap Tier 2 slab allocation to avoid Windows OOM abort on multi-GB shards
                // (e.g., DeepSeek-Coder-V2-Lite 16B); real inference streams via zero-copy mmap + VRAM.
                let max_slot_cap = 128 * 1024 * 1024; // 128 MB per slot (<= 512 MB for 4 slots)
                let slot_size = round_up_alignment(max_bytes.min(max_slot_cap), MIN_ALIGNMENT_BYTES);
                match PinnedPool::new(
                    PinnedPoolConfig {
                        num_slots: self.num_slots,
                        slot_size_bytes: slot_size,
                        decay_gamma: self.decay_gamma,
                    },
                    Arc::clone(&self.metrics),
                ) {
                    Ok(pool) => {
                        let summary = format!(
                            "Model '{}' dimuat ({} layer, {} expert, {} bagian) dengan {} slot RAM.",
                            store.manifest().model_name,
                            store.manifest().num_layers,
                            store.manifest().num_experts,
                            store.manifest().shards.len(),
                            pool.num_slots()
                        );
                        self.manifest_input = path.display().to_string();
                        self.store = Some(store);
                        self.pool = Some(pool);
                        self.persist_settings();
                        self.push_log(summary);
                    }
                    Err(err) => {
                        self.push_log(format!("Error membuat slot RAM Tier 2: {err}"));
                    }
                }
            }
            Err(err) => {
                self.push_log(format!(
                    "Gagal membuka manifest '{}': {err}",
                    path.display()
                ));
            }
        }
    }

    fn generate_and_load_dummy(&mut self) {
        // Release existing Tier 2/Tier 3 handles first so Windows unmaps open `.safetensors`
        // sections before overwriting files in `target/gui_dummy_moe` (avoids os error 1224).
        self.pool = None;
        self.store = None;

        let out_dir = PathBuf::from("target/gui_dummy_moe");
        match generate_dummy_moe_shards(&out_dir, 2, 8, 2, 4096) {
            Ok(manifest_path) => {
                self.push_log("Model uji Dummy Mini-MoE berhasil dibuat.");
                self.load_manifest_from_path(manifest_path);
            }
            Err(err) => {
                self.push_log(format!("Gagal membuat model uji Dummy: {err}"));
            }
        }
    }

    fn access_shard(&mut self, key: ShardKey) {
        let log_msg = {
            let (Some(store), Some(pool)) = (&self.store, &self.pool) else {
                return;
            };
            match pool.get_or_load(key, store) {
                Ok(guard) => {
                    let slot_idx = guard.slot_idx();
                    let label = friendly_shard_label(key);
                    drop(guard);
                    format!("Memuat {label} -> masuk ke Slot RAM #{}", slot_idx + 1)
                }
                Err(err) => format!("Gagal memuat {}: {err}", friendly_shard_label(key)),
            }
        };
        if !log_msg.starts_with("Gagal") {
            self.sim_step += 1;
        }
        self.push_log(log_msg);
    }

    fn run_zipfian_sim(&mut self, steps: usize) {
        let Some(store) = &self.store else {
            return;
        };
        let keys: Vec<ShardKey> = store.manifest().shards.iter().map(|s| s.key()).collect();
        if keys.is_empty() {
            return;
        }
        let Some(pool) = &self.pool else {
            return;
        };

        // Bias 70% accesses toward the first 3 shards ("hot experts"), 30% across the rest.
        let hot_count = keys.len().min(3);
        let mut loaded = 0usize;
        for step in 0..steps {
            let idx = if step % 10 < 7 {
                step % hot_count
            } else {
                (step * 7 + 3) % keys.len()
            };
            if let Ok(guard) = pool.get_or_load(keys[idx], store) {
                drop(guard);
                loaded += 1;
                self.sim_step += 1;
            }
        }
        let snap = self.metrics.snapshot();
        self.push_log(format!(
            "Simulasi {loaded} token selesai: Cache Hit RAM {:.1}% ({} ketemu di RAM, {} ambil dari SSD, {} pergantian slot).",
            snap.tier2_hit_rate() * 100.0,
            snap.tier2_hits,
            snap.tier2_misses,
            snap.tier2_evictions
        ));
    }

    fn rebuild_pool(&mut self) {
        let Some(store) = &self.store else {
            return;
        };
        let max_bytes =
            usize::try_from(store.manifest().max_shard_bytes()).unwrap_or(MIN_ALIGNMENT_BYTES);
        let slot_size = round_up_alignment(max_bytes, MIN_ALIGNMENT_BYTES);
        self.metrics.reset();
        self.sim_step = 0;
        match PinnedPool::new(
            PinnedPoolConfig {
                num_slots: self.num_slots,
                slot_size_bytes: slot_size,
                decay_gamma: self.decay_gamma,
            },
            Arc::clone(&self.metrics),
        ) {
            Ok(pool) => {
                self.pool = Some(pool);
                self.push_log(format!(
                    "Slot RAM diatur ulang: {} slot aktif (gamma={:.2}).",
                    self.num_slots, self.decay_gamma
                ));
            }
            Err(err) => {
                self.push_log(format!("Gagal mengatur ulang slot RAM: {err}"));
            }
        }
    }

    fn model_local_dir(&self, repo_id: &str) -> PathBuf {
        PathBuf::from(self.download_root_dir.trim()).join(catalog::repo_slug(repo_id))
    }

    fn is_repo_active(&self, repo_id: &str) -> bool {
        self.active_downloads.iter().any(|d| d.repo == repo_id)
    }

    fn is_repo_queued(&self, repo_id: &str) -> bool {
        self.download_queue.iter().any(|r| r == repo_id)
    }

    fn can_add_download(&self, repo_id: &str) -> bool {
        !self.is_repo_active(repo_id)
            && !self.is_repo_queued(repo_id)
            && (self.active_downloads.len() < MAX_CONCURRENT_DOWNLOADS
                || self.download_queue.len() < MAX_DOWNLOAD_QUEUE)
    }

    fn spawn_active_download(&mut self, repo_id: String) {
        let out_dir = self.model_local_dir(&repo_id);
        let _ = std::fs::create_dir_all(&out_dir);
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_downloads.push(ActiveDownload {
            repo: repo_id.clone(),
            progress: DownloadProgress {
                repo: repo_id.clone(),
                file: "Mengambil daftar file dari Hugging Face...".to_string(),
                ..Default::default()
            },
            cancel: Arc::clone(&cancel),
            started_at: Instant::now(),
        });
        self.refresh_local_library();
        let msg = format!("Mulai download '{repo_id}' ke '{}'...", out_dir.display());
        self.set_catalog_status(msg.clone(), false);
        self.push_log(msg);
        catalog::spawn_hf_download(repo_id, out_dir, cancel, self.catalog_tx.clone());
    }

    fn start_download(&mut self, repo_id: String) {
        if self.is_repo_active(&repo_id) || self.is_repo_queued(&repo_id) {
            let msg = format!("Model '{repo_id}' sudah aktif atau berada di antrean.");
            self.set_catalog_status(msg.clone(), false);
            self.push_log(msg);
            return;
        }
        if self.active_downloads.len() < MAX_CONCURRENT_DOWNLOADS {
            self.spawn_active_download(repo_id);
        } else if self.download_queue.len() < MAX_DOWNLOAD_QUEUE {
            self.download_queue.push_back(repo_id.clone());
            let msg = format!(
                "'{repo_id}' ditambahkan ke antrean download ({}/{MAX_DOWNLOAD_QUEUE}).",
                self.download_queue.len()
            );
            self.set_catalog_status(msg.clone(), false);
            self.push_log(msg);
        } else {
            let msg = format!(
                "Antrean penuh (maks {MAX_CONCURRENT_DOWNLOADS} aktif + {MAX_DOWNLOAD_QUEUE} antrean)."
            );
            self.set_catalog_status(msg.clone(), true);
            self.push_log(msg);
        }
    }

    fn pump_download_queue(&mut self) {
        while self.active_downloads.len() < MAX_CONCURRENT_DOWNLOADS {
            let Some(next_repo) = self.download_queue.pop_front() else {
                break;
            };
            self.spawn_active_download(next_repo);
        }
    }

    fn start_shard(&mut self, input_dir: PathBuf, arch: String, model_name: String) {
        if self.sharding_busy {
            self.push_log("Proses sharding sedang berjalan.");
            return;
        }
        let out_dir = input_dir.clone();
        self.sharding_busy = true;
        self.push_log(format!(
            "Mulai memecah (shard) langsung di '{}'...",
            out_dir.display()
        ));
        catalog::spawn_shard_model(
            input_dir,
            out_dir,
            arch,
            model_name,
            self.catalog_tx.clone(),
        );
    }

    fn poll_catalog_events(&mut self) {
        while let Ok(evt) = self.catalog_rx.try_recv() {
            match evt {
                CatalogEvent::SearchResults(res) => {
                    self.hf_search_busy = false;
                    match res {
                        Ok(items) => {
                            let count = items.len();
                            self.hf_search_results = items;
                            let msg = if count == 0 {
                                format!(
                                    "Tidak ada model safetensors ditemukan untuk '{}'.",
                                    self.hf_search_query
                                )
                            } else {
                                format!("Ditemukan {count} model dari Hugging Face Hub:")
                            };
                            self.hf_search_status = Some((msg.clone(), count == 0));
                            self.push_log(msg);
                        }
                        Err(err) => {
                            self.hf_search_status = Some((err.clone(), true));
                            self.push_log(err);
                        }
                    }
                }
                CatalogEvent::DownloadStarted {
                    repo,
                    total_files,
                    total_bytes,
                } => {
                    if let Some(slot) = self.active_downloads.iter_mut().find(|d| d.repo == repo) {
                        slot.progress = DownloadProgress {
                            repo,
                            file: "Memulai unduhan...".to_string(),
                            file_index: 0,
                            total_files,
                            total_bytes,
                            ..Default::default()
                        };
                    }
                    self.refresh_local_library();
                }
                CatalogEvent::DownloadProgress(prog) => {
                    self.last_download_progress
                        .insert(prog.repo.clone(), prog.clone());
                    if let Some(slot) = self
                        .active_downloads
                        .iter_mut()
                        .find(|d| d.repo == prog.repo)
                    {
                        slot.progress = prog;
                    }
                }
                CatalogEvent::DownloadFinished { repo, out_dir } => {
                    self.active_downloads.retain(|d| d.repo != repo);
                    self.last_download_progress.remove(&repo);
                    let msg = format!(
                        "Download '{repo}' selesai di '{}'. Klik 'Shard ke smartLLM' untuk memuat.",
                        out_dir.display()
                    );
                    self.set_catalog_status(msg.clone(), false);
                    self.push_log(msg);
                    self.refresh_local_library();
                    self.pump_download_queue();
                }
                CatalogEvent::DownloadError { repo, message } => {
                    self.active_downloads.retain(|d| d.repo != repo);
                    let msg = format!("Download '{repo}' berhenti: {message}");
                    self.set_catalog_status(msg.clone(), true);
                    self.push_log(msg);
                    self.refresh_local_library();
                    self.pump_download_queue();
                }
                CatalogEvent::ShardFinished { manifest_path } => {
                    self.sharding_busy = false;
                    let msg = format!("Sharding selesai! Memuat '{}'...", manifest_path.display());
                    self.set_catalog_status(msg.clone(), false);
                    self.push_log(msg);
                    self.refresh_local_library();
                    self.load_manifest_from_path(manifest_path);
                    self.active_tab = ActiveTab::Dashboard;
                }
                CatalogEvent::ShardError(err) => {
                    self.sharding_busy = false;
                    self.set_catalog_status(err.clone(), true);
                    self.push_log(err);
                }
            }
        }
    }

    fn send_chat_preview(&mut self) {
        let prompt = self.chat_input.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        self.chat_input.clear();
        self.chat_messages.push(ChatMessage {
            is_user: true,
            content: prompt.clone(),
            meta: Some(short_timestamp()),
        });

        let Some(store) = &self.store else {
            self.chat_messages.push(ChatMessage {
                is_user: false,
                content: "Belum ada model yang dimuat. Buka tab Dashboard -> klik '1. Buat & Muat Model Uji (Dummy)' atau muat model dari Library Lokal terlebih dahulu.".to_string(),
                meta: Some("Peringatan".to_string()),
            });
            return;
        };

        // If the loaded model directory is a real HuggingFace checkpoint (e.g. SmolLM2-135M),
        // run real autoregressive Transformer inference in a background thread!
        let model_dir = store.base_dir().to_path_buf();
        if crate::engine::model_runner::is_runnable_hf_dir(&model_dir) {
            if self.chat_busy {
                return;
            }
            self.chat_busy = true;
            self.chat_cancel.store(false, Ordering::Relaxed);
            self.chat_messages.push(ChatMessage {
                is_user: false,
                content: String::new(),
                meta: Some("Streaming...".to_string()),
            });
            let max_tok = self.chat_max_tokens;
            let temperature = self.chat_temperature;
            let backend = self.compute_backend;
            let vram_gb = self.vram_budget_gb;
            let tx = self.chat_tx.clone();
            let cancel = Arc::clone(&self.chat_cancel);
            let ctx_slot = Arc::clone(&self.egui_ctx_slot);
            std::thread::spawn(move || {
                let res = crate::engine::model_runner::generate_reply_streaming(
                    &model_dir,
                    &prompt,
                    max_tok,
                    temperature,
                    backend,
                    vram_gb,
                    |chunk| {
                        let _ = tx.send(ChatStreamEvent::Token(chunk.to_string()));
                        if let Ok(guard) = ctx_slot.lock() {
                            if let Some(ctx) = guard.as_ref() {
                                ctx.request_repaint();
                            }
                        }
                        !cancel.load(Ordering::Relaxed)
                    },
                );
                let _ = tx.send(ChatStreamEvent::Done(res));
                if let Ok(guard) = ctx_slot.lock() {
                    if let Some(ctx) = guard.as_ref() {
                        ctx.request_repaint();
                    }
                }
            });
            return;
        }

        let model_name = store.manifest().model_name.clone();
        let keys: Vec<ShardKey> = store.manifest().shards.iter().map(|s| s.key()).collect();
        let sim_tokens = self.chat_max_tokens.clamp(8, 64);

        let t0 = Instant::now();
        if let Some(pool) = &self.pool {
            let hot = keys.len().min(3);
            for step in 0..sim_tokens {
                let idx = if step % 10 < 7 {
                    step % hot
                } else {
                    (step * 5 + 1) % keys.len()
                };
                if let Ok(guard) = pool.get_or_load(keys[idx], store) {
                    drop(guard);
                    if step % 10 < 8 {
                        self.metrics.record_tier1_hit();
                    } else {
                        self.metrics.record_tier1_miss();
                    }
                    self.sim_step += 1;
                }
            }
        }
        let elapsed = t0.elapsed().as_secs_f32().max(0.001);
        let tok_s = sim_tokens as f32 / elapsed;
        self.last_tok_per_sec = tok_s;

        let snap = self.metrics.snapshot();
        self.chat_messages.push(ChatMessage {
            is_user: false,
            content: format!(
                "[Preview Fase 2 — {model_name}] Prompt \"{prompt}\" berhasil melewati simulasi routing 4-Tier cache ({sim_tokens} token).\n\nGenerasi teks AI nyata (Tokenizer + Forward Pass MoE + W4A16) akan aktif penuh di Fase 3."
            ),
            meta: Some(format!(
                "{sim_tokens} tok • {tok_s:.1} tok/s • Tier 1 VRAM Hit: {:.1}% • Tier 2 RAM Hit: {:.1}%",
                snap.tier1_hit_rate() * 100.0,
                snap.tier2_hit_rate() * 100.0
            )),
        });
    }

    fn draw_chat_tab(&mut self, ui: &mut egui::Ui) {
        let snap = self.metrics.snapshot();
        let model_name = self
            .store
            .as_ref()
            .map(|s| s.manifest().model_name.as_str())
            .unwrap_or("Belum Dimuat");

        // 1. Live Inference Telemetry Strip
        ui.columns(4, |cols| {
            draw_kpi_card(
                &mut cols[0],
                "Model Aktif",
                model_name,
                "Target inferensi saat ini",
                Color32::from_rgb(226, 232, 240),
            );
            draw_kpi_card(
                &mut cols[1],
                "Kecepatan Generasi",
                &format!("{:.1} tok/s", self.last_tok_per_sec),
                "Live token per detik",
                Color32::from_rgb(34, 211, 238),
            );
            draw_kpi_card(
                &mut cols[2],
                "Tier 1 VRAM Hit-Rate",
                &format!("{:.1}%", snap.tier1_hit_rate() * 100.0),
                &format!("{} hit • {} miss", snap.tier1_hits, snap.tier1_misses),
                Color32::from_rgb(74, 222, 128),
            );
            draw_kpi_card(
                &mut cols[3],
                "Tier 2 RAM Hit-Rate",
                &format!("{:.1}%", snap.tier2_hit_rate() * 100.0),
                &format!("{} hit • {} miss", snap.tier2_hits, snap.tier2_misses),
                Color32::from_rgb(165, 180, 252),
            );
        });

        ui.add_space(6.0);

        // 2. Parameter Bar
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(15, 23, 42))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Max Tokens:");
                    ui.add(egui::Slider::new(&mut self.chat_max_tokens, 16..=512));
                    ui.separator();
                    ui.label("Temperature:");
                    ui.add(egui::Slider::new(&mut self.chat_temperature, 0.0..=1.5).step_by(0.05));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Bersihkan Chat").clicked() {
                            self.chat_messages.clear();
                        }
                        if ui.button("Reset Parameter").clicked() {
                            self.chat_max_tokens = 64;
                            self.chat_temperature = 0.7;
                        }
                    });
                });
            });

        ui.add_space(6.0);

        // 3. Area Percakapan
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(11, 17, 32))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(10.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("chat_scroll_area")
                    .max_height(320.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for msg in &self.chat_messages {
                            let (bg, border, role_lbl, role_col) = if msg.is_user {
                                (
                                    Color32::from_rgb(23, 37, 84),
                                    Color32::from_rgb(59, 130, 246),
                                    "Anda",
                                    Color32::from_rgb(147, 197, 253),
                                )
                            } else {
                                (
                                    Color32::from_rgb(15, 23, 42),
                                    Color32::from_rgb(51, 65, 85),
                                    "smartLLM",
                                    Color32::from_rgb(34, 211, 238),
                                )
                            };
                            egui::Frame::group(ui.style())
                                .fill(bg)
                                .stroke(Stroke::new(1.0_f32, border))
                                .corner_radius(8.0)
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(role_lbl).strong().color(role_col));
                                        if let Some(meta) = &msg.meta {
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new(meta)
                                                            .size(10.5)
                                                            .monospace()
                                                            .color(Color32::from_rgb(
                                                                148, 163, 184,
                                                            )),
                                                    );
                                                },
                                            );
                                        }
                                    });
                                    ui.add_space(2.0);
                                    ui.label(&msg.content);
                                });
                            ui.add_space(4.0);
                        }
                    });
            });

        ui.add_space(6.0);

        // 4. Kotak Input Prompt
        ui.horizontal(|ui| {
            let enter = ui
                .add_enabled(
                    !self.chat_busy,
                    egui::TextEdit::singleline(&mut self.chat_input)
                        .hint_text("Ketik pesan (misal: Hello!) lalu tekan Enter...")
                        .desired_width(ui.available_width() - 100.0),
                )
                .lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if self.chat_busy {
                ui.spinner();
                if ui
                    .button(
                        RichText::new("Stop")
                            .strong()
                            .color(Color32::from_rgb(248, 113, 113)),
                    )
                    .clicked()
                {
                    self.chat_cancel.store(true, Ordering::Relaxed);
                }
            } else if ui
                .button(
                    RichText::new("Kirim")
                        .strong()
                        .color(Color32::from_rgb(34, 211, 238)),
                )
                .clicked()
                || enter
            {
                self.send_chat_preview();
            }
        });
    }

    fn draw_library_tab(&mut self, ui: &mut egui::Ui) {
        let total_gb: f64 = self
            .local_library
            .iter()
            .map(|e| e.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
            .sum();

        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(15, 23, 42))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Library Model Lokal").strong().size(14.5));
                    ui.label(
                        RichText::new(format!(
                            "({} folder • total {:.2} GB)",
                            self.local_library.len(),
                            total_gb
                        ))
                        .color(Color32::from_rgb(148, 163, 184)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Refresh Library").clicked() {
                            self.refresh_local_library();
                        }
                        if ui.button("Pilih Folder...").clicked() {
                            if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                                self.download_root_dir = folder.display().to_string();
                                self.persist_settings();
                                self.refresh_local_library();
                            }
                        }
                    });
                });
                ui.label(
                    RichText::new(format!(
                        "Folder aktif: {}  (otomatis mendeteksi unduhan selesai, belum selesai .part, maupun model copy manual dari PC lain)",
                        self.download_root_dir
                    ))
                    .size(11.0)
                    .color(Color32::from_rgb(148, 163, 184)),
                );

                if !self.download_queue.is_empty() {
                    ui.add_space(4.0);
                    ui.separator();
                    let mut remove_idx: Option<usize> = None;
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Antrean ({}/{MAX_DOWNLOAD_QUEUE}):",
                                self.download_queue.len()
                            ))
                            .size(11.0)
                            .strong()
                            .color(Color32::from_rgb(165, 180, 252)),
                        );
                        for (idx, repo) in self.download_queue.iter().enumerate() {
                            ui.monospace(format!("{}. {repo}", idx + 1));
                            if ui.small_button("x").clicked() {
                                remove_idx = Some(idx);
                            }
                        }
                    });
                    if let Some(idx) = remove_idx {
                        self.download_queue.remove(idx);
                    }
                }
            });

        ui.add_space(8.0);

        if self.local_library.is_empty() {
            ui.label(
                RichText::new(
                    "Belum ada folder model ditemukan di folder ini. Download dari tab 'Katalog & Download' atau copy folder model ke lokasi di atas lalu klik 'Refresh Library'.",
                )
                .color(Color32::from_rgb(148, 163, 184)),
            );
            return;
        }

        let entries = self.local_library.clone();
        for entry in entries {
            let active_dl_file = entry
                .repo_id_guess
                .as_deref()
                .and_then(|repo| self.active_downloads.iter().find(|d| d.repo == repo))
                .map(|d| d.progress.file.clone());

            let (badge_text, badge_color) = if let Some(ref fname) = active_dl_file {
                (
                    format!("MENGUNDUH: {fname}"),
                    Color32::from_rgb(34, 211, 238),
                )
            } else {
                match entry.status {
                    LocalModelStatus::Incomplete => {
                        let part_lbl = entry.first_part_name.as_deref().unwrap_or(".part");
                        (
                            format!("BELUM SELESAI ({part_lbl})"),
                            Color32::from_rgb(148, 163, 184),
                        )
                    }
                    LocalModelStatus::ShardedReady => {
                        ("SIAP MUAT".to_string(), Color32::from_rgb(34, 197, 94))
                    }
                    LocalModelStatus::DownloadedRaw => (
                        "SELESAI (BELUM SHARD)".to_string(),
                        Color32::from_rgb(34, 211, 238),
                    ),
                    LocalModelStatus::EmptyOrOther => (
                        "LAINNYA / KOSONG".to_string(),
                        Color32::from_rgb(148, 163, 184),
                    ),
                }
            };

            let is_confirming_del = self.confirm_delete_path.as_ref() == Some(&entry.path);
            let is_active_dl = active_dl_file.is_some();

            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(15, 23, 42))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
                .corner_radius(8.0)
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&entry.folder_name).strong().size(13.5));
                        ui.label(
                            RichText::new(format!("[{badge_text}]"))
                                .size(11.0)
                                .strong()
                                .color(badge_color),
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if is_confirming_del {
                                if ui.button("Batal").clicked() {
                                    self.confirm_delete_path = None;
                                }
                                if ui
                                    .button(
                                        RichText::new("Yakin Hapus?")
                                            .strong()
                                            .color(Color32::from_rgb(248, 113, 113)),
                                    )
                                    .clicked()
                                {
                                    // Release any open mmap handles in case this model was loaded.
                                    self.pool = None;
                                    self.store = None;
                                    match catalog::delete_local_model(&entry.path) {
                                        Ok(()) => {
                                            self.confirm_delete_path = None;
                                            let msg = format!(
                                                "Folder model '{}' berhasil dihapus.",
                                                entry.folder_name
                                            );
                                            self.set_catalog_status(msg.clone(), false);
                                            self.push_log(msg);
                                            self.refresh_local_library();
                                        }
                                        Err(err) => {
                                            self.confirm_delete_path = None;
                                            self.set_catalog_status(err.clone(), true);
                                            self.push_log(err);
                                        }
                                    }
                                }
                            } else {
                                ui.add_enabled_ui(!is_active_dl, |ui| {
                                    if ui
                                        .button(
                                            RichText::new("Hapus")
                                                .color(Color32::from_rgb(248, 113, 113)),
                                        )
                                        .clicked()
                                    {
                                        self.confirm_delete_path = Some(entry.path.clone());
                                    }
                                });
                            }

                            if let Some(repo) = &entry.repo_id_guess {
                                if entry.status == LocalModelStatus::Incomplete
                                    || entry.status == LocalModelStatus::EmptyOrOther
                                {
                                    let can_dl = self.can_add_download(repo);
                                    let lbl = if self.is_repo_active(repo) {
                                        "Sedang Unduh"
                                    } else if self.is_repo_queued(repo) {
                                        "Di Antrean"
                                    } else {
                                        "Lanjutkan Download"
                                    };
                                    ui.add_enabled_ui(can_dl, |ui| {
                                        if ui
                                            .button(
                                                RichText::new(lbl)
                                                    .color(Color32::from_rgb(34, 211, 238)),
                                            )
                                            .clicked()
                                        {
                                            self.start_download(repo.clone());
                                        }
                                    });
                                }
                            }

                            if let Some(manifest) = &entry.manifest_path {
                                if ui
                                    .button(
                                        RichText::new("Muat ke Dashboard")
                                            .color(Color32::from_rgb(74, 222, 128)),
                                    )
                                    .clicked()
                                {
                                    self.load_manifest_from_path(manifest.clone());
                                    self.active_tab = ActiveTab::Dashboard;
                                    self.persist_settings();
                                }
                            } else if entry.safetensors_count > 0
                                && entry.status != LocalModelStatus::Incomplete
                            {
                                ui.add_enabled_ui(!self.sharding_busy, |ui| {
                                    if ui
                                        .button(
                                            RichText::new("Shard ke smartLLM")
                                                .color(Color32::from_rgb(165, 180, 252)),
                                        )
                                        .clicked()
                                    {
                                        let model_name = entry
                                            .repo_id_guess
                                            .clone()
                                            .unwrap_or_else(|| entry.folder_name.clone());
                                        self.start_shard(
                                            entry.path.clone(),
                                            "moe".to_string(),
                                            model_name,
                                        );
                                    }
                                });
                            }
                        });
                    });

                    let size_gb = entry.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    let repo_txt = entry
                        .repo_id_guess
                        .as_deref()
                        .unwrap_or("Manual / Lokal");
                    ui.label(
                        RichText::new(format!(
                            "Sumber: {repo_txt}  |  Ukuran di disk: {:.2} GB  |  {} file .safetensors • {} file .part",
                            size_gb, entry.safetensors_count, entry.part_count
                        ))
                        .size(11.0)
                        .color(Color32::from_rgb(203, 213, 225)),
                    );
                    if let Some(dl) = entry
                        .repo_id_guess
                        .as_deref()
                        .and_then(|repo| self.active_downloads.iter().find(|d| d.repo == repo))
                    {
                        ui.add_space(4.0);
                        ui.separator();
                        let prog = &dl.progress;
                        let speed_bps = prog.speed_mbps * 1_048_576.0;
                        let speed_str = format_speed_bps(speed_bps);
                        let elapsed_str = format_elapsed(dl.started_at.elapsed().as_secs());
                        let eta_str = if speed_bps > 1.0 && prog.total_bytes > prog.total_done {
                            let rem_secs = ((prog.total_bytes - prog.total_done) as f64 / speed_bps) as u64;
                            format!("ETA {}", format_elapsed(rem_secs))
                        } else {
                            "ETA --:--".to_string()
                        };
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Mengunduh • File {}/{}: {}",
                                    prog.file_index, prog.total_files, prog.file
                                ))
                                .size(11.5)
                                .color(Color32::from_rgb(34, 211, 238)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("Batalkan").clicked() {
                                        dl.cancel.store(true, Ordering::Relaxed);
                                    }
                                    ui.label(
                                        RichText::new(format!(
                                            "{speed_str}  |  {elapsed_str}  |  {eta_str}"
                                        ))
                                        .monospace()
                                        .color(Color32::from_rgb(74, 222, 128)),
                                    );
                                },
                            );
                        });
                        let frac = if prog.total_bytes > 0 {
                            (prog.total_done as f32 / prog.total_bytes as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .fill(Color32::from_rgb(34, 211, 238))
                                .desired_height(15.0)
                                .text(
                                    RichText::new(format!("{:.1}%", frac * 100.0))
                                        .color(Color32::BLACK)
                                        .strong(),
                                ),
                        );
                        let done_mb = prog.total_done as f64 / (1024.0 * 1024.0);
                        let total_mb = prog.total_bytes as f64 / (1024.0 * 1024.0);
                        ui.label(
                            RichText::new(format!("{done_mb:.1} / {total_mb:.1} MB • {speed_str}"))
                                .size(11.0)
                                .color(Color32::from_rgb(203, 213, 225)),
                        );
                    } else if entry.status == LocalModelStatus::Incomplete {
                        ui.add_space(4.0);
                        ui.separator();
                        let paused_gray = Color32::from_rgb(100, 116, 139);
                        if let Some(prog) = entry
                            .repo_id_guess
                            .as_deref()
                            .and_then(|r| self.last_download_progress.get(r))
                        {
                            let frac = if prog.total_bytes > 0 {
                                (prog.total_done as f32 / prog.total_bytes as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .fill(paused_gray)
                                    .desired_height(15.0)
                                    .text(
                                        RichText::new(format!("{:.1}%", frac * 100.0))
                                            .color(Color32::BLACK)
                                            .strong(),
                                    ),
                            );
                            let done_mb = prog.total_done as f64 / (1024.0 * 1024.0);
                            let total_mb = prog.total_bytes as f64 / (1024.0 * 1024.0);
                            ui.label(
                                RichText::new(format!(
                                    "Dijeda • File {}/{}: {} ({done_mb:.1} / {total_mb:.1} MB)",
                                    prog.file_index, prog.total_files, prog.file
                                ))
                                .size(11.0)
                                .color(Color32::from_rgb(148, 163, 184)),
                            );
                        } else {
                            let approx_frac = if entry.safetensors_count + entry.part_count > 0 {
                                (entry.safetensors_count as f32
                                    / (entry.safetensors_count + entry.part_count) as f32)
                                    .clamp(0.05, 0.95)
                            } else {
                                0.05
                            };
                            ui.add(
                                egui::ProgressBar::new(approx_frac)
                                    .fill(paused_gray)
                                    .desired_height(15.0)
                                    .text(
                                        RichText::new(format!("Dijeda ({:.2} GB tersimpan)", size_gb))
                                            .color(Color32::BLACK)
                                            .strong(),
                                    ),
                            );
                        }
                    }

                });
            ui.add_space(4.0);
        }
    }

    fn draw_catalog_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // 1. Folder Tujuan Download
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(15, 23, 42))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.label(RichText::new("Folder Penyimpanan Model (NVMe / SSD)").strong());
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Folder:");
                    let edited = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.download_root_dir)
                                .desired_width(420.0),
                        )
                        .changed();
                    if edited {
                        self.persist_settings();
                    }
                    if ui.button("Pilih Folder...").clicked() {
                        if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                            self.download_root_dir = folder.display().to_string();
                            self.persist_settings();
                            self.set_catalog_status(
                                format!(
                                    "Folder penyimpanan disimpan: {}",
                                    self.download_root_dir
                                ),
                                false,
                            );
                        }
                    }
                    if ui.button("Muat Ulang Katalog").clicked() {
                        if let Ok(cat) =
                            catalog::load_catalog(Some(Path::new("catalog/models_catalog.json")))
                        {
                            self.catalog_models = cat.models;
                            self.push_log("Katalog model dimuat ulang dari catalog/models_catalog.json.");
                        }
                    }
                });
                ui.label(
                    RichText::new(
                        "Tips: Unduhan mendukung resume otomatis (.part) dan daftar model bisa ditambah di file catalog/models_catalog.json.",
                    )
                    .size(11.0)
                    .color(Color32::from_rgb(148, 163, 184)),
                );
            });

        if self.sharding_busy {
            ui.add_space(6.0);
            ui.label(
                RichText::new("Sedang memecah model (sharding) menjadi format 128-byte aligned...")
                    .color(Color32::from_rgb(165, 180, 252))
                    .strong(),
            );
        }

        ui.add_space(8.0);

        // 3. Model Pilihan Terkurasi (RTX 4070 8 GB)
        ui.label(
            RichText::new("Model Pilihan Terkurasi (Rekomendasi Laptop RTX 4070 8 GB)")
                .size(14.5)
                .strong(),
        );
        ui.add_space(4.0);

        let models = self.catalog_models.clone();
        for m in models {
            let (badge_text, badge_color) = match m.vram_fit.as_str() {
                "ideal" => ("IDEAL 8 GB VRAM", Color32::from_rgb(34, 197, 94)),
                "tight" => ("KETAT (OFFLOAD BERAT)", Color32::from_rgb(234, 179, 8)),
                _ => ("TERLALU BESAR", Color32::from_rgb(239, 68, 68)),
            };

            let local_dir = self.model_local_dir(&m.id);
            let already_downloaded = catalog::dir_has_safetensors(&local_dir);
            let shard_manifest = local_dir.join("shard_index.json");
            let already_sharded = shard_manifest.is_file();

            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(15, 23, 42))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
                .corner_radius(8.0)
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&m.name).strong().size(14.0));
                        ui.label(
                            RichText::new(format!("[{badge_text}]"))
                                .size(11.5)
                                .strong()
                                .color(badge_color),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Buka Web").clicked() {
                                ctx.open_url(egui::OpenUrl::new_tab(&m.hf_url));
                            }
                            let can_dl = self.can_add_download(&m.id);
                            let dl_label = if self.is_repo_active(&m.id) {
                                "Sedang Unduh"
                            } else if self.is_repo_queued(&m.id) {
                                "Di Antrean"
                            } else if self.active_downloads.len() >= MAX_CONCURRENT_DOWNLOADS {
                                "Tambah Antrean"
                            } else if already_downloaded {
                                "Cek / Resume"
                            } else {
                                "Download"
                            };
                            ui.add_enabled_ui(can_dl, |ui| {
                                if ui
                                    .button(
                                        RichText::new(dl_label)
                                            .color(Color32::from_rgb(34, 211, 238)),
                                    )
                                    .clicked()
                                {
                                    self.start_download(m.id.clone());
                                }
                            });
                            if already_sharded {
                                if ui
                                    .button(
                                        RichText::new("Muat ke Dashboard")
                                            .color(Color32::from_rgb(74, 222, 128)),
                                    )
                                    .clicked()
                                {
                                    self.load_manifest_from_path(shard_manifest.clone());
                                    self.active_tab = ActiveTab::Dashboard;
                                }
                            } else if already_downloaded {
                                ui.add_enabled_ui(!self.sharding_busy, |ui| {
                                    if ui
                                        .button(
                                            RichText::new("Shard ke smartLLM")
                                                .color(Color32::from_rgb(165, 180, 252)),
                                        )
                                        .clicked()
                                    {
                                        self.start_shard(
                                            local_dir.clone(),
                                            m.arch.clone(),
                                            m.id.clone(),
                                        );
                                    }
                                });
                            }
                        });
                    });

                    ui.label(
                        RichText::new(format!(
                            "Repo: {}  |  Total: {} (Aktif/token: {})  |  Ukuran BF16: ~{:.0} GB (W4A16: ~{:.0} GB)",
                            m.id, m.params_total, m.params_active, m.size_bf16_gb, m.size_w4_gb
                        ))
                        .size(11.5)
                        .color(Color32::from_rgb(203, 213, 225)),
                    );
                    ui.label(
                        RichText::new(&m.fit_note)
                            .size(11.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
            ui.add_space(4.0);
        }

        ui.add_space(8.0);

        // 4. Pencarian Langsung di Hugging Face Hub
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(15, 23, 42))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.label(RichText::new("Cari Langsung di Hugging Face Hub (Live)").strong());
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Kata kunci:");
                    let enter = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.hf_search_query)
                                .hint_text("Kosongkan = Top 10 Populer...")
                                .desired_width(220.0),
                        )
                        .lost_focus()
                        && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    ui.add_enabled_ui(!self.hf_search_busy, |ui| {
                        let btn_label = if self.hf_search_query.trim().is_empty() {
                            "Top 10 Populer"
                        } else {
                            "Cari di Hugging Face"
                        };
                        if ui.button(btn_label).clicked() || enter {
                            let q = self.hf_search_query.trim().to_string();
                            let limit = if q.is_empty() { 10 } else { 15 };
                            self.hf_search_busy = true;
                            let status_msg = if q.is_empty() {
                                "Mengambil Top 10 model populer di Hugging Face Hub...".to_string()
                            } else {
                                format!("Mencari '{q}' di Hugging Face Hub...")
                            };
                            self.hf_search_status = Some((status_msg.clone(), false));
                            self.persist_settings();
                            self.push_log(status_msg);
                            catalog::spawn_hf_search(q, limit, self.catalog_tx.clone());
                        }
                    });
                    ui.separator();
                    ui.label("Filter Ukuran:");
                    egui::ComboBox::from_id_salt("catalog_size_filter_combo")
                        .selected_text(self.catalog_size_filter.label())
                        .width(175.0)
                        .show_ui(ui, |ui| {
                            for opt in [
                                CatalogSizeFilter::All,
                                CatalogSizeFilter::Under2Gb,
                                CatalogSizeFilter::Under8Gb,
                                CatalogSizeFilter::Under20Gb,
                                CatalogSizeFilter::Over20Gb,
                            ] {
                                ui.selectable_value(&mut self.catalog_size_filter, opt, opt.label());
                            }
                        });
                    if self.hf_search_busy {
                        ui.spinner();
                        ui.label("Mencari...");
                    }
                });

                if let Some((msg, is_err)) = &self.hf_search_status {
                    ui.add_space(4.0);
                    let color = if *is_err {
                        Color32::from_rgb(248, 113, 113)
                    } else {
                        Color32::from_rgb(34, 211, 238)
                    };
                    ui.label(RichText::new(msg).size(11.5).color(color));
                }

                let results: Vec<_> = self
                    .hf_search_results
                    .iter()
                    .filter(|item| {
                        let gb = if item.size_bf16_gb > 0.0 {
                            item.size_bf16_gb
                        } else {
                            item.size_w4_gb
                        };
                        self.catalog_size_filter.matches(gb)
                    })
                    .cloned()
                    .collect();
                if !results.is_empty() {
                    ui.add_space(6.0);
                    for item in results {
                        let local_dir = self.model_local_dir(&item.id);
                        let has_files = catalog::dir_has_safetensors(&local_dir);
                        let (badge_text, badge_color) = match item.vram_fit.as_str() {
                            "ideal" => ("IDEAL 8 GB VRAM", Color32::from_rgb(34, 197, 94)),
                            "tight" => ("KETAT (OFFLOAD BERAT)", Color32::from_rgb(234, 179, 8)),
                            "too_large" => ("TERLALU BESAR", Color32::from_rgb(239, 68, 68)),
                            _ => ("UKURAN N/A", Color32::from_rgb(148, 163, 184)),
                        };

                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&item.id).monospace().strong());
                            ui.label(
                                RichText::new(format!("[{badge_text}]"))
                                    .size(11.0)
                                    .strong()
                                    .color(badge_color),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("Buka Web").clicked() {
                                        ctx.open_url(egui::OpenUrl::new_tab(&item.hf_url));
                                    }
                                    let can_dl = self.can_add_download(&item.id);
                                    let dl_label = if self.is_repo_active(&item.id) {
                                        "Sedang Unduh"
                                    } else if self.is_repo_queued(&item.id) {
                                        "Di Antrean"
                                    } else if self.active_downloads.len()
                                        >= MAX_CONCURRENT_DOWNLOADS
                                    {
                                        "Tambah Antrean"
                                    } else {
                                        "Download"
                                    };
                                    ui.add_enabled_ui(can_dl, |ui| {
                                        if ui.button(dl_label).clicked() {
                                            self.start_download(item.id.clone());
                                        }
                                    });
                                    if has_files && !self.sharding_busy && ui.button("Shard").clicked()
                                    {
                                        self.start_shard(
                                            local_dir.clone(),
                                            if item.is_moe { "moe" } else { "dense" }.to_string(),
                                            item.id.clone(),
                                        );
                                    }
                                },
                            );
                        });
                        let size_info = if item.size_bf16_gb > 0.0 {
                            format!(
                                "Total: {} ({})  |  Estimasi BF16: ~{:.1} GB (W4A16: ~{:.1} GB)  |  {} unduhan • {} likes",
                                item.params_label,
                                if item.is_moe { "MoE" } else { "Dense" },
                                item.size_bf16_gb,
                                item.size_w4_gb,
                                item.downloads,
                                item.likes
                            )
                        } else {
                            format!("{} unduhan • {} likes", item.downloads, item.likes)
                        };
                        ui.label(
                            RichText::new(size_info)
                                .size(11.0)
                                .color(Color32::from_rgb(203, 213, 225)),
                        );
                        if !item.fit_note.is_empty() {
                            ui.label(
                                RichText::new(&item.fit_note)
                                    .size(10.5)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                        }
                        ui.separator();
                    }
                }
            });
    }
}

fn draw_kpi_card(ui: &mut egui::Ui, title: &str, big_value: &str, subtitle: &str, accent: Color32) {
    egui::Frame::group(ui.style())
        .fill(Color32::from_rgb(15, 23, 42))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
        .corner_radius(8.0)
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .size(12.0)
                    .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.add_space(2.0);
            ui.label(RichText::new(big_value).size(20.0).strong().color(accent));
            ui.add_space(2.0);
            ui.label(
                RichText::new(subtitle)
                    .size(11.0)
                    .color(Color32::from_rgb(100, 116, 139)),
            );
        });
}

impl Drop for SmartLlmGuiApp {
    fn drop(&mut self) {
        self.stop_server();
    }
}

impl eframe::App for SmartLlmGuiApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if self.hwnd.load(Ordering::Relaxed) == 0 {
            let detected = extract_win32_hwnd(frame);
            if detected != 0 {
                self.hwnd.store(detected, Ordering::Relaxed);
                save_running_hwnd(detected);
            }
        }
        if let Ok(mut guard) = self.egui_ctx_slot.lock() {
            *guard = Some(ctx.clone());
        }

        while let Ok(cmd) = self.tray_rx.try_recv() {
            match cmd {
                TrayCommand::ShownFromTray => {
                    self.push_log("Dashboard ditampilkan kembali dari system tray.");
                }
                TrayCommand::HiddenToTray => {
                    self.push_log("Dashboard disembunyikan ke system tray.");
                }
                TrayCommand::LoadDummy => {
                    self.generate_and_load_dummy();
                }
                TrayCommand::Quit => {
                    self.quit_requested.store(true, Ordering::Relaxed);
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
            }
        }

        if self.pending_hide_on_start && self.hwnd.load(Ordering::Relaxed) != 0 {
            Self::hide_window_to_tray(&self.hwnd, &self.is_visible, &self.egui_ctx_slot);
            self.pending_hide_on_start = false;
        }

        self.poll_catalog_events();
        while let Ok(line) = self.server_log_rx.try_recv() {
            // Auto-extract live `tok/s` from `[PREFILL] ... • X.X tok/s` or `[API] RES ... X.XX tok/s`
            if let Some(pos) = line.find(" tok/s") {
                let prefix = &line[..pos];
                if let Some(num_str) = prefix.split_whitespace().last() {
                    if let Ok(val) = num_str.trim_matches(',').parse::<f32>() {
                        if val > 0.0 {
                            self.last_tok_per_sec = val;
                        }
                    }
                }
            }
            self.server_logs.push(line);
            if self.server_logs.len() > 200 {
                let excess = self.server_logs.len() - 200;
                self.server_logs.drain(0..excess);
            }
        }
        while let Ok(ev) = self.chat_rx.try_recv() {
            match ev {
                ChatStreamEvent::Token(chunk) => {
                    if let Some(last) = self.chat_messages.last_mut() {
                        if !last.is_user {
                            last.content.push_str(&chunk);
                        }
                    }
                }
                ChatStreamEvent::Done(res) => {
                    self.chat_busy = false;
                    match res {
                        Ok(gen) => {
                            self.last_tok_per_sec = gen.tok_per_sec;
                            let reply_txt = if gen.text.is_empty() {
                                "(Model menghasilkan respons kosong)".to_string()
                            } else {
                                gen.text
                            };
                            let meta = Some(format!(
                                "{} tok • {:.2} tok/s • {:.1}s",
                                gen.tokens_generated, gen.tok_per_sec, gen.elapsed_secs
                            ));
                            if let Some(last) = self.chat_messages.last_mut() {
                                if !last.is_user {
                                    last.content = reply_txt;
                                    last.meta = meta;
                                    continue;
                                }
                            }
                            self.chat_messages.push(ChatMessage {
                                is_user: false,
                                content: reply_txt,
                                meta,
                            });
                        }
                        Err(err) => {
                            if let Some(last) = self.chat_messages.last_mut() {
                                if !last.is_user && last.content.is_empty() {
                                    last.content = format!("Error inferensi: {err}");
                                    last.meta = Some("Error".to_string());
                                    continue;
                                }
                            }
                            self.chat_messages.push(ChatMessage {
                                is_user: false,
                                content: format!("Error inferensi: {err}"),
                                meta: Some("Error".to_string()),
                            });
                        }
                    }
                }
            }
        }
        if let Some((_, _, created_at)) = &self.catalog_status {
            if created_at.elapsed() >= Duration::from_secs(6) {
                self.catalog_status = None;
            }
        }
        self.refresh_tray_telemetry();
        self.capture_window_state(ctx);
        if !self.active_downloads.is_empty()
            || self.hf_search_busy
            || self.sharding_busy
            || self.chat_busy
        {
            ctx.request_repaint_after(Duration::from_millis(200));
        } else {
            ctx.request_repaint_after(Duration::from_secs(2));
        }

        if ctx.input(|i| i.viewport().close_requested())
            && !self.quit_requested.load(Ordering::Relaxed)
        {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            Self::hide_window_to_tray(&self.hwnd, &self.is_visible, &self.egui_ctx_slot);
            self.push_log("Jendela ditutup -> berjalan di system tray.");
        }

        egui::TopBottomPanel::top("header_bar").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading(
                    RichText::new("smartLLM")
                        .color(Color32::from_rgb(34, 211, 238))
                        .strong(),
                );
                ui.label(
                    RichText::new(crate::version::FULL_VERSION)
                        .size(11.5)
                        .monospace()
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                ui.separator();
                if ui
                    .selectable_label(self.active_tab == ActiveTab::Dashboard, "Dashboard")
                    .clicked()
                {
                    self.active_tab = ActiveTab::Dashboard;
                    self.persist_settings();
                }
                if ui
                    .selectable_label(self.active_tab == ActiveTab::Chat, "Chat / Playground")
                    .clicked()
                {
                    self.active_tab = ActiveTab::Chat;
                    self.persist_settings();
                }
                if ui
                    .selectable_label(
                        self.active_tab == ActiveTab::Library,
                        format!("Library Lokal ({})", self.local_library.len()),
                    )
                    .clicked()
                {
                    self.active_tab = ActiveTab::Library;
                    self.refresh_local_library();
                    self.persist_settings();
                }
                if ui
                    .selectable_label(self.active_tab == ActiveTab::Catalog, "Katalog & Download")
                    .clicked()
                {
                    self.active_tab = ActiveTab::Catalog;
                    self.persist_settings();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Keluar").clicked() {
                        self.quit_requested.store(true, Ordering::Relaxed);
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                    }
                    if ui.button("Sembunyikan ke Tray").clicked() {
                        Self::hide_window_to_tray(
                            &self.hwnd,
                            &self.is_visible,
                            &self.egui_ctx_slot,
                        );
                        self.push_log("Dashboard disembunyikan ke system tray.");
                    }
                    let mode_label = if cfg!(feature = "cpu-mock") {
                        "Mode: Uji Coba CPU"
                    } else {
                        "Mode: GPU CUDA"
                    };
                    ui.label(
                        RichText::new(mode_label)
                            .monospace()
                            .color(Color32::from_rgb(165, 180, 252)),
                    );
                });
            });
            ui.add_space(6.0);
        });

        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                if let Some((msg, is_err, _)) = &self.catalog_status {
                    let color = if *is_err {
                        Color32::from_rgb(248, 113, 113)
                    } else {
                        Color32::from_rgb(74, 222, 128)
                    };
                    ui.label(RichText::new(msg).size(11.5).color(color));
                } else {
                    ui.label(
                        RichText::new("Siap")
                            .size(11.5)
                            .color(Color32::from_rgb(100, 116, 139)),
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "Download: {}/{MAX_CONCURRENT_DOWNLOADS} • Antrean: {}/{MAX_DOWNLOAD_QUEUE}",
                            self.active_downloads.len(),
                            self.download_queue.len()
                        ))
                        .size(11.0)
                        .monospace()
                        .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
            });
            ui.add_space(2.0);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.active_tab {
                ActiveTab::Dashboard => self.draw_dashboard_tab(ui),
                ActiveTab::Chat => self.draw_chat_tab(ui),
                ActiveTab::Library => self.draw_library_tab(ui),
                ActiveTab::Catalog => self.draw_catalog_tab(ui, ctx),
            });
        });
    }
}

fn usage_color(pct: f32) -> Color32 {
    if pct >= 85.0 {
        Color32::from_rgb(239, 68, 68)
    } else if pct >= 60.0 {
        Color32::from_rgb(234, 179, 8)
    } else {
        Color32::from_rgb(34, 211, 238)
    }
}

impl SmartLlmGuiApp {
    fn capture_window_state(&mut self, ctx: &egui::Context) {
        let (outer, inner) = ctx.input(|i| {
            let vp = i.viewport();
            (vp.outer_rect, vp.inner_rect)
        });
        let (Some(outer), Some(inner)) = (outer, inner) else {
            return;
        };
        let curr = WindowState {
            x: outer.min.x,
            y: outer.min.y,
            width: inner.width(),
            height: inner.height(),
        };
        if curr.width < 720.0 || curr.height < 500.0 {
            return;
        }
        let changed = match self.last_window_state {
            Some(prev) => {
                (prev.x - curr.x).abs() > 1.0
                    || (prev.y - curr.y).abs() > 1.0
                    || (prev.width - curr.width).abs() > 1.0
                    || (prev.height - curr.height).abs() > 1.0
            }
            None => true,
        };
        if changed {
            self.last_window_state = Some(curr);
            save_window_state(curr);
        }
    }

    fn refresh_tray_telemetry(&mut self) {
        if self.last_tray_refresh.elapsed() < Duration::from_secs(2) {
            return;
        }
        self.last_tray_refresh = Instant::now();

        let sys = self.sysmon.snapshot();
        let snap = self.metrics.snapshot();
        let model_label = self
            .store
            .as_ref()
            .map(|s| s.manifest().model_name.as_str())
            .unwrap_or("Siap");

        let vram_line = if sys.vram_total_gb > 0.0 {
            match sys.gpu_temp_c {
                Some(t) => format!(
                    "VRAM  : {:.1} / {:.1} GB ({:.0}%) • {t}°C",
                    sys.vram_used_gb, sys.vram_total_gb, sys.vram_percent
                ),
                None => format!(
                    "VRAM  : {:.1} / {:.1} GB ({:.0}%)",
                    sys.vram_used_gb, sys.vram_total_gb, sys.vram_percent
                ),
            }
        } else {
            "VRAM  : N/A (GPU tidak terdeteksi)".to_string()
        };

        let slots_info = self
            .pool
            .as_ref()
            .map(|p| format!("({}/{} Slot)", p.occupied_slots(), p.num_slots()))
            .unwrap_or_default();

        self.tray_status.header.set_text(format!(
            "● smartLLM {} — {model_label}",
            crate::version::FULL_VERSION
        ));
        self.tray_status
            .cpu
            .set_text(format!("CPU   : {:.0}%", sys.cpu_percent));
        self.tray_status.ram.set_text(format!(
            "RAM   : {:.1} / {:.1} GB ({:.0}%)",
            sys.ram_used_gb, sys.ram_total_gb, sys.ram_percent
        ));
        let net_down = format_speed_bps(sys.net_rx_bps);
        let net_up = format_speed_bps(sys.net_tx_bps);
        self.tray_status.vram.set_text(&vram_line);
        self.tray_status
            .net
            .set_text(format!("Net   : ↓ {net_down} • ↑ {net_up}"));
        self.tray_status.cache.set_text(format!(
            "Cache : Hit-Rate {:.1}% {slots_info}",
            snap.tier2_hit_rate() * 100.0
        ));

        if let Some(tray) = &self.tray_icon {
            let vram_tip = if sys.vram_total_gb > 0.0 {
                match sys.gpu_temp_c {
                    Some(t) => format!(
                        "VRAM: {:.1}/{:.1} GB ({t}°C)",
                        sys.vram_used_gb, sys.vram_total_gb
                    ),
                    None => format!("VRAM: {:.1}/{:.1} GB", sys.vram_used_gb, sys.vram_total_gb),
                }
            } else {
                "VRAM: N/A".to_string()
            };
            let tooltip = format!(
                "smartLLM {} • {model_label}\nCPU: {:.0}% | RAM: {:.1}/{:.1} GB\n{vram_tip} | ↓ {net_down}",
                crate::version::FULL_VERSION,
                sys.cpu_percent,
                sys.ram_used_gb,
                sys.ram_total_gb
            );
            let _ = tray.set_tooltip(Some(&tooltip));
        }
    }

    fn draw_dashboard_tab(&mut self, ui: &mut egui::Ui) {
        let sys = self.sysmon.snapshot();

        // 0. Strip Monitor Resource Live (CPU • RAM • VRAM • Network)
        ui.columns(4, |cols| {
            let draw_card = |ui: &mut egui::Ui, add_contents: &dyn Fn(&mut egui::Ui)| {
                egui::Frame::group(ui.style())
                    .fill(Color32::from_rgb(15, 23, 42))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(51, 65, 85)))
                    .corner_radius(8.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        add_contents(ui);
                    });
            };

            // CPU
            draw_card(&mut cols[0], &|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("CPU").strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.monospace(format!("{:.0}%", sys.cpu_percent));
                    });
                });
                ui.add(
                    egui::ProgressBar::new((sys.cpu_percent / 100.0).clamp(0.0, 1.0))
                        .fill(usage_color(sys.cpu_percent))
                        .desired_height(7.0),
                );
            });

            // RAM
            draw_card(&mut cols[1], &|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("RAM").strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.monospace(format!(
                            "{:.1}/{:.1} GB ({:.0}%)",
                            sys.ram_used_gb, sys.ram_total_gb, sys.ram_percent
                        ));
                    });
                });
                ui.add(
                    egui::ProgressBar::new((sys.ram_percent / 100.0).clamp(0.0, 1.0))
                        .fill(usage_color(sys.ram_percent))
                        .desired_height(7.0),
                );
            });

            // VRAM GPU
            let gpu_title = sys.gpu_name.as_deref().unwrap_or("VRAM GPU");
            let vram_right = if sys.vram_total_gb > 0.0 {
                match sys.gpu_temp_c {
                    Some(t) => format!(
                        "{:.1}/{:.1} GB • {t}°C",
                        sys.vram_used_gb, sys.vram_total_gb
                    ),
                    None => format!("{:.1}/{:.1} GB", sys.vram_used_gb, sys.vram_total_gb),
                }
            } else {
                "N/A".to_string()
            };
            draw_card(&mut cols[2], &|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(gpu_title).strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.monospace(&vram_right);
                    });
                });
                ui.add(
                    egui::ProgressBar::new((sys.vram_percent / 100.0).clamp(0.0, 1.0))
                        .fill(usage_color(sys.vram_percent))
                        .desired_height(7.0),
                );
            });

            // Network (Down / Up)
            draw_card(&mut cols[3], &|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Network").strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("↓ {}", format_speed_bps(sys.net_rx_bps)))
                                .monospace()
                                .color(Color32::from_rgb(74, 222, 128)),
                        );
                    });
                });
                ui.label(
                    RichText::new(format!("↑ {}", format_speed_bps(sys.net_tx_bps)))
                        .size(11.0)
                        .monospace()
                        .color(Color32::from_rgb(148, 163, 184)),
                );
            });
        });

        ui.add_space(6.0);

        // 1. 3 Kartu Ringkasan Utama (KPI Cards)
        ui.columns(3, |cols| {
            let (model_val, model_sub) = if let Some(store) = &self.store {
                let m = store.manifest();
                (
                    m.model_name.clone(),
                    format!(
                        "{} Layer • {} Expert ({} bagian)",
                        m.num_layers,
                        m.num_experts,
                        m.shards.len()
                    ),
                )
            } else {
                (
                    "Belum Dimuat".to_string(),
                    "Klik tombol Dummy di bawah untuk mulai".to_string(),
                )
            };
            draw_kpi_card(
                &mut cols[0],
                "1. Model Aktif",
                &model_val,
                &model_sub,
                Color32::from_rgb(226, 232, 240),
            );

            let cuda_gpus = crate::engine::ffi::GpuBackend::cuda_device_count();
            let perf_val = if self.last_tok_per_sec > 0.0 {
                format!("{:.2} tok/s", self.last_tok_per_sec)
            } else if cuda_gpus > 0 {
                "CUDA Siap".to_string()
            } else {
                "CPU 24-Core".to_string()
            };
            let perf_sub = format!(
                "Mode: {} • VRAM {:.1} GB",
                self.compute_backend.label(),
                self.vram_budget_gb
            );
            draw_kpi_card(
                &mut cols[1],
                "2. Performa & Compute",
                &perf_val,
                &perf_sub,
                Color32::from_rgb(34, 211, 238),
            );

            let ready_count = self
                .local_library
                .iter()
                .filter(|e| crate::engine::model_runner::is_runnable_hf_dir(&e.path))
                .count();
            let api_val = if self.is_server_running() {
                format!("AKTIF :{} ({} model)", self.server_port, ready_count)
            } else {
                format!("OFF ({} model siap)", ready_count)
            };
            let api_sub = format!(
                "http://127.0.0.1:{}/v1  •  Autorun: {}",
                self.server_port,
                if self.auto_start_server { "ON" } else { "OFF" }
            );
            draw_kpi_card(
                &mut cols[2],
                "3. API Server & Library",
                &api_val,
                &api_sub,
                Color32::from_rgb(165, 180, 252),
            );
        });

        ui.add_space(8.0);

        // 1.5 Panel Kontrol API Server (Start / Restart / Stop, Port, Kuota VRAM & RAM)
        let server_alive = self.is_server_running();
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(15, 23, 42))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Kontrol API Server (smart_llm)").strong());
                    if server_alive {
                        ui.label(
                            RichText::new(format!(
                                "● AKTIF (http://127.0.0.1:{})",
                                self.server_port
                            ))
                            .color(Color32::from_rgb(74, 222, 128))
                            .strong(),
                        );
                    } else {
                        ui.label(
                            RichText::new("○ BERHENTI").color(Color32::from_rgb(148, 163, 184)),
                        );
                    }
                    ui.separator();
                    ui.add_enabled_ui(!server_alive, |ui| {
                        if ui
                            .button(RichText::new("Start").color(Color32::from_rgb(74, 222, 128)))
                            .clicked()
                        {
                            self.start_server();
                        }
                    });
                    ui.add_enabled_ui(server_alive, |ui| {
                        if ui.button("Restart").clicked() {
                            self.restart_server();
                        }
                        if ui
                            .button(RichText::new("Stop").color(Color32::from_rgb(248, 113, 113)))
                            .clicked()
                        {
                            self.stop_server();
                        }
                    });
                    ui.separator();
                    if ui
                        .checkbox(&mut self.auto_start_server, "Autorun saat dibuka")
                        .changed()
                    {
                        self.persist_settings();
                        self.push_log(if self.auto_start_server {
                            "Pengaturan disimpan: API Server akan otomatis berjalan saat aplikasi dibuka."
                        } else {
                            "Pengaturan disimpan: API Server tidak otomatis berjalan saat aplikasi dibuka."
                        });
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    let mut cfg_changed = false;
                    ui.label("Port:");
                    cfg_changed |= ui
                        .add(egui::DragValue::new(&mut self.server_port).range(1024..=65535))
                        .changed();
                    ui.separator();
                    ui.label("Kuota VRAM:");
                    cfg_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.vram_budget_gb, 2.0..=8.0)
                                .step_by(0.5)
                                .suffix(" GB"),
                        )
                        .changed();
                    ui.separator();
                    ui.label("Kuota RAM:");
                    cfg_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.ram_budget_gb, 2.0..=24.0)
                                .step_by(1.0)
                                .suffix(" GB"),
                        )
                        .changed();
                    if cfg_changed {
                        self.persist_settings();
                    }
                });
            });

        ui.add_space(6.0);

        // 2. Panel Pengaturan Compute Backend (CUDA / CPU) & Preferensi
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(15, 23, 42))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(30, 41, 59)))
            .corner_radius(8.0)
            .inner_margin(10.0)
            .show(ui, |ui| {
                let cuda_compiled = !crate::engine::ffi::GpuBackend::is_mock();
                let cuda_gpus = crate::engine::ffi::GpuBackend::cuda_device_count();
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Akselerasi Compute (CUDA GPU / CPU)")
                            .strong()
                            .color(Color32::from_rgb(248, 250, 252)),
                    );
                    let (badge_txt, badge_col) = if cuda_compiled && cuda_gpus > 0 {
                        (
                            format!("CUDA AKTIF ({cuda_gpus} GPU)"),
                            Color32::from_rgb(34, 197, 94),
                        )
                    } else if cuda_compiled {
                        (
                            "CUDA BUILD (GPU tidak terdeteksi)".to_string(),
                            Color32::from_rgb(250, 204, 21),
                        )
                    } else {
                        (
                            "CPU-MOCK BUILD (build -Cuda untuk aktifkan GPU)".to_string(),
                            Color32::from_rgb(148, 163, 184),
                        )
                    };
                    ui.label(RichText::new(format!("[{badge_txt}]")).size(11.5).strong().color(badge_col));
                });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Mode Compute:").size(12.0));
                    let mut changed = false;
                    egui::ComboBox::from_id_salt("compute_backend_combo")
                        .selected_text(self.compute_backend.label())
                        .width(260.0)
                        .show_ui(ui, |ui| {
                            use crate::engine::model_runner::ComputeBackend;
                            for opt in [
                                ComputeBackend::Auto,
                                ComputeBackend::Cuda,
                                ComputeBackend::Hybrid,
                                ComputeBackend::CpuOnly,
                            ] {
                                if ui
                                    .selectable_value(&mut self.compute_backend, opt, opt.label())
                                    .changed()
                                {
                                    changed = true;
                                }
                            }
                        });
                    if changed {
                        self.persist_settings();
                        self.push_log(format!(
                            "Compute Backend diubah ke: {}",
                            self.compute_backend.label()
                        ));
                    }

                    ui.separator();
                    if ui.button("Buka File Model...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Shard Manifest", &["json"])
                            .pick_file()
                        {
                            self.load_manifest_from_path(path);
                        }
                    }

                    ui.separator();
                    if ui
                        .checkbox(
                            &mut self.start_in_tray,
                            "Buka langsung ke System Tray (Open to Tray)",
                        )
                        .changed()
                    {
                        self.persist_settings();
                        self.push_log(if self.start_in_tray {
                            "Pengaturan disimpan: aplikasi akan langsung masuk ke System Tray saat dibuka."
                        } else {
                            "Pengaturan disimpan: aplikasi akan langsung membuka jendela saat dibuka."
                        });
                    }
                });

                ui.add_space(4.0);
                egui::CollapsingHeader::new(
                    RichText::new("Alat Uji / Debug (Dummy MoE & Simulasi Cache)")
                        .size(11.5)
                        .color(Color32::from_rgb(148, 163, 184)),
                )
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(
                                RichText::new("1. Buat & Muat Model Uji (Dummy)")
                                    .strong()
                                    .color(Color32::from_rgb(34, 211, 238)),
                            )
                            .clicked()
                        {
                            self.generate_and_load_dummy();
                        }
                        ui.add_enabled_ui(self.store.is_some(), |ui| {
                            if ui
                                .button(
                                    RichText::new("2. Jalankan Simulasi 50 Token")
                                        .strong()
                                        .color(Color32::from_rgb(165, 180, 252)),
                                )
                                .clicked()
                            {
                                self.run_zipfian_sim(50);
                            }
                            if ui.button("Reset Cache").clicked() {
                                if let Some(pool) = &self.pool {
                                    let _ = pool.reset();
                                    self.metrics.reset();
                                    self.sim_step = 0;
                                    self.push_log("Cache RAM & statistik di-reset.");
                                }
                            }
                        });
                    });
                });
            });

        ui.add_space(8.0);

        // 3. Visualisasi Kartu Slot RAM + Rencana VRAM 8 GB
        ui.columns(2, |cols| {
                    cols[0].group(|ui| {
                        ui.label(RichText::new("Isi Slot RAM Saat Ini (Tier 2)").strong());
                        ui.label(
                            RichText::new(
                                "Menampilkan bagian model apa saja yang sedang 'panas' dan ditahan di RAM.",
                            )
                            .size(11.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(4.0);

                        if let Some(pool) = &self.pool {
                            let slots = pool.slot_snapshots();
                            let max_score = slots
                                .iter()
                                .map(|s| s.effective_score)
                                .fold(1.0_f64, f64::max);

                            for s in &slots {
                                let occupied = s.occupant.is_some();
                                let border = if occupied {
                                    Color32::from_rgb(34, 211, 238)
                                } else {
                                    Color32::from_rgb(51, 65, 85)
                                };
                                egui::Frame::group(ui.style())
                                    .fill(Color32::from_rgb(11, 17, 32))
                                    .stroke(Stroke::new(1.0_f32, border))
                                    .corner_radius(6.0)
                                    .inner_margin(8.0)
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(format!("Slot RAM #{}", s.slot_idx + 1))
                                                    .strong(),
                                            );
                                            if let Some(key) = s.occupant {
                                                ui.label(
                                                    RichText::new(friendly_shard_label(key))
                                                        .color(Color32::from_rgb(34, 211, 238))
                                                        .strong(),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "Skor Panas: {:.2}",
                                                                s.effective_score
                                                            ))
                                                            .size(11.5)
                                                            .color(Color32::from_rgb(
                                                                165, 180, 252,
                                                            )),
                                                        );
                                                    },
                                                );
                                            } else {
                                                ui.label(
                                                    RichText::new("KOSONG")
                                                        .color(Color32::from_rgb(100, 116, 139)),
                                                );
                                            }
                                        });
                                        if occupied {
                                            let frac = (s.effective_score / max_score)
                                                .clamp(0.05, 1.0)
                                                as f32;
                                            ui.add(
                                                egui::ProgressBar::new(frac)
                                                    .fill(Color32::from_rgb(34, 211, 238))
                                                    .desired_height(5.0),
                                            );
                                        }
                                    });
                            }
                        } else {
                            ui.label("Belum ada slot aktif. Muat model uji terlebih dahulu.");
                        }
                    });

                    cols[1].group(|ui| {
                        ui.label(
                            RichText::new("Rencana Pembagian VRAM 8 GB (Target GPU Fase 2)")
                                .strong(),
                        );
                        ui.label(
                            RichText::new(
                                "Saat modul CUDA aktif di Fase 2, VRAM RTX 4070 8 GB dibagi agar tidak pernah kehabisan memori (OOM):",
                            )
                            .size(11.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.add_space(6.0);

                        let budget = [
                            (
                                "Sistem GPU & Workspace",
                                0.6_f32,
                                Color32::from_rgb(100, 116, 139),
                            ),
                            (
                                "Memori Percakapan (KV-Cache)",
                                1.5_f32,
                                Color32::from_rgb(99, 102, 241),
                            ),
                            (
                                "Bagian Inti Dikunci Permanen (Tier 0)",
                                2.3_f32,
                                Color32::from_rgb(14, 165, 233),
                            ),
                            (
                                "Slot Expert Terpanas (Tier 1)",
                                3.6_f32,
                                Color32::from_rgb(34, 211, 238),
                            ),
                        ];
                        for (label, gb, color) in budget {
                            ui.horizontal(|ui| {
                                ui.label(label);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.monospace(format!("{gb:.1} GB"));
                                    },
                                );
                            });
                            ui.add(
                                egui::ProgressBar::new(gb / 8.0)
                                    .fill(color)
                                    .desired_height(9.0),
                            );
                            ui.add_space(3.0);
                        }
                    });
                });

        ui.add_space(6.0);

        // 4. Bagian Lanjutan & Teknis (Terlipat agar layar utama tetap bersih)
        if let Some(store) = &self.store {
            let entries: Vec<ShardKey> = store
                .manifest()
                .shards
                .iter()
                .take(24)
                .map(|e| e.key())
                .collect();
            egui::CollapsingHeader::new("Uji Klik Bagian Model Secara Manual")
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(
                                    "Klik salah satu tombol untuk memuatnya ke Slot RAM. Warna biru terang berarti sudah ada di RAM:",
                                )
                                .size(11.0)
                                .color(Color32::from_rgb(148, 163, 184)),
                            );
                            ui.horizontal_wrapped(|ui| {
                                for key in entries {
                                    let in_pool =
                                        self.pool.as_ref().is_some_and(|p| p.contains(key));
                                    let label = compact_shard_label(key);
                                    let text = if in_pool {
                                        RichText::new(format!("* {label}"))
                                            .color(Color32::from_rgb(34, 211, 238))
                                    } else {
                                        RichText::new(label)
                                    };
                                    if ui.button(text).clicked() {
                                        self.access_shard(key);
                                    }
                                }
                            });
                        });
        }

        egui::CollapsingHeader::new(
            "Pengaturan Lanjutan & Detail Teknis (Alignment 128B / Pointer)",
        )
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Path Manifest:");
                ui.add(egui::TextEdit::singleline(&mut self.manifest_input).desired_width(340.0));
                if ui.button("Muat Path").clicked() {
                    let path = PathBuf::from(self.manifest_input.trim());
                    self.load_manifest_from_path(path);
                }
            });
            ui.horizontal(|ui| {
                ui.label("Jumlah Slot RAM:");
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut self.num_slots, 2..=16))
                    .changed();
                ui.label("Decay gamma:");
                changed |= ui
                    .add(egui::Slider::new(&mut self.decay_gamma, 0.50..=0.99).step_by(0.01))
                    .changed();
                if changed && self.store.is_some() {
                    self.rebuild_pool();
                }
                if changed {
                    self.persist_settings();
                }
            });

            if let Some(pool) = &self.pool {
                ui.add_space(4.0);
                egui::Grid::new("tech_slots_grid")
                    .striped(true)
                    .min_col_width(110.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("Slot").strong());
                        ui.label(RichText::new("Shard ID").strong());
                        ui.label(RichText::new("Skor").strong());
                        ui.label(RichText::new("Ukuran").strong());
                        ui.label(RichText::new("Pointer (128B Aligned)").strong());
                        ui.end_row();

                        for s in pool.slot_snapshots() {
                            ui.monospace(format!("#{}", s.slot_idx));
                            ui.monospace(s.occupant_id.as_deref().unwrap_or("EMPTY"));
                            ui.monospace(format!("{:.3}", s.effective_score));
                            ui.monospace(format!("{} B", s.used_len));
                            ui.monospace(format!(
                                "0x{:x} (mod128={})",
                                s.aligned_addr,
                                s.aligned_addr % MIN_ALIGNMENT_BYTES
                            ));
                            ui.end_row();
                        }
                    });
            }
        });

        egui::CollapsingHeader::new("Log Aktivitas & Log API Server (Live)")
            .default_open(true)
            .show(ui, |ui| {
                ui.columns(2, |cols| {
                    cols[0].label(
                        RichText::new("Log Aktivitas GUI")
                            .size(11.5)
                            .strong()
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                    egui::ScrollArea::vertical()
                        .id_salt("gui_activity_log_scroll")
                        .max_height(120.0)
                        .stick_to_bottom(true)
                        .show(&mut cols[0], |ui| {
                            for line in &self.logs {
                                ui.monospace(line);
                            }
                        });

                    cols[1].horizontal(|ui| {
                        ui.label(
                            RichText::new("Log API Server (Live)")
                                .size(11.5)
                                .strong()
                                .color(Color32::from_rgb(34, 211, 238)),
                        );
                        if ui.small_button("Bersihkan").clicked() {
                            self.server_logs.clear();
                        }
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("api_server_log_scroll")
                        .max_height(120.0)
                        .stick_to_bottom(true)
                        .show(&mut cols[1], |ui| {
                            for line in &self.server_logs {
                                ui.monospace(line);
                            }
                        });
                });
            });
    }
}
