pub mod app;
pub mod icon;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui;
use serde::{Deserialize, Serialize};

use crate::engine::model_runner::ComputeBackend;

use self::app::SmartLlmGuiApp;

/// Persisted window geometry (position & inner size) restored across app launches.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowState {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

pub fn window_state_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = env::var("APPDATA") {
        return PathBuf::from(appdata)
            .join("smartLLM")
            .join("window_state.json");
    }
    PathBuf::from("target/smartllm_window_state.json")
}

pub fn running_hwnd_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = env::var("APPDATA") {
        return PathBuf::from(appdata)
            .join("smartLLM")
            .join("running.hwnd");
    }
    PathBuf::from("target/smartllm_running.hwnd")
}

pub fn save_running_hwnd(hwnd: isize) {
    if hwnd == 0 {
        return;
    }
    let path = running_hwnd_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(path, hwnd.to_string());
}

pub fn load_running_hwnd() -> Option<isize> {
    fs::read_to_string(running_hwnd_path())
        .ok()?
        .trim()
        .parse::<isize>()
        .ok()
        .filter(|&h| h != 0)
}

/// Persisted user preferences restored automatically on next launch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub download_root_dir: String,
    pub last_manifest_path: String,
    pub num_slots: usize,
    pub decay_gamma: f64,
    pub start_in_tray: bool,
    pub last_tab: String,
    pub hf_search_query: String,
    pub server_port: u16,
    pub vram_budget_gb: f32,
    pub ram_budget_gb: f32,
    pub compute_backend: ComputeBackend,
    pub auto_start_server: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            download_root_dir: if cfg!(target_os = "windows") {
                r"D:\models".to_string()
            } else {
                "models".to_string()
            },
            last_manifest_path: "target/gui_dummy_moe/shard_index.json".to_string(),
            num_slots: 4,
            decay_gamma: 0.90,
            start_in_tray: false,
            last_tab: "dashboard".to_string(),
            hf_search_query: "MoE".to_string(),
            server_port: 8080,
            vram_budget_gb: 7.5,
            ram_budget_gb: 12.0,
            compute_backend: ComputeBackend::Auto,
            auto_start_server: false,
        }
    }
}

pub fn app_settings_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = env::var("APPDATA") {
        return PathBuf::from(appdata)
            .join("smartLLM")
            .join("app_settings.json");
    }
    PathBuf::from("target/smartllm_app_settings.json")
}

pub fn load_app_settings() -> AppSettings {
    let mut s = fs::read_to_string(app_settings_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<AppSettings>(&raw).ok())
        .unwrap_or_default();
    if s.download_root_dir.trim().is_empty() {
        s.download_root_dir = AppSettings::default().download_root_dir;
    }
    s.num_slots = s.num_slots.clamp(2, 16);
    if !(0.50..=0.99).contains(&s.decay_gamma) || s.decay_gamma.is_nan() {
        s.decay_gamma = 0.90;
    }
    s
}

pub fn save_app_settings(settings: &AppSettings) {
    let path = app_settings_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(settings) {
        let _ = fs::write(path, json);
    }
}

pub fn load_window_state() -> Option<WindowState> {
    let raw = fs::read_to_string(window_state_path()).ok()?;
    let st: WindowState = serde_json::from_str(&raw).ok()?;
    if st.width.is_finite()
        && st.height.is_finite()
        && st.x.is_finite()
        && st.y.is_finite()
        && st.width >= 720.0
        && st.height >= 500.0
        && (-4000.0..=10000.0).contains(&st.x)
        && (-4000.0..=10000.0).contains(&st.y)
    {
        Some(st)
    } else {
        None
    }
}

pub fn save_window_state(state: WindowState) {
    let path = window_state_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&state) {
        let _ = fs::write(path, json);
    }
}

/// Launches the smartLLM desktop dashboard with a Windows/cross-platform system tray icon.
pub fn run_gui(initial_manifest: Option<PathBuf>) -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title(format!(
            "smartLLM {} — Hybrid Tiered Inference Engine",
            crate::version::FULL_VERSION
        ))
        .with_inner_size([960.0, 680.0])
        .with_min_inner_size([720.0, 500.0])
        .with_icon(Arc::new(icon::build_viewport_icon()));

    if let Some(st) = load_window_state() {
        viewport = viewport
            .with_inner_size([st.width, st.height])
            .with_position([st.x, st.y]);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "smartLLM",
        options,
        Box::new(move |cc| Ok(Box::new(SmartLlmGuiApp::new(cc, initial_manifest)))),
    )
}
