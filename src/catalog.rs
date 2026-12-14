use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;

use serde::{Deserialize, Serialize};

const EMBEDDED_CATALOG_JSON: &str = include_str!("../catalog/models_catalog.json");

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Single curated model entry from `catalog/models_catalog.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub arch: String,
    pub params_total: String,
    pub params_active: String,
    pub size_bf16_gb: f64,
    pub size_w4_gb: f64,
    pub vram_fit: String,
    pub fit_note: String,
    pub hf_url: String,
}

/// Root curated catalog document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub version: u32,
    pub models: Vec<CatalogModel>,
}

/// Live Hugging Face search result returned by `scripts/hf_catalog.py search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfSearchItem {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: String,
    pub hf_url: String,
    #[serde(default)]
    pub params_label: String,
    #[serde(default)]
    pub size_bf16_gb: f64,
    #[serde(default)]
    pub size_w4_gb: f64,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub vram_fit: String,
    #[serde(default)]
    pub fit_note: String,
}

/// Live progress snapshot emitted during a background model download.
#[derive(Debug, Clone, Default)]
pub struct DownloadProgress {
    pub repo: String,
    pub file: String,
    pub file_index: usize,
    pub total_files: usize,
    pub file_done: u64,
    pub file_total: u64,
    pub total_done: u64,
    pub total_bytes: u64,
    pub speed_mbps: f64,
}

/// Events emitted by background search, download, and sharding threads.
#[derive(Debug, Clone)]
pub enum CatalogEvent {
    SearchResults(Result<Vec<HfSearchItem>, String>),
    DownloadStarted {
        repo: String,
        total_files: usize,
        total_bytes: u64,
    },
    DownloadProgress(DownloadProgress),
    DownloadFinished {
        repo: String,
        out_dir: PathBuf,
    },
    DownloadError {
        repo: String,
        message: String,
    },
    ShardFinished {
        manifest_path: PathBuf,
    },
    ShardError(String),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum HfDownloadLine {
    Start {
        repo: String,
        total_files: usize,
        total_bytes: u64,
    },
    Progress {
        file: String,
        file_index: usize,
        total_files: usize,
        file_done: u64,
        file_total: u64,
        total_done: u64,
        total_bytes: u64,
        speed_mbps: f64,
    },
    Done {
        repo: String,
        out_dir: String,
    },
    Error {
        message: String,
    },
}

/// Resolves a workspace-relative file (e.g. `scripts/hf_catalog.py`) from either the current
/// working directory or ancestor directories of the running executable (`target/debug/*.exe`).
pub fn find_project_file(rel_path: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(rel_path);
    if direct.is_file() {
        return Some(direct);
    }
    if let Ok(exe) = env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..5 {
            let Some(d) = dir else { break };
            let cand = d.join(rel_path);
            if cand.is_file() {
                return Some(cand);
            }
            dir = d.parent();
        }
    }
    None
}

/// Loads the curated model catalog from disk if present, otherwise uses the embedded catalog.
pub fn load_catalog(path: Option<&Path>) -> Result<ModelCatalog, String> {
    if let Some(p) = path {
        if p.exists() {
            let raw = fs::read_to_string(p)
                .map_err(|e| format!("Gagal membaca '{}': {e}", p.display()))?;
            return serde_json::from_str(&raw)
                .map_err(|e| format!("JSON katalog tidak valid: {e}"));
        }
    }
    if let Some(resolved) = find_project_file("catalog/models_catalog.json") {
        if let Ok(raw) = fs::read_to_string(&resolved) {
            if let Ok(cat) = serde_json::from_str(&raw) {
                return Ok(cat);
            }
        }
    }
    serde_json::from_str(EMBEDDED_CATALOG_JSON)
        .map_err(|e| format!("Embedded catalog invalid: {e}"))
}

/// Converts a Hugging Face repo ID (e.g. `allenai/OLMoE-1B-7B`) into a safe folder slug.
pub fn repo_slug(repo_id: &str) -> String {
    repo_id
        .trim()
        .replace('/', "__")
        .replace(['\\', ':', '*', '?', '"', '<', '>', '|'], "_")
}

/// Status of a locally detected model directory inside the download root folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalModelStatus {
    Incomplete,
    ShardedReady,
    DownloadedRaw,
    EmptyOrOther,
}

/// Summary of a model folder discovered on disk (downloaded by smartLLM or copied manually).
#[derive(Debug, Clone)]
pub struct LocalModelEntry {
    pub folder_name: String,
    pub path: PathBuf,
    pub repo_id_guess: Option<String>,
    pub safetensors_count: usize,
    pub part_count: usize,
    pub first_part_name: Option<String>,
    pub total_bytes: u64,
    pub manifest_path: Option<PathBuf>,
    pub status: LocalModelStatus,
}

fn dir_stats_recursive(
    dir: &Path,
    st_count: &mut usize,
    part_count: &mut usize,
    first_part: &mut Option<String>,
    bytes: &mut u64,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            dir_stats_recursive(&p, st_count, part_count, first_part, bytes);
        } else if let Ok(meta) = entry.metadata() {
            *bytes = bytes.saturating_add(meta.len());
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if ext.eq_ignore_ascii_case("safetensors") {
                    *st_count += 1;
                } else if ext.eq_ignore_ascii_case("part") {
                    *part_count += 1;
                    if first_part.is_none() {
                        *first_part = p
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string());
                    }
                }
            }
        }
    }
}

/// Scans `root_dir` for all local model folders (including incomplete `.part` downloads and
/// manually copied Hugging Face checkpoints).
pub fn scan_local_library(root_dir: &Path) -> Vec<LocalModelEntry> {
    let Ok(entries) = fs::read_dir(root_dir) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let folder_name = entry.file_name().to_string_lossy().to_string();
        // Skip paired `_sharded` output folders as separate raw entries; they link to their base model.
        if folder_name.ends_with("_sharded") {
            let base_name = folder_name.trim_end_matches("_sharded");
            if root_dir.join(base_name).is_dir() {
                continue;
            }
        }

        let mut st_count = 0usize;
        let mut part_count = 0usize;
        let mut first_part_name = None;
        let mut total_bytes = 0u64;
        dir_stats_recursive(
            &path,
            &mut st_count,
            &mut part_count,
            &mut first_part_name,
            &mut total_bytes,
        );

        let direct_manifest = path.join("shard_index.json");
        let paired_manifest = root_dir
            .join(format!("{folder_name}_sharded"))
            .join("shard_index.json");
        let manifest_path = if direct_manifest.is_file() {
            Some(direct_manifest)
        } else if paired_manifest.is_file() {
            Some(paired_manifest)
        } else {
            None
        };

        let status = if part_count > 0 {
            LocalModelStatus::Incomplete
        } else if manifest_path.is_some() {
            LocalModelStatus::ShardedReady
        } else if st_count > 0 {
            LocalModelStatus::DownloadedRaw
        } else {
            LocalModelStatus::EmptyOrOther
        };

        let repo_id_guess = if folder_name.contains("__") {
            Some(folder_name.replacen("__", "/", 1))
        } else {
            None
        };

        out.push(LocalModelEntry {
            folder_name,
            path,
            repo_id_guess,
            safetensors_count: st_count,
            part_count,
            first_part_name,
            total_bytes,
            manifest_path,
            status,
        });
    }

    out.sort_by(|a, b| a.folder_name.to_lowercase().cmp(&b.folder_name.to_lowercase()));
    out
}

/// Deletes a local model directory (and its paired `_sharded` directory if present).
pub fn delete_local_model(path: &Path) -> Result<(), String> {
    if path.exists() {
        fs::remove_dir_all(path)
            .map_err(|e| format!("Gagal menghapus '{}': {e}", path.display()))?;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let sharded = parent.join(format!("{}_sharded", name.to_string_lossy()));
        if sharded.is_dir() {
            let _ = fs::remove_dir_all(&sharded);
        }
    }
    Ok(())
}

/// Checks whether a local directory already contains at least one `.safetensors` file.
pub fn dir_has_safetensors(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            return true;
        }
    }
    false
}

/// Locates a real Python 3 executable on Windows/Linux, skipping Windows Store alias stubs.
pub fn find_python_exe() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            let base = PathBuf::from(&local_app_data);
            let preferred = base.join("Python/pythoncore-3.14-64/python.exe");
            if preferred.is_file() {
                return Some(preferred);
            }
            for parent in [base.join("Python"), base.join("Programs/Python")] {
                if let Ok(entries) = fs::read_dir(parent) {
                    for entry in entries.flatten() {
                        let cand = entry.path().join("python.exe");
                        if cand.is_file() {
                            return Some(cand);
                        }
                    }
                }
            }
        }
    }

    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let dir_str = dir.to_string_lossy().to_ascii_lowercase();
            if dir_str.contains("windowsapps") {
                continue;
            }
            for exe_name in ["python.exe", "python3", "python"] {
                let cand = dir.join(exe_name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn configure_hidden_command(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

/// Searches Hugging Face Hub in a background thread using `scripts/hf_catalog.py`.
pub fn spawn_hf_search(query: String, limit: usize, tx: mpsc::Sender<CatalogEvent>) {
    thread::spawn(move || {
        let Some(python) = find_python_exe() else {
            let _ = tx.send(CatalogEvent::SearchResults(Err(
                "Python 3 tidak ditemukan di sistem.".to_string(),
            )));
            return;
        };

        let Some(script) = find_project_file("scripts/hf_catalog.py") else {
            let _ = tx.send(CatalogEvent::SearchResults(Err(
                "Script 'scripts/hf_catalog.py' tidak ditemukan.".to_string(),
            )));
            return;
        };

        let mut cmd = Command::new(&python);
        cmd.arg(script)
            .arg("search")
            .arg("--query")
            .arg(&query)
            .arg("--limit")
            .arg(limit.to_string());
        configure_hidden_command(&mut cmd);

        match cmd.output() {
            Ok(output) if output.status.success() => {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let parsed: Result<Vec<HfSearchItem>, String> = serde_json::from_str(&stdout)
                    .map_err(|e| format!("Gagal membaca hasil pencarian HF: {e}"));
                let _ = tx.send(CatalogEvent::SearchResults(parsed));
            }
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let msg = if stderr.trim().is_empty() {
                    format!("Pencarian Hugging Face gagal (exit {}).", output.status)
                } else {
                    format!("Pencarian Hugging Face gagal: {}", stderr.trim())
                };
                let _ = tx.send(CatalogEvent::SearchResults(Err(msg)));
            }
            Err(err) => {
                let _ = tx.send(CatalogEvent::SearchResults(Err(format!(
                    "Gagal menjalankan Python: {err}"
                ))));
            }
        }
    });
}

/// Downloads a Hugging Face repository in a background thread with live progress events.
pub fn spawn_hf_download(
    repo_id: String,
    out_dir: PathBuf,
    cancel_flag: Arc<AtomicBool>,
    tx: mpsc::Sender<CatalogEvent>,
) {
    thread::spawn(move || {
        let Some(python) = find_python_exe() else {
            let _ = tx.send(CatalogEvent::DownloadError {
                repo: repo_id,
                message: "Python 3 tidak ditemukan di sistem.".to_string(),
            });
            return;
        };

        let Some(script) = find_project_file("scripts/hf_catalog.py") else {
            let _ = tx.send(CatalogEvent::DownloadError {
                repo: repo_id,
                message: "Script 'scripts/hf_catalog.py' tidak ditemukan.".to_string(),
            });
            return;
        };

        let mut cmd = Command::new(&python);
        cmd.arg(script)
            .arg("download")
            .arg("--repo")
            .arg(&repo_id)
            .arg("--out-dir")
            .arg(&out_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_hidden_command(&mut cmd);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                let _ = tx.send(CatalogEvent::DownloadError {
                    repo: repo_id,
                    message: format!("Gagal menjalankan proses download: {err}"),
                });
                return;
            }
        };

        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = tx.send(CatalogEvent::DownloadError {
                repo: repo_id,
                message: "Gagal membuka stdout proses download.".to_string(),
            });
            return;
        };

        let reader = BufReader::new(stdout);
        let mut saw_terminal_event = false;

        for line in reader.lines() {
            if cancel_flag.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = tx.send(CatalogEvent::DownloadError {
                    repo: repo_id.clone(),
                    message: format!(
                        "Download '{repo_id}' dibatalkan (file .part tersimpan untuk resume)."
                    ),
                });
                return;
            }

            let Ok(line_str) = line else {
                break;
            };
            let trimmed = line_str.trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Ok(evt) = serde_json::from_str::<HfDownloadLine>(trimmed) {
                match evt {
                    HfDownloadLine::Start {
                        repo,
                        total_files,
                        total_bytes,
                    } => {
                        let _ = tx.send(CatalogEvent::DownloadStarted {
                            repo,
                            total_files,
                            total_bytes,
                        });
                    }
                    HfDownloadLine::Progress {
                        file,
                        file_index,
                        total_files,
                        file_done,
                        file_total,
                        total_done,
                        total_bytes,
                        speed_mbps,
                    } => {
                        let _ = tx.send(CatalogEvent::DownloadProgress(DownloadProgress {
                            repo: repo_id.clone(),
                            file,
                            file_index,
                            total_files,
                            file_done,
                            file_total,
                            total_done,
                            total_bytes,
                            speed_mbps,
                        }));
                    }
                    HfDownloadLine::Done { repo, out_dir } => {
                        saw_terminal_event = true;
                        let _ = tx.send(CatalogEvent::DownloadFinished {
                            repo,
                            out_dir: PathBuf::from(out_dir),
                        });
                    }
                    HfDownloadLine::Error { message } => {
                        saw_terminal_event = true;
                        let _ = tx.send(CatalogEvent::DownloadError {
                            repo: repo_id.clone(),
                            message,
                        });
                    }
                }
            }
        }

        let status = child.wait();
        if !saw_terminal_event {
            match status {
                Ok(s) if s.success() => {
                    let _ = tx.send(CatalogEvent::DownloadFinished {
                        repo: repo_id,
                        out_dir,
                    });
                }
                Ok(s) => {
                    let _ = tx.send(CatalogEvent::DownloadError {
                        repo: repo_id,
                        message: format!("Download berhenti dengan status {s}."),
                    });
                }
                Err(e) => {
                    let _ = tx.send(CatalogEvent::DownloadError {
                        repo: repo_id,
                        message: format!("Error menunggu proses download: {e}"),
                    });
                }
            }
        }
    });
}

/// Runs `scripts/shard_model.py shard-hf` in a background thread to shard a downloaded model.
pub fn spawn_shard_model(
    input_dir: PathBuf,
    out_dir: PathBuf,
    arch: String,
    model_name: String,
    tx: mpsc::Sender<CatalogEvent>,
) {
    thread::spawn(move || {
        let Some(python) = find_python_exe() else {
            let _ = tx.send(CatalogEvent::ShardError(
                "Python 3 tidak ditemukan di sistem.".to_string(),
            ));
            return;
        };

        let Some(script) = find_project_file("scripts/shard_model.py") else {
            let _ = tx.send(CatalogEvent::ShardError(
                "Script 'scripts/shard_model.py' tidak ditemukan.".to_string(),
            ));
            return;
        };

        let mut cmd = Command::new(&python);
        cmd.arg(script)
            .arg("shard-hf")
            .arg("--input-dir")
            .arg(&input_dir)
            .arg("--out-dir")
            .arg(&out_dir)
            .arg("--arch")
            .arg(&arch)
            .arg("--model-name")
            .arg(&model_name);
        configure_hidden_command(&mut cmd);

        match cmd.output() {
            Ok(output) if output.status.success() => {
                let manifest_path = out_dir.join("shard_index.json");
                if manifest_path.is_file() {
                    let _ = tx.send(CatalogEvent::ShardFinished { manifest_path });
                } else {
                    let _ = tx.send(CatalogEvent::ShardError(
                        "Sharding selesai tetapi shard_index.json tidak ditemukan.".to_string(),
                    ));
                }
            }
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let _ = tx.send(CatalogEvent::ShardError(format!(
                    "Sharding gagal: {}",
                    stderr.trim()
                )));
            }
            Err(err) => {
                let _ = tx.send(CatalogEvent::ShardError(format!(
                    "Gagal menjalankan sharder: {err}"
                )));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_catalog_parses_and_has_valid_urls() {
        let cat = load_catalog(None).expect("embedded catalog should parse");
        assert_eq!(cat.version, 1);
        assert!(cat.models.len() >= 6);
        for m in &cat.models {
            assert!(!m.id.is_empty());
            assert!(
                m.hf_url.starts_with("https://huggingface.co/"),
                "invalid hf_url for {}: {}",
                m.id,
                m.hf_url
            );
        }
    }
}
