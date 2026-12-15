use std::env;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use smart_llm::memory::pinned_pool::{PinnedPool, PinnedPoolConfig};
use smart_llm::memory::sharder::Tier3ShardStore;
use smart_llm::memory::MIN_ALIGNMENT_BYTES;
use smart_llm::metrics::MetricsCollector;

fn print_usage() {
    println!("smartLLM Engine {} — Hybrid Tiered Inference CLI & Server", smart_llm::version::FULL_VERSION);
    println!();
    println!("Usage:");
    println!("  smart_llm --manifest <path/to/shard_index.json> [--slots N] [--slot-bytes BYTES]");
    println!("  smart_llm --serve [--port 8080] [--vram-gb 7.5] [--ram-gb 12.0] [--manifest <path>]");
    println!("  smart_llm --version");
}

fn discover_ready_models(models_dir: &std::path::Path) -> Vec<(String, PathBuf)> {
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return found;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && smart_llm::engine::model_runner::is_runnable_hf_dir(&path) {
            let folder = entry.file_name().to_string_lossy().to_string();
            let id = folder.replace("__", "/");
            found.push((id, path));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

fn decode_chunked_body(raw: &[u8]) -> String {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = String::from_utf8_lossy(&raw[pos..pos + rel_crlf]);
        let hex_part = size_str.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            break;
        }
        let end = (pos + chunk_len).min(raw.len());
        out.extend_from_slice(&raw[pos..end]);
        pos = (end + 2).min(raw.len());
    }
    String::from_utf8_lossy(&out).to_string()
}

fn read_http_request(s: &mut std::net::TcpStream) -> (String, String) {
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut sent_continue = false;

    loop {
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let end = pos + 4;
                        header_end = Some(end);
                        let headers_str = String::from_utf8_lossy(&raw[..end]);
                        for line in headers_str.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("content-length") {
                                    content_length = v.trim().parse().ok();
                                } else if k.eq_ignore_ascii_case("transfer-encoding")
                                    && v.to_ascii_lowercase().contains("chunked")
                                {
                                    is_chunked = true;
                                } else if k.eq_ignore_ascii_case("expect")
                                    && v.to_ascii_lowercase().contains("100-continue")
                                    && !sent_continue
                                {
                                    let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                                    let _ = s.flush();
                                    sent_continue = true;
                                }
                            }
                        }
                    }
                }
                if let Some(end) = header_end {
                    if is_chunked {
                        if raw[end..].windows(5).any(|w| w == b"0\r\n\r\n") {
                            break;
                        }
                    } else if let Some(cl) = content_length {
                        if raw.len() >= end + cl {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if raw.len() > 4 * 1024 * 1024 {
                    break;
                }
            }
        }
    }

    if let Some(end) = header_end {
        let headers = String::from_utf8_lossy(&raw[..end]).to_string();
        let body = if is_chunked {
            decode_chunked_body(&raw[end..])
        } else if let Some(cl) = content_length {
            let body_end = (end + cl).min(raw.len());
            String::from_utf8_lossy(&raw[end..body_end]).to_string()
        } else {
            String::from_utf8_lossy(&raw[end..]).to_string()
        };
        (headers, body)
    } else {
        (String::from_utf8_lossy(&raw).to_string(), String::new())
    }
}

fn run_http_server(
    port: u16,
    vram_gb: f32,
    ram_gb: f32,
    backend: smart_llm::engine::model_runner::ComputeBackend,
    model_name: String,
    models_dir: PathBuf,
    default_model_dir: Option<PathBuf>,
) {
    let addr = format!("127.0.0.1:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("Failed to bind server on {addr}: {err}");
            process::exit(1);
        }
    };
    let cuda_gpus = smart_llm::engine::ffi::GpuBackend::cuda_device_count();
    println!(
        "smartLLM {} API server listening on http://{addr} (backend={}, models_dir={}, CUDA_GPUs={cuda_gpus}, VRAM={vram_gb:.1}GB, RAM={ram_gb:.1}GB)",
        smart_llm::version::FULL_VERSION,
        backend.label(),
        models_dir.display()
    );

    for stream in listener.incoming().flatten() {
        let model_name = model_name.clone();
        let models_dir = models_dir.clone();
        let default_model_dir = default_model_dir.clone();
        std::thread::spawn(move || {
            handle_http_client(
                stream,
                vram_gb,
                ram_gb,
                backend,
                cuda_gpus,
                &model_name,
                &models_dir,
                default_model_dir.as_ref(),
            );
        });
    }
}

static INFER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn preview_snippet(s: &str, max_chars: usize) -> String {
    let clean: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let trimmed = clean.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let head: String = trimmed.chars().take(max_chars).collect();
        format!("{head}...")
    }
}

fn extract_message_text(msg: &serde_json::Value) -> Option<String> {
    match msg.get("content") {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Array(parts)) => {
            let joined: Vec<&str> = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect();
            if joined.is_empty() {
                None
            } else {
                Some(joined.join("\n"))
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_http_client(
    mut s: std::net::TcpStream,
    vram_gb: f32,
    ram_gb: f32,
    backend: smart_llm::engine::model_runner::ComputeBackend,
    cuda_gpus: usize,
    model_name: &str,
    models_dir: &std::path::Path,
    default_model_dir: Option<&PathBuf>,
) {
    let (headers, req_body) = read_http_request(&mut s);
    let first_line = headers.lines().next().unwrap_or("");
    if first_line.is_empty() {
        return;
    }
    println!("[API] -> {first_line} (body={}B)", req_body.len());
    let _ = std::io::stdout().flush();

    if first_line.starts_with("OPTIONS ") {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = s.write_all(resp.as_bytes());
        let _ = s.flush();
        return;
    }

    let ready = discover_ready_models(models_dir);

        let (status, body) = if first_line.starts_with("GET /health") {
            let payload = serde_json::json!({
                "status": "ok",
                "version": smart_llm::version::FULL_VERSION,
                "active_model": model_name,
                "models_dir": models_dir.display().to_string(),
                "ready_models": ready.len(),
                "cuda_gpus": cuda_gpus,
                "vram_budget_gb": vram_gb,
                "ram_budget_gb": ram_gb,
            });
            ("200 OK", payload.to_string())
        } else if first_line.starts_with("GET /v1/models") {
            let data: Vec<serde_json::Value> = if ready.is_empty() {
                vec![serde_json::json!({
                    "id": model_name,
                    "object": "model",
                    "owned_by": "smartLLM",
                })]
            } else {
                ready
                    .iter()
                    .map(|(id, _)| {
                        serde_json::json!({
                            "id": id,
                            "object": "model",
                            "owned_by": "smartLLM",
                        })
                    })
                    .collect()
            };
            let payload = serde_json::json!({
                "object": "list",
                "data": data,
            });
            ("200 OK", payload.to_string())
        } else if first_line.starts_with("POST /v1/chat/completions") {
            let parsed: Result<serde_json::Value, _> = serde_json::from_str(&req_body);
            match parsed {
                Ok(v) => {
                    let req_model = v.get("model").and_then(|m| m.as_str()).unwrap_or("");
                    let stream_sse = v.get("stream").and_then(|b| b.as_bool()).unwrap_or(false);
                    let temperature = v
                        .get("temperature")
                        .and_then(|t| t.as_f64())
                        .unwrap_or(0.0) as f32;
                    let max_tokens = v
                        .get("max_tokens")
                        .or_else(|| v.get("max_completion_tokens"))
                        .and_then(|m| m.as_u64())
                        .unwrap_or(512)
                        .clamp(1, 4096) as usize;
                    let mut turns: Vec<smart_llm::tokenizer::ChatTurn> = v
                        .get("messages")
                        .and_then(|m| m.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|msg| {
                                    let role = msg.get("role")?.as_str()?.to_string();
                                    let content = extract_message_text(msg).unwrap_or_default();
                                    Some(smart_llm::tokenizer::ChatTurn { role, content })
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    if turns.is_empty() {
                        turns.push(smart_llm::tokenizer::ChatTurn {
                            role: "user".to_string(),
                            content: "Hello".to_string(),
                        });
                    }
                    let tools_json = v
                        .get("tools")
                        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
                        .map(|t| t.to_string());

                    let target_dir = ready
                        .iter()
                        .find(|(id, _)| id.eq_ignore_ascii_case(req_model))
                        .map(|(_, p)| p.clone())
                        .or_else(|| default_model_dir.cloned())
                        .or_else(|| ready.first().map(|(_, p)| p.clone()));

                    if let Some(dir) = target_dir {
                        let used_id = if req_model.is_empty() {
                            dir.file_name()
                                .map(|n| n.to_string_lossy().replace("__", "/"))
                                .unwrap_or_else(|| model_name.to_string())
                        } else {
                            req_model.to_string()
                        };

                        let _infer_guard = INFER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        let last_user_preview = turns
                            .iter()
                            .rev()
                            .find(|t| t.role == "user")
                            .map(|t| preview_snippet(&t.content, 90))
                            .unwrap_or_default();
                        println!(
                            "[API] REQ model='{used_id}' stream={stream_sse} max_tok={max_tokens} turns={} tools={} | user=\"{last_user_preview}\"",
                            turns.len(),
                            tools_json.is_some()
                        );
                        let _ = std::io::stdout().flush();
                        if stream_sse {
                            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                            let _ = s.write_all(header.as_bytes());
                            let _ = s.flush();
                            let has_tools = tools_json.is_some();
                            let gen_res = smart_llm::engine::model_runner::generate_messages_streaming(
                                &dir,
                                &turns,
                                tools_json.as_deref(),
                                max_tokens,
                                temperature,
                                backend,
                                vram_gb,
                                |chunk| {
                                    if has_tools {
                                        // Buffer while tools are enabled so `<tool_call>` blocks can be emitted cleanly.
                                        return true;
                                    }
                                    let ev = serde_json::json!({
                                        "id": "chatcmpl-smartllm",
                                        "object": "chat.completion.chunk",
                                        "model": used_id,
                                        "choices": [{
                                            "index": 0,
                                            "delta": { "content": chunk },
                                            "finish_reason": serde_json::Value::Null,
                                        }]
                                    });
                                    let line = format!("data: {ev}\n\n");
                                    if s.write_all(line.as_bytes()).is_err() || s.flush().is_err() {
                                        println!("[API] !! Client disconnect/interrupt — menghentikan inferensi ({used_id})");
                                        let _ = std::io::stdout().flush();
                                        return false;
                                    }
                                    true
                                },
                            );

                            let mut finish_reason = "stop";
                            let mut res_summary = String::new();
                            if let Ok(gen) = gen_res {
                                res_summary = format!(
                                    "{} tok, {:.2} tok/s | \"{}\"",
                                    gen.tokens_generated,
                                    gen.tok_per_sec,
                                    preview_snippet(&gen.text, 90)
                                );
                                if has_tools {
                                    let (clean_text, tool_calls) =
                                        smart_llm::tokenizer::parse_tool_calls(&gen.text);
                                    if !clean_text.is_empty() {
                                        let ev = serde_json::json!({
                                            "id": "chatcmpl-smartllm",
                                            "object": "chat.completion.chunk",
                                            "model": used_id,
                                            "choices": [{
                                                "index": 0,
                                                "delta": { "content": clean_text },
                                                "finish_reason": serde_json::Value::Null,
                                            }]
                                        });
                                        let _ = s.write_all(format!("data: {ev}\n\n").as_bytes());
                                    }
                                    if !tool_calls.is_empty() {
                                        finish_reason = "tool_calls";
                                        let tc_json: Vec<serde_json::Value> = tool_calls
                                            .iter()
                                            .enumerate()
                                            .map(|(i, tc)| {
                                                serde_json::json!({
                                                    "index": i,
                                                    "id": tc.id,
                                                    "type": "function",
                                                    "function": {
                                                        "name": tc.name,
                                                        "arguments": tc.arguments,
                                                    }
                                                })
                                            })
                                            .collect();
                                        let ev = serde_json::json!({
                                            "id": "chatcmpl-smartllm",
                                            "object": "chat.completion.chunk",
                                            "model": used_id,
                                            "choices": [{
                                                "index": 0,
                                                "delta": { "tool_calls": tc_json },
                                                "finish_reason": serde_json::Value::Null,
                                            }]
                                        });
                                        let _ = s.write_all(format!("data: {ev}\n\n").as_bytes());
                                    }
                                }
                            }
                            let finish_ev = serde_json::json!({
                                "id": "chatcmpl-smartllm",
                                "object": "chat.completion.chunk",
                                "model": used_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason,
                                }]
                            });
                            let _ = s.write_all(format!("data: {finish_ev}\n\n").as_bytes());
                            let _ = s.write_all(b"data: [DONE]\n\n");
                            let _ = s.flush();
                            println!(
                                "[API] RES SSE ({used_id}, finish={finish_reason}): {res_summary}"
                            );
                            let _ = std::io::stdout().flush();
                            return;
                        }

                        match smart_llm::engine::model_runner::generate_messages_streaming(
                            &dir,
                            &turns,
                            tools_json.as_deref(),
                            max_tokens,
                            temperature,
                            backend,
                            vram_gb,
                            |_| true,
                        ) {
                            Ok(gen) => {
                                let (clean_text, tool_calls) =
                                    smart_llm::tokenizer::parse_tool_calls(&gen.text);
                                let finish_reason = if tool_calls.is_empty() {
                                    "stop"
                                } else {
                                    "tool_calls"
                                };
                                let mut msg_obj = serde_json::json!({
                                    "role": "assistant",
                                    "content": if clean_text.is_empty() && !tool_calls.is_empty() {
                                        serde_json::Value::Null
                                    } else {
                                        serde_json::Value::String(clean_text)
                                    },
                                });
                                if !tool_calls.is_empty() {
                                    let tc_json: Vec<serde_json::Value> = tool_calls
                                        .iter()
                                        .map(|tc| {
                                            serde_json::json!({
                                                "id": tc.id,
                                                "type": "function",
                                                "function": {
                                                    "name": tc.name,
                                                    "arguments": tc.arguments,
                                                }
                                            })
                                        })
                                        .collect();
                                    msg_obj["tool_calls"] = serde_json::Value::Array(tc_json);
                                }
                                let payload = serde_json::json!({
                                    "id": "chatcmpl-smartllm",
                                    "object": "chat.completion",
                                    "model": used_id,
                                    "choices": [{
                                        "index": 0,
                                        "message": msg_obj,
                                        "finish_reason": finish_reason,
                                    }],
                                    "usage": {
                                        "completion_tokens": gen.tokens_generated,
                                        "tok_per_sec": gen.tok_per_sec,
                                    }
                                });
                                ("200 OK", payload.to_string())
                            }
                            Err(err) => (
                                "500 Internal Server Error",
                                serde_json::json!({"error": {"message": err}}).to_string(),
                            ),
                        }
                    } else {
                        (
                            "404 Not Found",
                            serde_json::json!({"error": {"message": "Tidak ada model siap pakai di folder Library."}}).to_string(),
                        )
                    }
                }
                Err(err) => (
                    "400 Bad Request",
                    serde_json::json!({"error": {"message": format!("JSON tidak valid: {err}")}})
                        .to_string(),
                ),
            }
        } else {
            (
                "404 Not Found",
                "{\"error\":{\"message\":\"Endpoint not found. Try GET /health, GET /v1/models, or POST /v1/chat/completions.\"}}".to_string(),
            )
        };

        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = s.write_all(resp.as_bytes());
        let _ = s.flush();
        println!("[API] <- {status} ({}B)", body.len());
        let _ = std::io::stdout().flush();
}

fn round_up_alignment(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value.max(align)
    } else {
        value + (align - rem)
    }
}

fn main() {
    tracing_subscriber::fmt::init();

    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return;
    }

    let mut manifest_path: Option<PathBuf> = None;
    let mut num_slots: usize = 4;
    let mut slot_bytes_override: Option<usize> = None;
    let mut serve_mode = false;
    let mut port: u16 = 8080;
    let mut vram_gb: f32 = 7.5;
    let mut ram_gb: f32 = 12.0;
    let mut backend = smart_llm::engine::model_runner::ComputeBackend::Auto;
    let mut models_dir: PathBuf = PathBuf::from(r"C:\models");

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--serve" => {
                serve_mode = true;
            }
            "--port" => {
                idx += 1;
                if idx < args.len() {
                    port = args[idx].parse().unwrap_or(8080);
                }
            }
            "--vram-gb" => {
                idx += 1;
                if idx < args.len() {
                    vram_gb = args[idx].parse().unwrap_or(7.5);
                }
            }
            "--ram-gb" => {
                idx += 1;
                if idx < args.len() {
                    ram_gb = args[idx].parse().unwrap_or(12.0);
                }
            }
            "--backend" => {
                idx += 1;
                if idx < args.len() {
                    backend = match args[idx].to_ascii_lowercase().as_str() {
                        "cuda" => smart_llm::engine::model_runner::ComputeBackend::Cuda,
                        "hybrid" => smart_llm::engine::model_runner::ComputeBackend::Hybrid,
                        "cpu" | "cpu-only" => {
                            smart_llm::engine::model_runner::ComputeBackend::CpuOnly
                        }
                        _ => smart_llm::engine::model_runner::ComputeBackend::Auto,
                    };
                }
            }
            "--models-dir" => {
                idx += 1;
                if idx < args.len() {
                    models_dir = PathBuf::from(&args[idx]);
                }
            }
            "--manifest" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Error: --manifest requires a file path");
                    process::exit(2);
                }
                manifest_path = Some(PathBuf::from(&args[idx]));
            }
            "--slots" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Error: --slots requires an integer");
                    process::exit(2);
                }
                num_slots = args[idx].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --slots value '{}'", args[idx]);
                    process::exit(2);
                });
            }
            "--slot-bytes" => {
                idx += 1;
                if idx >= args.len() {
                    eprintln!("Error: --slot-bytes requires an integer");
                    process::exit(2);
                }
                slot_bytes_override = Some(args[idx].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --slot-bytes value '{}'", args[idx]);
                    process::exit(2);
                }));
            }
            "--version" | "-V" => {
                println!("smartLLM {}", smart_llm::version::FULL_VERSION);
                return;
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                process::exit(2);
            }
        }
        idx += 1;
    }

    if serve_mode {
        let model_name = manifest_path
            .as_ref()
            .and_then(|p| smart_llm::memory::manifest::ShardManifest::load_and_validate(p).ok())
            .map(|m| m.model_name)
            .unwrap_or_else(|| "none".to_string());
        let default_model_dir = manifest_path
            .as_ref()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .filter(|d| smart_llm::engine::model_runner::is_runnable_hf_dir(d));
        run_http_server(
            port,
            vram_gb,
            ram_gb,
            backend,
            model_name,
            models_dir,
            default_model_dir,
        );
        return;
    }

    let Some(manifest_path) = manifest_path else {
        print_usage();
        process::exit(2);
    };

    let metrics = Arc::new(MetricsCollector::new());
    let store = match Tier3ShardStore::open(&manifest_path, Arc::clone(&metrics)) {
        Ok(store) => store,
        Err(err) => {
            eprintln!("Failed to open manifest '{}': {err}", manifest_path.display());
            process::exit(1);
        }
    };

    let manifest = store.manifest();
    println!("=== smartLLM Manifest Summary ===");
    println!("Model            : {}", manifest.model_name);
    println!("Architecture     : {:?}", manifest.arch);
    println!(
        "Layers / Experts : {} layers, {} experts (top-{} active)",
        manifest.num_layers, manifest.num_experts, manifest.num_experts_per_tok
    );
    println!("Alignment        : {} bytes", manifest.alignment_bytes);
    println!(
        "Total Shards     : {} across {} files",
        manifest.shards.len(),
        store.total_referenced_files()
    );
    println!(
        "Lazy mmap count  : {} (before any shard access)",
        store.mapped_file_count()
    );

    let max_shard = usize::try_from(manifest.max_shard_bytes()).unwrap_or(MIN_ALIGNMENT_BYTES);
    let slot_size_bytes =
        round_up_alignment(slot_bytes_override.unwrap_or(max_shard), MIN_ALIGNMENT_BYTES);

    let pool = match PinnedPool::new(
        PinnedPoolConfig {
            num_slots,
            slot_size_bytes,
            decay_gamma: 0.95,
        },
        Arc::clone(&metrics),
    ) {
        Ok(pool) => pool,
        Err(err) => {
            eprintln!("Failed to allocate Tier 2 PinnedPool: {err}");
            process::exit(1);
        }
    };

    println!(
        "Tier 2 Pool      : {} slots x {} bytes = {} bytes total",
        pool.num_slots(),
        pool.slot_size_bytes(),
        pool.capacity_bytes()
    );

    for slot_idx in 0..pool.num_slots() {
        let addr = pool.slot_ptr(slot_idx) as usize;
        assert_eq!(
            addr % MIN_ALIGNMENT_BYTES,
            0,
            "Slot {slot_idx} pointer not {MIN_ALIGNMENT_BYTES}-byte aligned"
        );
    }
    println!(
        "Alignment Check  : PASS (all {} slot pointers aligned to {MIN_ALIGNMENT_BYTES} bytes)",
        pool.num_slots()
    );

    // Probe a few shards (and re-hit the first one) to demonstrate Tier 3 -> Tier 2 caching.
    let probe_count = manifest.shards.len().min(6);
    for entry in manifest.shards.iter().take(probe_count) {
        let guard = pool
            .get_or_load(entry.key(), &store)
            .expect("shard load into Tier 2 pool failed");
        println!(
            "  Loaded {} -> Tier 2 Slot #{} ({} bytes, ptr={:p})",
            entry.id,
            guard.slot_idx(),
            guard.len(),
            guard.as_ptr()
        );
    }
    if let Some(first) = manifest.shards.first() {
        let guard = pool
            .get_or_load(first.key(), &store)
            .expect("re-access failed");
        println!(
            "  Re-hit {} -> Tier 2 Slot #{} ({} bytes)",
            first.id,
            guard.slot_idx(),
            guard.len()
        );
    }

    let snap = metrics.snapshot();
    println!("=== Telemetry Snapshot ===");
    println!(
        "Tier 2 Hits/Misses/Evictions : {} / {} / {} (hit-rate: {:.1}%)",
        snap.tier2_hits,
        snap.tier2_misses,
        snap.tier2_evictions,
        snap.tier2_hit_rate() * 100.0
    );
    println!(
        "Tier 3 Reads / Bytes         : {} / {} bytes (mapped files: {}/{})",
        snap.tier3_reads,
        snap.tier3_bytes_read,
        store.mapped_file_count(),
        store.total_referenced_files()
    );
}
