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

fn run_http_server(port: u16, vram_gb: f32, ram_gb: f32, model_name: String) {
    let addr = format!("127.0.0.1:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("Failed to bind server on {addr}: {err}");
            process::exit(1);
        }
    };
    println!(
        "smartLLM {} API server listening on http://{addr} (model={model_name}, VRAM={vram_gb:.1}GB, RAM={ram_gb:.1}GB)",
        smart_llm::version::FULL_VERSION
    );

    for stream in listener.incoming().flatten() {
        let mut s = stream;
        let mut buf = [0u8; 4096];
        let n = s.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        let first_line = req.lines().next().unwrap_or("");

        let (status, body) = if first_line.starts_with("GET /health") {
            (
                "200 OK",
                format!(
                    "{{\"status\":\"ok\",\"version\":\"{}\",\"model\":\"{}\",\"vram_budget_gb\":{:.1},\"ram_budget_gb\":{:.1}}}",
                    smart_llm::version::FULL_VERSION,
                    model_name,
                    vram_gb,
                    ram_gb
                ),
            )
        } else if first_line.starts_with("GET /v1/models") {
            (
                "200 OK",
                format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"smartLLM\"}}]}}",
                    model_name
                ),
            )
        } else if first_line.starts_with("POST /v1/chat/completions") {
            (
                "501 Not Implemented",
                "{\"error\":{\"message\":\"Forward pass & token generation will be enabled in Fase 3.\"}}".to_string(),
            )
        } else {
            (
                "404 Not Found",
                "{\"error\":{\"message\":\"Endpoint not found. Try GET /health or GET /v1/models.\"}}".to_string(),
            )
        };

        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = s.write_all(resp.as_bytes());
        let _ = s.flush();
    }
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
        run_http_server(port, vram_gb, ram_gb, model_name);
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
