# smartLLM — Dynamic-Shard Hybrid LLM Inference Engine

Self-hosted, low-latency LLM inference engine built with **Rust (Control Plane)** + **C++/CUDA (Data Plane)**, designed to run large Mixture-of-Experts (MoE) and Dense models under tight VRAM budgets (e.g., 8 GB RTX 4070 Laptop) using a **4-Tier Memory Hierarchy**:

* **Tier 0 (Permanent VRAM Pinning):** Attention, Router Gates, Norms, Shared Experts, and Paged KV-Cache.
* **Tier 1 (Dynamic VRAM Hot-Cache):** Pre-allocated 128-byte aligned VRAM Slab Pool with **LFU + Exponential Decay**, **Admission Guard** (anti-cache-pollution), and **Safe Eviction Guard** (`cudaEventQuery`).
* **Tier 2 (Pinned Host RAM):** Pre-allocated 128-byte aligned slab pool with RAII `PinnedGuard`.
* **Tier 3 (NVMe Cold Store):** Lazy zero-copy `memmap2` `.safetensors` reader indexed by `shard_index.json`.

See [PROJECT.md](PROJECT.md) for the full architecture specification and 4-phase roadmap.

---

## Current Status
* **Fase 1 (Done):** `shard_index.json` manifest & validator, Tier 3 lazy `mmap`, Tier 2 aligned `PinnedPool`, Python 3 sharder (`scripts/shard_model.py`), and unit/integration tests.
* **Fase 2 (Done):** C++/CUDA bridge (`cuda/include/cuda_bridge.h`, `dma_transfer.cu`, `gemm_quant.cu`), `build.rs` cross-platform CUDA/mock hook, Rust FFI `GpuBackend`, `VramCache` (Tier 0 + Tier 1 + Admission Guard + Safe Eviction Guard), and `smart_llm --serve` HTTP server.
* **Desktop Control Center (`smartllm-gui`):** Native Rust `eframe`/`egui` desktop app + Windows System Tray icon, live CPU/RAM/VRAM/Network monitor, Server Start/Restart/Stop panel, Local Model Library, Hugging Face Hub live search + multi-download manager (2 concurrent + 5 queue with `.part` auto-resume), and Chat / Playground preview.
* **Fase 3 (Next):** Tokenizer, MoE/Dense Forward Pass, PagedAttention KV-Cache, CPU Cold-Miss, and W4A16 quantization.

---

## Quick Start (Windows x64)

### Build (with auto-increment build number)
```powershell
.\scripts\build.ps1
```

### Run Desktop GUI & System Tray
```powershell
.\target\debug\smartllm-gui.exe
```

### Run Headless API Server (CLI)
```powershell
.\target\debug\smart_llm.exe --serve --port 8080 --vram-gb 7.5 --ram-gb 12.0
```

### Run Automated Tests (Fase 1 & Fase 2)
```powershell
cargo test --offline --no-default-features --features cpu-mock --lib --tests
```
