<div align="center">

# ⚡ smartLLM

### Dynamic-Shard Hybrid LLM Inference Engine & Native Desktop Control Center

**Run 0.5B to 30B+ MoE & DeepSeek-V2 MLA Models on an 8 GB Laptop GPU — Built in Pure Rust + CUDA.**

[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange?logo=rust)](https://www.rust-lang.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12%2F13-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows)](https://github.com/)
[![OpenAI API](https://img.shields.io/badge/API-OpenAI%20Compatible-412991)](https://platform.openai.com/docs/api-reference)
[![Sponsor](https://img.shields.io/badge/Sponsor-Support%20This%20Project-ea4aaa?logo=githubsponsors)](#-support--donations)

</div>

---

## 🚀 Why smartLLM?

Most local LLM runners crash with **Out-Of-Memory (OOM)** when a model exceeds your GPU's VRAM. **smartLLM** solves this with a **4-Tier Hybrid Memory Engine** (**Rust Control Plane + C++/CUDA Data Plane**) paired with a lightweight, native **Windows Desktop GUI + System Tray Control Center** (zero Electron bloat!).

- **🔥 Verified on RTX 4070 Laptop (8 GB VRAM + 32 GB RAM):**
  - `Qwen/Qwen2.5-Coder-0.5B-Instruct` → **`38.26 tok/s`** via OpenAI API (CUDA BF16 warp-parallel kernel)
  - `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` (16B MoE, 31 GB, MLA) → **Runs end-to-end on 8 GB VRAM**
  - `Qwen/Qwen3-Coder-30B-A3B-Instruct` (30B MoE, 58 GB, 16 shards) → **Runs end-to-end with OpenAI Tool Calling**
- **🔌 Drop-in OpenAI-Compatible API (`http://127.0.0.1:8080/v1`):**
  - Works with **OpenCode**, **Hermes**, **Open WebUI**, **Cursor**, **Continue.dev**, and Python `openai` SDK.
  - Supports **SSE Real-Time Streaming (`stream: true`)**, **Multi-Turn Chat**, **OpenAI Tool Calling (`tools` / `tool_calls`)**, **Hot VRAM Model Cache**, and **KV-Cache Prefix Caching**.
- **🖥️ Native Rust GUI + System Tray (`smartllm-gui.exe`):**
  - Live **CPU / RAM / NVIDIA VRAM / Temp / Network** telemetry (in Dashboard & Tray hover/right-click).
  - **One-click API Server** (`Start / Restart / Stop` + `Autorun on Launch` + `Open to Tray`).
  - **Live API Server Log** (see every `REQ`, `[PREFILL]`, `prefix_cache_hit`, and `RES` in real time).
  - **Built-in Hugging Face Hub Search & Resumable Downloader** (2 concurrent + 5 queue, `.part` auto-resume, speed + elapsed + ETA, file-size filter & Top 10 popular).

---

## 📸 Screenshots

> 💡 *Add your screenshots to `docs/screenshots/` with the filenames below to showcase the live UI on GitHub:*

| Control Center & Live Telemetry | Real-Time Streaming Chat Playground |
| :---: | :---: |
| ![Dashboard](docs/screenshots/dashboard.png) | ![Chat Playground](docs/screenshots/chat.png) |

| Local Model Library & Resumable Downloader | Hugging Face Hub Live Catalog & Filters |
| :---: | :---: |
| ![Local Library](docs/screenshots/library.png) | ![Catalog Search](docs/screenshots/catalog.png) |

---

## 🧠 Supported Model Architectures

| Architecture Family | Attention / MLP | Example Models | Status |
| :--- | :--- | :--- | :---: |
| **Llama / SmolLM2 / Mistral / Granite** | Dense GQA + NeoX RoPE | `SmolLM2-135M`, `Granite-8B-Code`, `Llama-3.2` | ✅ Ready |
| **Qwen2 / Qwen2.5** | Dense GQA + Q/K/V Bias | `Qwen2.5-Coder-0.5B / 3B / 7B` | ✅ Ready |
| **Qwen3 & Standard MoE** | GQA + **QK-Norm** + **Top-K MoE Router** | `Qwen3-Coder-30B-A3B`, `OLMoE-1B-7B` | ✅ Ready |
| **DeepSeek-V2 / V2-Lite** | **MLA (Multi-Head Latent Attention)** + Interleaved RoPE + Shared Experts | `DeepSeek-Coder-V2-Lite-Instruct` | ✅ Ready |

---

## 🏗️ 4-Tier Memory Architecture

```text
[ Tier 0: Permanent VRAM Pinning ]  ──► Attention, Router Gates, Norms, Shared Experts, Paged KV-Cache
[ Tier 1: Dynamic VRAM Hot-Cache ]  ──► 128B-Aligned Slab Pool (LFU + Decay, Admission Guard, cudaEventQuery)
[ Tier 2: Pinned Host RAM Pool   ]  ──► 24-Core Persistent AVX2+FMA Thread Pool (Zero-Overhead Dispatch)
[ Tier 3: NVMe Cold Store        ]  ──► Lazy Zero-Copy memmap2 Multi-Shard .safetensors Reader
```

See [PROJECT.md](PROJECT.md) for the full technical specification and engineering guardrails.

---

## ⚡ Quick Start (Windows x64)

### 1. Build with NVIDIA CUDA (Recommended)
Requires **Rust**, **MSVC Build Tools**, and **NVIDIA CUDA Toolkit**:
```powershell
.\scripts\build.ps1 -Release -Cuda
```

*(CPU-only build without CUDA Toolkit: `.\scripts\build.ps1 -Release`)*

### 2. Launch Desktop Control Center & System Tray
```powershell
.\target\release\smartllm-gui.exe
```

### 3. Connect Your AI Agent (OpenCode / Hermes / Cursor / Open WebUI)
- **Base URL:** `http://127.0.0.1:8080/v1`
- **API Key:** `smartllm` *(any non-empty string)*
- **Models Endpoint:** `GET http://127.0.0.1:8080/v1/models`

### 4. Run Automated Tests
```powershell
cargo test --offline --no-default-features --features cpu-mock --lib --tests
```

---

## 💎 Community Edition vs. Pro Edition

**smartLLM Community** is open-source and free to build from source. A **Pro Edition** is planned to fund ongoing development (and a dedicated RTX 5090 test rig! 😄):

| Feature | Community (Free / Open-Source) | Pro Edition (Paid / Sponsor) |
| :--- | :---: | :---: |
| Native Rust GUI + Windows System Tray | ✅ | ✅ |
| CUDA BF16/FP16 + 24-Core AVX2 Hybrid Engine | ✅ | ✅ |
| OpenAI API (`/v1/models`, `/v1/chat/completions`, SSE, Tool Calling) | ✅ | ✅ |
| Hugging Face Search & Resumable Downloader | ✅ | ✅ |
| **1-Click Signed Windows Installer (`.msi` / `.exe`, zero build tools)** | — | 🔒 Pro |
| **W4A16 / Q4_K 4-Bit CUDA Quantization Engine** (7B in 4.5 GB VRAM) | — | 🔒 Pro |
| **Batched Prefill (CUDA GEMM)** (50× faster 10k+ token Agent prefill) | — | 🔒 Pro |
| **Multi-GPU Tensor / Pipeline Split & LAN Team Auth (API Keys)** | — | 🔒 Pro |
| **Priority Support & Commercial Deployment License** | — | 🔒 Pro |

---

## ❤️ Support & Donations

If **smartLLM** helps you learn Rust/CUDA or run local LLMs on modest hardware, consider supporting the project! Every donation goes directly toward hardware upgrades (RTX 5090 test rig) and faster development of **W4A16 4-Bit CUDA** & **Batched Prefill**.

- 🌟 **Star this repository** on GitHub!
- 💖 **GitHub Sponsors:** `[Add your GitHub Sponsors link here]`
- ☕ **Buy Me a Coffee / Ko-fi:** `[Add your Ko-fi / BuyMeACoffee link here]`
- 🇮🇩 **Saweria / Trakteer (Indonesia):** `[Add your Saweria / Trakteer link here]`

---

<div align="center">
Built with ❤️ in Rust & CUDA • <i>Run big models on real-world hardware.</i>
</div>
