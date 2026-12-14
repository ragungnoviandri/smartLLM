# PROJECT.md — Dynamic-Shard Hybrid LLM Inference Engine

## 1. Visi & Tujuan Proyek
Membangun **Self-Hosted LLM Inference Server** berlatensi rendah dengan arsitektur **Hybrid (Rust + C++/CUDA)** yang menyediakan **OpenAI-Compatible API** (`/v1/chat/completions`, `/v1/models`).

Berbeda dengan *inference engine* konvensional yang memuat seluruh bobot model ke VRAM saat *startup*, sistem ini dirancang untuk:
1. **Memecah (*Sharding*) Model AI** menjadi unit modular (*layer* atau *MoE experts*) berbasis file `.safetensors` yang diindeks oleh manifes `shard_index.json`.
2. **Hierarki Memori 4-Tier (*Tiered Loading & Pinning*):**
   * **Tier 0 (Permanent VRAM Pinning):** Mengunci permanen komponen yang selalu dipakai 100% di setiap token (*Attention Q/K/V/O, Router Gates, RMSNorm, Shared Experts*, dan *Paged KV-Cache*) agar tidak pernah terkena *eviction*.
   * **Tier 1 (Dynamic VRAM Hot-Cache):** Menahan *shard* yang paling sering dan baru saja diakses (*hot routed experts*) di dalam *Slab Pool* VRAM GPU.
   * **Tier 2 (Pinned Host RAM):** Memarkir *warm shards* di *Pinned Host Memory* (`cudaHostAlloc`) untuk transfer PCIe berkecepatan tinggi sekaligus akses langsung eksekusi CPU pada kasus *cold-miss*.
   * **Tier 3 (NVMe Storage):** Memetakan *cold shards* dari penyimpanan NVMe secara *zero-copy* via `mmap` / *Direct I/O* tanpa membebani RAM dengan seluruh ukuran model.
3. **Prioritas Arsitektur MoE & Dukungan Mode Dense:**
   * **Target Utama (*MoE-First*):** Dioptimalkan untuk model *Mixture-of-Experts* (misalnya **Qwen3-30B-A3B**, **Qwen-MoE**, **Mixtral**, atau **DeepSeek-MoE**) di mana hanya sebagian kecil *expert* aktif per token sehingga *Dynamic VRAM Hot-Cache* (LFU + Decay) menghasilkan *cache hit-rate* tinggi.
   * **Mode Model Dense:** Menyediakan strategi terpisah berupa **Static Layer Pinning + Sequential Pipeline Prefetch** (tanpa *eviction* LFU) untuk mencegah *cyclic thrashing* antar-layer.
4. **Zero-Copy Hybrid Execution:** Menggunakan **Rust** sebagai *Control Plane* (API gateway, tokenizer, *memory-mapped loader*, dan *cache scheduler*) serta **C++/CUDA** sebagai *Data Plane* (eksekusi kernel matriks GPU) melalui FFI berbasis passing pointer memori mentah tanpa penyalinan ulang data.

---

## 2. Referensi Arsitektur & Teknik Optimasi (Open-Source Benchmarks)

Agent pengembang wajib mengadopsi teknik-teknik teruji dari repositori referensi berikut untuk **memperkecil jejak memori (VRAM footprint)** dan **mempercepat respons inferensi (TTFT & TPOT)**:

| Repositori Referensi | Masalah yang Diselesaikan | Teknik yang Diadopsi ke Proyek Ini |
| :--- | :--- | :--- |
| **`kvcache-ai/ktransformers`** | *Bottleneck* saat menjalankan model MoE besar di VRAM terbatas. | **Heterogeneous Offloading & CUDA Graph:** Mengunci lapisan *attention* dan *shared experts* di VRAM, mengeksekusi *cold experts* di CPU (AVX-512/AMX) atau memuatnya selektif ke GPU, serta memakai *CUDA Graph* untuk mengurangi *overhead* peluncuran kernel pada fase *decode*. |
| **`dvmazur/mixtral-offloading`** | *Stalling* akibat transfer bobot dari RAM ke VRAM di tengah inferensi. | **Fixed-Slot VRAM Cache + Speculative Prefetch:** Mengalokasikan *slot pool* berukuran tetap di VRAM dengan algoritma *eviction* berbasis frekuensi/resensi serta tumpang tindih (*overlap*) transfer PCIe selama komputasi *attention* berjalan. |
| **`ggml-org/llama.cpp`** | Waktu *startup* lambat dan konsumsi RAM berlebih saat memuat file model. | **Zero-Copy `mmap` & Mixed Quantization:** Memetakan tensor langsung dari NVMe ke ruang alamat virtual tanpa menyalin penuh ke RAM, serta mendukung bobot terkuantisasi **W4A16 / Q4_K_M / IQ4_XS** untuk memangkas ukuran transfer PCIe hingga ~70–75% dibanding FP16. |
| **`vllm-project/vllm`** | Fragmentasi VRAM akibat alokasi *KV-Cache* dinamis pada konteks panjang. | **PagedAttention:** Memecah *KV-Cache* menjadi blok-blok memori kecil non-kontigu berukuran tetap sehingga sisa VRAM dapat dimaksimalkan untuk *slot* bobot model aktif. |
| **`Dao-AILab/flash-attention`** | Konsumsi memori kuadratik $O(N^2)$ pada perhitungan *self-attention*. | **FlashAttention-2/3 Tiling:** Menghitung matriks *attention* langsung di SRAM on-chip GPU sehingga kebutuhan VRAM tetap linear $O(N)$ dan komputasi berjalan jauh lebih cepat. |
| **`EricLBuehler/mistral.rs`** | *Overhead* serialisasi dan kuantisasi model pada ekosistem Rust. | **Native Rust Safetensors & ISQ (*In-Situ Quantization*):** Membaca struktur metadata `.safetensors` langsung di Rust dan melakukan kuantisasi bobot saat pemuatan ke L2 RAM. |
| **`SafeAILab/EAGLE` (Speculative Decoding)** | *Amortization* biaya transfer PCIe: memindahkan *shard* hanya untuk 1 token terlalu mahal. | **Multi-Token Verification (Speculative Decoding):** Menggunakan *draft head* ringan untuk menebak 3–5 token ke depan, lalu memverifikasinya dalam **satu kali pemuatan *shard* VRAM**, meningkatkan *throughput* token secara signifikan saat terjadi *cache miss*. |

---

## 3. Arsitektur Sistem: Control Plane vs. Data Plane

### A. Rust Control Plane (Orkestrasi & Manajemen Memori)
* **API & Streaming (`axum` + `tokio`):** Menangani HTTP/2, antrean *request* asinkron, dan *Server-Sent Events* (`text/event-stream`) tanpa terkendala GIL.
* **Shard Manifest (`shard_index.json`):** Menyimpan peta lengkap tiap *shard* (`layer_id`, `expert_id`, `file_path`, `byte_offset`, `byte_len`, `quant_format`, `group_size`, dan `alignment` minimal 128 byte) agar Rust melakukan *lookup* O(1) saat *startup* tanpa memindai ulang ratusan header `.safetensors` saat *runtime*.
* **Storage & L2 Tier (`memmap2` + `safetensors`):** Membuka pecahan model dari disk secara *zero-copy* dan menyalin *shard* hangat ke alokasi *Pinned Host Memory* (`cudaHostAlloc`) sebagai L2 Cache berkecepatan tinggi.
* **Pemisahan Tier 0 vs Tier 1 & Hot-Cache Scheduler (`DashMap`):**
  * **Tier 0 Pinned Region:** Dialokasikan sekali saat *startup* untuk *Attention*, *Router Gates*, *Norms*, *Shared Experts*, dan *Paged KV-Cache*; dikecualikan permanen dari kandidat *eviction*.
  * **Tier 1 Dynamic VRAM Slab Pool:** Sejumlah *slot* memori GPU berkapasitas tetap yang dikelola dengan skor prioritas **LFU + Exponential Decay**:
    $$\text{Score}(s) = \text{Freq}(s) \times \gamma^{\Delta t}$$
    *(di mana $\gamma \in (0, 1)$ menurunkan bobot histori lama agar perubahan topik prompt tetap responsif mengganti isi VRAM).*
  * **Cache Admission Policy (*Anti-Cache-Pollution*):** Menerapkan *admission guard* (seperti *hit-threshold* $\ge 2$ atau filter *W-TinyLFU*) sebelum sebuah *shard* baru diizinkan menggusur *slot* VRAM di fase *decode*, sehingga *one-hit cold expert* tidak merusak isi cache yang sudah panas.

### B. C++/CUDA Data Plane (Komputasi Matriks GPU)
* Diekspos sebagai pustaka statis (`libcuda_bridge.a` di Linux / `cuda_bridge.lib` di Windows) dengan antarmuka `extern "C"`.
* **Stateless terhadap Lifecycle Memori:** C++ tidak pernah melakukan `cudaMalloc` atau `cudaFree` untuk bobot model; C++ hanya menerima alamat pointer VRAM (`void* d_weight`) yang sudah disiapkan oleh Rust.
* **Kernel Utama:**
  * `cuBLASLt` / `CUTLASS` untuk perkalian matriks FP16/BF16 dan *dequantized* W4A16/FP8 GEMM.
  * *Fused Kernels* untuk RMSNorm, RoPE (*Rotary Position Embedding*), dan SwiGLU guna meminimalkan pembacaan ulang memori VRAM.

### C. Hybrid CPU Cold-Miss Compute Path (SIMD AVX2 / AVX-512)
* Untuk *cold cache miss* pada fase *decode* dengan *batch* kecil (1 token) yang belum lolos *admission threshold*, memindahkan bobot via PCIe hanya demi satu operasi vektor-matriks (`GEMV`) sering lebih lambat dibanding komputasi langsung di CPU.
* Rust (`cpu_fallback.rs`) mengeksekusi operasi `GEMV` terkuantisasi secara paralel pada *thread pool* CPU (memanfaatkan instruksi SIMD AVX2/AVX-512) langsung dari **Tier 2 Pinned RAM**, sambil tetap mencatat frekuensi akses *expert* untuk promosi jika kembali sering digunakan.

### D. Mode Eksekusi: MoE vs. Dense & Prefill vs. Decode

| Dimensi | Strategi Eksekusi | Alasan Teknis |
| :--- | :--- | :--- |
| **Model MoE** | **Tier 0 Pinning + Tier 1 LFU-Decay + Admission Guard + CPU Cold-Miss** | Tiap token hanya memicu sedikit *expert* dengan distribusi miring (*Zipfian*), sehingga *dynamic hot-cache* memaksimalkan *VRAM hit-rate*. |
| **Model Dense** | **Static Layer Split + Sequential Pipeline Prefetch** | Semua *layer* dipakai 100% berurutan per token; LFU/LRU akan memicu *cyclic thrashing*, sehingga lapisan VRAM harus dikunci statis. |
| **Fase Prefill** *(Compute-Bound)* | **Selalu Promosi / Transfer ke GPU** | Banyak token diproses paralel dalam satu kali pembacaan bobot, sehingga latensi transfer PCIe teramortisasi penuh. |
| **Fase Decode** *(Bandwidth-Bound)* | **Admission Guard + CPU Cold-Miss + Lookahead + Speculative Decoding** | Mencegah *one-hit cold shard* menggusur *hot shard* dan mengamortisasi *miss* via verifikasi 3–5 token sekaligus. |

### E. Estimasi Alokasi Budget VRAM (Acuan Target 8 GB — RTX 4070 Laptop)

| Alokasi Memori VRAM | Estimasi Kuota | Keterangan |
| :--- | :--- | :--- |
| **CUDA Context, Activations & Scratchpad** | `~0.6 GB` | *Runtime* CUDA, buffer aktivasi sementara, dan *workspace* `cuBLASLt`. |
| **Paged KV-Cache** | `~1.5 GB` | Blok-blok terpaginasi untuk riwayat *context* percakapan aktif. |
| **Tier 0 Permanent Pinned Weights** | `~2.0–2.5 GB` | *Attention*, *Router Gates*, *RMSNorm*, *Embeddings/LM Head*, dan *Shared Experts*. |
| **Tier 1 Dynamic VRAM Slab Pool** | `~3.4–3.9 GB` | Kolam *slot* berukuran tetap untuk *hot routed experts*. |
| **Total Batas Aman** | `≤ 8.0 GB` | Dijaga ketat di bawah kapasitas fisik 8188 MiB agar bebas OOM & *OS fallback spill*. |

---

## 4. Pipeline Eksekusi Asinkron (Dual-Stream & Zero-Copy)

Untuk menyembunyikan latensi transfer PCIe (*Host-to-Device*), sistem menjalankan **dua CUDA Stream paralel**:

1. **Pre-Allocation (Startup):** Rust memesan wilayah **Tier 0** (pinned permanen) dan $K$ buah *slot* **Tier 1** VRAM (ukuran kelipatan 256 byte/4 KB, minimal *alignment* **128 byte** untuk menjamin kompatibilitas Tensor Core) lalu memetakan pointer masing-masing ke tabel `VramSlot`.
2. **Router Prefetch, Cache Lookup & Admission:**
   * **Cache Hit (Tier 1 VRAM):** *Shard* sudah berada di salah satu `VramSlot`. Rust langsung melempar `device_ptr` slot tersebut ke `compute_stream`.
   * **Cache Miss — Cold / Belum Lolos Admission (*Decode* batch kecil):** Rust memperbarui statistik frekuensi di `DashMap` dan langsung menjadwalkan `GEMV` pada jalur **CPU Cold-Miss** dari Tier 2 (atau muat L3 → L2) tanpa memicu *eviction* VRAM.
   * **Cache Miss — Lolos Admission / *Prefill* / *Multi-Token Verification*:** Rust memilih *victim slot* dengan skor terendah yang statusnya tidak sedang dipakai kernel GPU (`!in_flight`) dan telah lolos *eviction guard*, lalu memicu `cudaMemcpyAsync` dari *Pinned RAM* ke `device_ptr` pada `transfer_stream`.
3. **Non-Blocking Stream Synchronization:**
   * Rust merekam `cudaEventRecord(transfer_done)` pada `transfer_stream`.
   * `compute_stream` memanggil `cudaStreamWaitEvent(transfer_done)` sehingga eksekusi matriks otomatis menunggu data mendarat tanpa memblokir *thread* CPU Rust.
4. **Safe Eviction Guard:**
   * Setelah kernel C++ selesai diantrekan di `compute_stream`, Rust merekam `cudaEventRecord(compute_done)`.
   * Sebuah *slot* VRAM dilarang keras ditimpa (*evict*) sebelum `cudaEventQuery(compute_done)` mengembalikan status `cudaSuccess`.

---

## 5. Struktur Direktori Proyek

```text
smartLLM/
├── PROJECT.md                  # Dokumen spesifikasi arsitektur & panduan agent
├── Cargo.toml                  # Workspace Rust (axum, tokio, safetensors, memmap2, dashmap)
├── build.rs                    # Kompilasi lintas-platform kernel C++/CUDA via nvcc
├── assets/
│   └── smartllm.ico            # Ikon aplikasi & system tray Windows (64x64 RGBA/BGRA)
├── src/
│   ├── main.rs                 # Entry point server & inisialisasi Tier 0 + VRAM Slab Pool
│   ├── bin/
│   │   └── smartllm-gui.rs     # Entry point desktop GUI & system tray controller
│   ├── gui/
│   │   ├── mod.rs              # Peluncur eframe GUI & inisialisasi tray
│   │   ├── app.rs              # Dashboard visualisasi 4-Tier cache & kontrol interaktif
│   │   └── icon.rs             # Generator ikon programatik RGBA & encoder .ico Windows
│   ├── metrics.rs              # Kolektor telemetri (TTFT, TPOT, hit-rate per tier, PCIe stall)
│   ├── api/
│   │   ├── mod.rs
│   │   ├── openai.rs           # Endpoint /v1/chat/completions (streaming SSE) & /v1/models
│   │   └── scheduler.rs        # Continuous batching & antrean request
│   ├── memory/
│   │   ├── mod.rs
│   │   ├── manifest.rs         # Parser & validator shard_index.json (offset, quant, alignment)
│   │   ├── sharder.rs          # Pemecah model .safetensors & zero-copy mmap reader (Tier 3)
│   │   ├── pinned_pool.rs      # Manajemen Pinned Host RAM (Tier 2 L2 Cache)
│   │   └── vram_cache.rs       # Hot-Cache Scheduler (LFU + Decay + Admission) & slot VRAM (Tier 1)
│   ├── engine/
│   │   ├── mod.rs
│   │   ├── ffi.rs              # Deklarasi unsafe extern "C" ke pustaka CUDA
│   │   ├── cpu_fallback.rs     # Eksekusi CPU SIMD untuk cold-miss & fitur cpu-mock
│   │   ├── model_runner.rs     # Orkestrasi forward pass (MoE/Dense) & speculative decoding
│   │   └── kv_cache.rs         # Manajemen blok PagedAttention KV-Cache
│   └── tokenizer.rs            # Wrapper HuggingFace tokenizers crate
├── cuda/
│   ├── include/
│   │   └── cuda_bridge.h       # Deklarasi header C ABI
│   ├── kernels/
│   │   ├── dma_transfer.cu     # Async memcpy, CUDA stream & event utilities
│   │   ├── gemm_quant.cu       # Wrapper cuBLASLt & W4A16 dequantize-matmul
│   │   ├── attention.cu        # Kernel PagedAttention & FlashAttention
│   │   └── fused_ops.cu        # Fused RMSNorm, RoPE, dan SwiGLU
│   └── CMakeLists.txt          # Opsional untuk pengujian unit kernel C++/CUDA terpisah
└── scripts/
    ├── shard_model.py          # Utilitas CLI memecah checkpoint HuggingFace + menghasilkan shard_index.json
    └── benchmark.py            # Benchmark perbandingan throughput, latensi, dan cache hit-rate
```

---

## 6. Roadmap Implementasi (Urutan Eksekusi Agent)

### Fase 1: Sharder, Manifest & Tiered Memory Loader (Rust)
* Buat modul `manifest.rs` dan `sharder.rs` beserta utilitas `scripts/shard_model.py` untuk menghasilkan `shard_index.json` dan membaca pecahan `.safetensors` menggunakan `memmap2` (prioritas target awal: arsitektur MoE seperti **Qwen3-30B-A3B / Qwen-MoE / Mixtral**, dengan dukungan *fallback* mode *Dense* static split).
* Implementasikan `pinned_pool.rs` menggunakan `cudaHostAlloc` (dan buffer teralign di `cpu-mock`) untuk menyimpan *shard* di Tier 2 L2 RAM.
* **Kriteria Selesai:** Sistem dapat memvalidasi `shard_index.json`, memuat metadata model, dan memetakan *shard* dari NVMe ke *Pinned RAM* tanpa menyalin seluruh file model ke memori secara bersamaan.

### Fase 2: Jembatan FFI C++/CUDA, Tier 0 Pinning & VRAM Slab Pool
* Bangun `cuda/kernels/dma_transfer.cu` dan `gemm_quant.cu` beserta `build.rs` lintas-platform (Windows MSVC + Linux).
* Pisahkan alokasi **Tier 0** (pinned permanen) dengan **Tier 1** `VramSlot` di `vram_cache.rs`, lengkapi dengan *event guard* (`cudaEventQuery`), kebijakan *eviction* **LFU + Decay**, serta **Admission Policy**.
* **Kriteria Selesai:** Unit test Rust berhasil mengalokasikan Tier 0 + 4 slot Tier 1 VRAM, menukar 10 *shard* secara bergantian tanpa kebocoran memori atau *race condition*, membuktikan *cold shard* 1× akses tidak menggusur *hot shard*, serta menghasilkan output perkalian matriks yang akurat.

### Fase 3: Forward Pass, Paged KV-Cache, CPU Cold-Miss & Quantization W4A16
* Integrasikan blok *KV-Cache* terpaginasi (`kv_cache.rs`), *fused ops* (`RMSNorm`, `RoPE`, `SwiGLU`), dan jalur eksekusi *Hybrid CPU Cold-Miss* (`cpu_fallback.rs`).
* Tambahkan dukungan bobot INT4 (W4A16) untuk memperkecil ukuran *shard* saat melewati bus PCIe serta penegakan batas budget VRAM 8 GB.
* **Kriteria Selesai:** Mesin mampu melakukan generasi token autoregresif penuh pada model nyata dengan batas VRAM ketat (misalnya model MoE 30B berjalan lancar di VRAM 8 GB).

### Fase 4: Prefetching, Speculative Decoding, Telemetry & OpenAI API
* Tambahkan *router lookahead* untuk memicu transfer *shard* pada `transfer_stream` sebelum komputasi *layer* selesai.
* Implementasikan verifikasi multi-token (*Speculative Decoding*) untuk mengamortisasi latensi *cache miss*.
* Bungkus dalam server `axum` dengan endpoint `/v1/chat/completions` (mendukung `stream: true`), hubungkan kolektor telemetri `metrics.rs`, dan jalankan evaluasi via `scripts/benchmark.py`.
* **Kriteria Selesai:** API lolos uji kompatibilitas klien OpenAI SDK, mencatat *VRAM cache hit-rate* tinggi pada beban kerja percakapan berulang, dan memenuhi target metrik observabilitas.

---

## 7. Aturan Ketat Pengembangan (Engineering Guardrails)

1. **Dilarang Alokasi Dinamis di Hot Path:** Tidak boleh ada pemanggilan `cudaMalloc`, `cudaFree`, atau alokasi heap besar di dalam *loop* generasi token. Seluruh memori VRAM harus berasal dari *Slab Pool* & wilayah Tier 0 yang diinisialisasi saat *startup*.
2. **Wajib Sinkronisasi Event Sebelum Eviction:** Slot VRAM tidak boleh ditimpa hanya karena fungsi FFI C++ sudah kembali ke Rust; wajib pastikan `cudaEventQuery` untuk kernel pengguna slot tersebut sudah selesai.
3. **Memory Alignment:** Setiap alamat awal *slot* VRAM dan *offset* tensor harus rata pada kelipatan minimal **128 byte** agar kompatibel dengan instruksi *Tensor Core* CUDA.
4. **CPU Fallback Mode:** Sediakan fitur kompilasi kondisional (`#[cfg(feature = "cpu-mock")]`) pada lapisan FFI agar logika *Hot-Cache Scheduler* dan API HTTP tetap bisa diuji di lingkungan tanpa GPU NVIDIA.
5. **Anti-Cache-Pollution (Wajib Admission Guard):** Slot VRAM tidak boleh di-*evict* oleh *cold miss* tunggal di fase *decode* sebelum lolos *admission filter* atau teramortisasi oleh *batch* / *speculative decoding*.
6. **Kontrol OS Page Cache (`mmap` Tier 3):** Saat membaca Tier 3 NVMe, batasi pertumbuhan *OS standby page cache* (misalnya melalui `MADV_DONTNEED` di Linux atau strategi *unbuffered / Direct I/O* serta pembatasan *working-set* di Windows) agar RAM sistem tidak penuh diam-diam.
7. **Cross-Platform Build (`build.rs`):** Kompilasi pustaka bridge C++/CUDA wajib mendukung toolchain Windows (MSVC `cl.exe` + `nvcc`) dan Linux (`gcc`/`clang` + `nvcc`) secara konsisten berdampingan dengan mode `cpu-mock`.

---

## 8. Metrik Observabilitas & Target Benchmark

Setiap uji performa sejak Fase 2 hingga Fase 4 wajib merekam dan melaporkan metrik berikut melalui `metrics.rs` dan `scripts/benchmark.py`:

| Metrik | Definisi | Tujuan Pengukuran |
| :--- | :--- | :--- |
| **TTFT (*Time To First Token*)** | Waktu dari *request* masuk hingga token pertama keluar (ms). | Mengukur efisiensi *prefill*, *mmap lookup*, dan transfer PCIe awal. |
| **TPOT (*Time Per Output Token*)** | Latensi rata-rata per token fase *decode* (ms/token & tok/s). | Indikator utama kelancaran streaming percakapan. |
| **Tier 1 VRAM Hit-Rate (%)** | Persentase akses *expert/shard* yang langsung tersedia di VRAM. | Memvalidasi efektivitas algoritma **LFU + Decay + Admission**. |
| **Tier 2 Pinned RAM Hit-Rate (%)** | Persentase *VRAM miss* yang sudah hangat di L2 *Pinned RAM*. | Menghindari pembacaan lambat dari NVMe ke CPU/GPU. |
| **Tier 3 NVMe Fault Rate (%)** | Persentase akses yang harus membaca ulang dari penyimpanan disk. | Mendeteksi kurangnya kapasitas RAM atau *thrashing* pada Tier 2. |
| **PCIe Stall Time (ms/token)** | Waktu tunggu *compute stream* akibat transfer *Host-to-Device* belum selesai. | Memverifikasi efektivitas *dual-stream overlap* & *router lookahead*. |
| **Peak VRAM Usage (MiB)** | Puncak pemakaian memori GPU aktual selama inferensi. | Memastikan kepatuhan batas budget **≤ 8.0 GB** tanpa *OS spill*. |
