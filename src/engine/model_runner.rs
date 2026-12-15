use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::engine::cpu_fallback::{
    axpy_f32, bf16_to_f32, dot_f32, f16_to_f32, matvec_bf16, matvec_f16, matvec_f32, rmsnorm,
    rope_inplace, rope_interleaved_inplace, softmax_inplace, swiglu,
};
use crate::engine::ffi::{GpuBackend, StreamHandle, VramBuffer};
use crate::engine::kv_cache::PagedKvCache;
use crate::memory::MIN_ALIGNMENT_BYTES;
use crate::tokenizer::{BpeTokenizer, ChatTurn};

/// User-selectable compute backend for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ComputeBackend {
    /// Automatically uses NVIDIA CUDA GPU if compiled & available, otherwise CPU 24-Core AVX2.
    #[default]
    Auto,
    /// Forces NVIDIA CUDA GPU (RTX 4070) for weight matvec; falls back to CPU only if VRAM is full.
    Cuda,
    /// Hybrid CUDA + CPU 24-Core (pins hot layers in VRAM up to budget, overflows rest to CPU AVX2).
    Hybrid,
    /// Forces CPU-only 24-Core AVX2 execution.
    CpuOnly,
}

impl ComputeBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (CUDA GPU → CPU 24-Core)",
            Self::Cuda => "CUDA GPU (NVIDIA RTX)",
            Self::Hybrid => "Hybrid (CUDA VRAM + CPU 24-Core)",
            Self::CpuOnly => "CPU Only (24-Core AVX2)",
        }
    }
}

/// Subset of HuggingFace `config.json` fields required for Llama/SmolLM2/Qwen2.5 forward pass.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default, alias = "num_local_experts", alias = "n_routed_experts")]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    #[serde(default)]
    pub qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    pub v_head_dim: Option<usize>,
}

fn default_rms_eps() -> f32 {
    1e-5
}

fn default_rope_theta() -> f32 {
    10_000.0
}

impl ModelConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads
            .unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn expert_count(&self) -> usize {
        self.num_experts.unwrap_or(0)
    }

    pub fn top_k_experts(&self) -> usize {
        self.num_experts_per_tok.unwrap_or(2).max(1)
    }

    pub fn moe_inter_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn is_mla(&self) -> bool {
        self.kv_lora_rank.is_some()
            && self.qk_nope_head_dim.is_some()
            && self.qk_rope_head_dim.is_some()
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as u32))
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// Result of a real autoregressive generation pass.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub tokens_generated: usize,
    pub elapsed_secs: f32,
    pub tok_per_sec: f32,
}

struct GpuMatvecState {
    gpu: GpuBackend,
    stream: StreamHandle,
    d_x: VramBuffer,
    d_out: VramBuffer,
    weights: HashMap<String, (VramBuffer, Dtype, usize, usize)>,
}

fn align_up_128(n: usize) -> usize {
    n.div_ceil(MIN_ALIGNMENT_BYTES) * MIN_ALIGNMENT_BYTES
}

impl GpuMatvecState {
    fn try_init(
        st: &MultiSafeTensors<'_>,
        max_x_dim: usize,
        max_out_dim: usize,
        vram_budget_bytes: usize,
    ) -> Option<Self> {
        if GpuBackend::is_mock() || GpuBackend::cuda_device_count() == 0 {
            return None;
        }
        let gpu = GpuBackend::new();
        let stream = gpu.create_stream("inference").ok()?;
        let d_x = gpu.alloc_vram(align_up_128(max_x_dim * 4)).ok()?;
        let d_out = gpu.alloc_vram(align_up_128(max_out_dim * 4)).ok()?;
        let mut used = d_x.len() + d_out.len();
        let mut weights = HashMap::new();

        for name in st.names() {
            let Ok(view) = st.tensor(name) else {
                continue;
            };
            if view.shape().len() != 2 {
                continue;
            }
            if !matches!(view.dtype(), Dtype::BF16 | Dtype::F16) {
                continue;
            }
            let bytes = view.data();
            let alloc_len = align_up_128(bytes.len());
            if used + alloc_len > vram_budget_bytes {
                continue;
            }
            if let Ok(buf) = gpu.alloc_vram(alloc_len) {
                let copy_ok = unsafe {
                    gpu.memcpy_h2d_async(buf.as_mut_ptr(), bytes.as_ptr(), bytes.len(), &stream)
                };
                if copy_ok.is_ok() {
                    used += alloc_len;
                    weights.insert(
                        name.to_string(),
                        (buf, view.dtype(), view.shape()[0], view.shape()[1]),
                    );
                }
            }
        }

        if weights.is_empty() {
            return None;
        }
        Some(Self {
            gpu,
            stream,
            d_x,
            d_out,
            weights,
        })
    }

    fn try_matvec(&self, out: &mut [f32], name: &str, x: &[f32]) -> bool {
        let Some((d_w, dtype, out_dim, in_dim)) = self.weights.get(name) else {
            return false;
        };
        let x_bytes = in_dim * 4;
        let out_bytes = out_dim * 4;
        if x_bytes > self.d_x.len() || out_bytes > self.d_out.len() {
            return false;
        }
        unsafe {
            if self
                .gpu
                .memcpy_h2d_async(
                    self.d_x.as_mut_ptr(),
                    x.as_ptr() as *const u8,
                    x_bytes,
                    &self.stream,
                )
                .is_err()
            {
                return false;
            }
            let k_res = match dtype {
                Dtype::BF16 => self.gpu.matvec_bf16(
                    d_w.as_ptr() as *const u16,
                    self.d_x.as_ptr() as *const f32,
                    self.d_out.as_mut_ptr() as *mut f32,
                    *out_dim,
                    *in_dim,
                    &self.stream,
                ),
                Dtype::F16 => self.gpu.matvec_f16(
                    d_w.as_ptr() as *const u16,
                    self.d_x.as_ptr() as *const f32,
                    self.d_out.as_mut_ptr() as *mut f32,
                    *out_dim,
                    *in_dim,
                    &self.stream,
                ),
                _ => return false,
            };
            if k_res.is_err() {
                return false;
            }
            self.gpu
                .memcpy_d2h(
                    out.as_mut_ptr() as *mut u8,
                    self.d_out.as_ptr(),
                    out_bytes,
                    &self.stream,
                )
                .is_ok()
        }
    }
}

fn matvec_tensor(
    out: &mut [f32],
    st: &MultiSafeTensors<'_>,
    gpu_state: Option<&GpuMatvecState>,
    name: &str,
    x: &[f32],
) -> Result<(), String> {
    if let Some(gpu) = gpu_state {
        if gpu.try_matvec(out, name, x) {
            return Ok(());
        }
    }
    let view = st.tensor(name)?;
    let shape = view.shape();
    if shape.len() != 2 {
        return Err(format!("Tensor '{name}' bukan matriks 2D: {shape:?}"));
    }
    let out_dim = shape[0];
    let in_dim = shape[1];
    if out.len() < out_dim || x.len() < in_dim {
        return Err(format!(
            "Arsitektur/dimensi tensor '{name}' ({out_dim}x{in_dim}) tidak cocok dengan buffer ({}x{}). Model ini mungkin memakai arsitektur khusus (misal DeepSeek-V2 MLA) yang belum didukung penuh.",
            out.len(),
            x.len()
        ));
    }
    let bytes = view.data();
    match view.dtype() {
        Dtype::BF16 => matvec_bf16(out, bytes, x, out_dim, in_dim),
        Dtype::F16 => matvec_f16(out, bytes, x, out_dim, in_dim),
        Dtype::F32 => matvec_f32(out, bytes, x, out_dim, in_dim),
        other => {
            return Err(format!(
                "Dtype {other:?} pada tensor '{name}' belum didukung di CPU runner"
            ))
        }
    }
    Ok(())
}

fn add_optional_bias(
    out: &mut [f32],
    st: &MultiSafeTensors<'_>,
    name: &str,
) -> Result<(), String> {
    let Ok(view) = st.tensor(name) else {
        return Ok(());
    };
    let bytes = view.data();
    match view.dtype() {
        Dtype::BF16 => {
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                *slot += bf16_to_f32(bits);
            }
        }
        Dtype::F16 => {
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                *slot += f16_to_f32(bits);
            }
        }
        Dtype::F32 => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += f32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
            }
        }
        other => return Err(format!("Dtype {other:?} tidak didukung untuk bias '{name}'")),
    }
    Ok(())
}

fn read_vector_f32(
    st: &MultiSafeTensors<'_>,
    name: &str,
    out: &mut [f32],
) -> Result<(), String> {
    let view = st.tensor(name)?;
    let bytes = view.data();
    match view.dtype() {
        Dtype::BF16 => {
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                *slot = bf16_to_f32(bits);
            }
        }
        Dtype::F16 => {
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                *slot = f16_to_f32(bits);
            }
        }
        Dtype::F32 => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = f32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
            }
        }
        other => return Err(format!("Dtype {other:?} tidak didukung untuk '{name}'")),
    }
    Ok(())
}

fn read_embedding_row(
    st: &MultiSafeTensors<'_>,
    name: &str,
    token_id: u32,
    out: &mut [f32],
) -> Result<(), String> {
    let view = st.tensor(name)?;
    let hidden = out.len();
    let row = token_id as usize;
    let bytes = view.data();
    match view.dtype() {
        Dtype::BF16 => {
            let base = row * hidden * 2;
            for (i, slot) in out.iter_mut().enumerate() {
                let off = base + i * 2;
                let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                *slot = bf16_to_f32(bits);
            }
        }
        Dtype::F16 => {
            let base = row * hidden * 2;
            for (i, slot) in out.iter_mut().enumerate() {
                let off = base + i * 2;
                let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                *slot = f16_to_f32(bits);
            }
        }
        Dtype::F32 => {
            let base = row * hidden * 4;
            for (i, slot) in out.iter_mut().enumerate() {
                let off = base + i * 4;
                *slot = f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
            }
        }
        other => return Err(format!("Dtype embedding {other:?} belum didukung")),
    }
    Ok(())
}

/// Zero-copy weight store supporting both single `model.safetensors` and
/// multi-shard `model.safetensors.index.json` checkpoints (e.g. `Qwen3-30B-A3B`, `OLMoE-1B-7B`).
struct WeightMmaps {
    mmaps: Vec<Mmap>,
    /// Maps tensor name -> index in `mmaps` (empty for single-file checkpoints).
    weight_map: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct HfSafetensorsIndex {
    weight_map: HashMap<String, String>,
}

impl WeightMmaps {
    fn open(model_dir: &Path) -> Result<Self, String> {
        let single = model_dir.join("model.safetensors");
        if single.is_file() {
            let f = File::open(&single)
                .map_err(|e| format!("Gagal membuka model.safetensors: {e}"))?;
            // SAFETY: immutable read-only checkpoint file.
            let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap gagal: {e}"))? };
            return Ok(Self {
                mmaps: vec![mmap],
                weight_map: HashMap::new(),
            });
        }

        let index_path = model_dir.join("model.safetensors.index.json");
        let raw = fs::read_to_string(&index_path)
            .map_err(|e| format!("Gagal membaca model.safetensors.index.json: {e}"))?;
        let idx: HfSafetensorsIndex = serde_json::from_str(&raw)
            .map_err(|e| format!("model.safetensors.index.json tidak valid: {e}"))?;

        let mut file_to_idx: HashMap<String, usize> = HashMap::new();
        let mut mmaps = Vec::new();
        let mut weight_map = HashMap::new();

        for (tensor_name, filename) in idx.weight_map {
            let shard_idx = if let Some(&existing) = file_to_idx.get(&filename) {
                existing
            } else {
                let f = File::open(model_dir.join(&filename))
                    .map_err(|e| format!("Gagal membuka shard '{filename}': {e}"))?;
                // SAFETY: immutable read-only checkpoint shard.
                let mmap = unsafe {
                    Mmap::map(&f).map_err(|e| format!("mmap shard '{filename}' gagal: {e}"))?
                };
                let new_idx = mmaps.len();
                mmaps.push(mmap);
                file_to_idx.insert(filename, new_idx);
                new_idx
            };
            weight_map.insert(tensor_name, shard_idx);
        }

        if mmaps.is_empty() {
            return Err("Tidak ada file .safetensors yang ditemukan di index.".to_string());
        }
        Ok(Self { mmaps, weight_map })
    }

    fn deserialize(&self) -> Result<MultiSafeTensors<'_>, String> {
        let mut shards = Vec::with_capacity(self.mmaps.len());
        for (i, mmap) in self.mmaps.iter().enumerate() {
            let st = SafeTensors::deserialize(&mmap[..])
                .map_err(|e| format!("Safetensors header error (shard {i}): {e}"))?;
            shards.push(st);
        }
        Ok(MultiSafeTensors {
            shards,
            weight_map: &self.weight_map,
        })
    }
}

struct MultiSafeTensors<'a> {
    shards: Vec<SafeTensors<'a>>,
    weight_map: &'a HashMap<String, usize>,
}

impl<'a> MultiSafeTensors<'a> {
    fn tensor(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>, String> {
        if let Some(&idx) = self.weight_map.get(name) {
            return self.shards[idx]
                .tensor(name)
                .map_err(|_| format!("Tensor '{name}' tidak ditemukan di shard {idx}"));
        }
        for st in &self.shards {
            if let Ok(view) = st.tensor(name) {
                return Ok(view);
            }
        }
        Err(format!("Tensor '{name}' tidak ditemukan di .safetensors"))
    }

    fn names(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for st in &self.shards {
            out.extend(st.names().into_iter().map(|s| s.as_str()));
        }
        out
    }
}

/// Checks if `model_dir` contains a runnable HuggingFace checkpoint (`config.json` +
/// `tokenizer.json` + either `model.safetensors` or `model.safetensors.index.json`).
pub fn is_runnable_hf_dir(model_dir: &Path) -> bool {
    model_dir.join("config.json").is_file()
        && model_dir.join("tokenizer.json").is_file()
        && (model_dir.join("model.safetensors").is_file()
            || model_dir.join("model.safetensors.index.json").is_file())
}

/// Executes a full autoregressive forward pass using `ComputeBackend::Auto`.
pub fn generate_reply_from_dir(
    model_dir: &Path,
    user_prompt: &str,
    max_new_tokens: usize,
) -> Result<GenerationResult, String> {
    generate_reply_from_dir_with_backend(
        model_dir,
        user_prompt,
        max_new_tokens,
        ComputeBackend::Auto,
        6.5,
    )
}

/// Executes a full autoregressive forward pass on a HuggingFace checkpoint directory
/// (`SmolLM2-135M-Instruct`, `Qwen2.5-0.5B-Instruct`, Llama-family) using zero-copy `mmap`
/// weights, `PagedKvCache`, and optional NVIDIA CUDA GPU offload.
pub fn generate_reply_from_dir_with_backend(
    model_dir: &Path,
    user_prompt: &str,
    max_new_tokens: usize,
    backend: ComputeBackend,
    vram_budget_gb: f32,
) -> Result<GenerationResult, String> {
    generate_reply_streaming(
        model_dir,
        user_prompt,
        max_new_tokens,
        0.0,
        backend,
        vram_budget_gb,
        |_| true,
    )
}

struct HotModelEntry {
    model_dir: PathBuf,
    backend: ComputeBackend,
    vram_budget_tenths: u32,
    cfg: ModelConfig,
    tokenizer: BpeTokenizer,
    weight_mmaps: WeightMmaps,
    gpu_state: Option<GpuMatvecState>,
    /// Cached KV-Cache & token prefix from the previous request (Prefix Caching).
    cached_prefix_ids: Vec<u32>,
    cached_kv_cache: Option<PagedKvCache>,
    cached_kv_max_seq: usize,
}

static HOT_MODEL_CACHE: Mutex<Option<HotModelEntry>> = Mutex::new(None);

/// Executes a full autoregressive forward pass and invokes `on_token` with each newly decoded
/// UTF-8 text chunk as soon as it is generated (real-time token streaming).
/// Returning `false` from `on_token` aborts generation immediately (e.g., client disconnected).
pub fn generate_reply_streaming<F>(
    model_dir: &Path,
    user_prompt: &str,
    max_new_tokens: usize,
    temperature: f32,
    backend: ComputeBackend,
    vram_budget_gb: f32,
    on_token: F,
) -> Result<GenerationResult, String>
where
    F: FnMut(&str) -> bool,
{
    let turns = [ChatTurn {
        role: "user".to_string(),
        content: user_prompt.to_string(),
    }];
    generate_messages_streaming(
        model_dir,
        &turns,
        None,
        max_new_tokens,
        temperature,
        backend,
        vram_budget_gb,
        on_token,
    )
}

/// Executes a multi-turn + optional OpenAI `tools` autoregressive forward pass, reusing the
/// persistent hot-model VRAM cache (`HOT_MODEL_CACHE`) for 0 ms reload latency across turns.
#[allow(clippy::too_many_arguments)]
pub fn generate_messages_streaming<F>(
    model_dir: &Path,
    messages: &[ChatTurn],
    tools_json: Option<&str>,
    max_new_tokens: usize,
    temperature: f32,
    backend: ComputeBackend,
    vram_budget_gb: f32,
    mut on_token: F,
) -> Result<GenerationResult, String>
where
    F: FnMut(&str) -> bool,
{
    let budget_tenths = (vram_budget_gb.clamp(0.5, 64.0) * 10.0).round() as u32;
    let mut cache_guard = HOT_MODEL_CACHE.lock().unwrap_or_else(|e| e.into_inner());

    let needs_load = match cache_guard.as_ref() {
        Some(entry) => {
            entry.model_dir != model_dir
                || entry.backend != backend
                || entry.vram_budget_tenths != budget_tenths
        }
        None => true,
    };

    if needs_load {
        // Release previous model's VRAM buffers before allocating the new one.
        *cache_guard = None;

        let cfg_raw = fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Gagal membaca config.json: {e}"))?;
        let cfg: ModelConfig =
            serde_json::from_str(&cfg_raw).map_err(|e| format!("config.json tidak valid: {e}"))?;
        let tokenizer = BpeTokenizer::from_file(&model_dir.join("tokenizer.json"))?;
        let weight_mmaps = WeightMmaps::open(model_dir)?;

        let gpu_state = if backend == ComputeBackend::CpuOnly {
            None
        } else {
            let st_init = weight_mmaps.deserialize()?;
            let hidden = cfg.hidden_size;
            let shared_inter = cfg.moe_inter_size() * cfg.n_shared_experts.unwrap_or(0);
            let inter = cfg.intermediate_size.max(cfg.moe_inter_size()).max(shared_inter);
            let kv_lora_rank = cfg.kv_lora_rank.unwrap_or(0);
            let qk_nope_dim = cfg.qk_nope_head_dim.unwrap_or(0);
            let qk_rope_dim = cfg.qk_rope_head_dim.unwrap_or(0);
            let q_head_dim = qk_nope_dim + qk_rope_dim;
            let v_head_dim = cfg.v_head_dim.unwrap_or(cfg.head_dim());
            let q_dim = cfg.num_attention_heads * cfg.head_dim();
            let mla_q_dim = cfg.num_attention_heads * q_head_dim;
            let mla_v_dim = cfg.num_attention_heads * v_head_dim;
            let mla_kv_b_len = if cfg.is_mla() {
                cfg.num_attention_heads * (qk_nope_dim + v_head_dim)
            } else {
                1
            };
            let budget_bytes = ((vram_budget_gb.clamp(0.5, 64.0) as f64) * 1024.0 * 1024.0 * 1024.0) as usize;
            let max_x = hidden.max(inter).max(kv_lora_rank).max(mla_v_dim).max(q_dim);
            let max_out = hidden
                .max(inter)
                .max(cfg.vocab_size)
                .max(mla_q_dim)
                .max(q_dim)
                .max(mla_kv_b_len);
            GpuMatvecState::try_init(&st_init, max_x, max_out, budget_bytes)
        };

        *cache_guard = Some(HotModelEntry {
            model_dir: model_dir.to_path_buf(),
            backend,
            vram_budget_tenths: budget_tenths,
            cfg,
            tokenizer,
            weight_mmaps,
            gpu_state,
            cached_prefix_ids: Vec::new(),
            cached_kv_cache: None,
            cached_kv_max_seq: 0,
        });
    }

    let entry = cache_guard.as_mut().expect("just loaded");
    let cfg = &entry.cfg;
    let tokenizer = &entry.tokenizer;
    let st = entry.weight_mmaps.deserialize()?;
    let gpu_state = entry.gpu_state.as_ref();

    let formatted = tokenizer.format_chat_messages(messages, tools_json);
    let prompt_ids = tokenizer.encode(&formatted);
    if prompt_ids.is_empty() {
        return Err("Prompt menghasilkan 0 token.".to_string());
    }

    let mut eos_ids = tokenizer.eos_token_ids();
    for id in cfg.eos_ids() {
        if !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    }

    let hidden = cfg.hidden_size;
    let shared_inter = cfg.moe_inter_size() * cfg.n_shared_experts.unwrap_or(0);
    let inter = cfg.intermediate_size.max(cfg.moe_inter_size()).max(shared_inter);
    let num_experts = cfg.expert_count();
    let top_k = cfg.top_k_experts().min(num_experts.max(1));
    let n_heads = cfg.num_attention_heads;
    let n_kv_heads = cfg.kv_heads();
    let head_dim = cfg.head_dim();
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let kv_mul = (n_heads / n_kv_heads).max(1);
    let max_seq = prompt_ids.len() + max_new_tokens + 4;

    let is_mla = cfg.is_mla();
    let kv_lora_rank = cfg.kv_lora_rank.unwrap_or(0);
    let qk_nope_dim = cfg.qk_nope_head_dim.unwrap_or(0);
    let qk_rope_dim = cfg.qk_rope_head_dim.unwrap_or(0);
    let q_head_dim = qk_nope_dim + qk_rope_dim;
    let v_head_dim = cfg.v_head_dim.unwrap_or(head_dim);
    let mla_q_dim = n_heads * q_head_dim;
    let mla_v_dim = n_heads * v_head_dim;

    let kv_alloc_seq = max_seq.max(4096);
    let mut prefix_hit = 0usize;
    let mut kv_cache = if is_mla {
        PagedKvCache::new(1, 1, 1, 1)
    } else if entry.cached_kv_cache.is_some() && entry.cached_kv_max_seq >= max_seq {
        prefix_hit = entry
            .cached_prefix_ids
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        entry.cached_kv_cache.take().unwrap()
    } else {
        entry.cached_prefix_ids.clear();
        entry.cached_kv_cache = None;
        entry.cached_kv_max_seq = kv_alloc_seq;
        PagedKvCache::new(cfg.num_hidden_layers, n_kv_heads, head_dim, kv_alloc_seq)
    };
    let mut mla_k_cache = if is_mla {
        vec![0.0_f32; cfg.num_hidden_layers * max_seq * mla_q_dim]
    } else {
        Vec::new()
    };
    let mut mla_v_cache = if is_mla {
        vec![0.0_f32; cfg.num_hidden_layers * max_seq * mla_v_dim]
    } else {
        Vec::new()
    };

    // Pre-allocated scratch buffers (zero heap allocation inside decode loop).
    let mut x = vec![0.0_f32; hidden];
    let mut xb = vec![0.0_f32; hidden];
    let mut xb2 = vec![0.0_f32; hidden];
    let mut norm_w = vec![0.0_f32; hidden.max(kv_lora_rank).max(head_dim)];
    let mut q = vec![0.0_f32; if is_mla { mla_q_dim } else { q_dim }];
    let mut k = vec![0.0_f32; kv_dim];
    let mut v = vec![0.0_f32; kv_dim];
    let mut mla_kv_a = vec![0.0_f32; if is_mla { kv_lora_rank + qk_rope_dim } else { 1 }];
    let mut mla_c_kv = vec![0.0_f32; if is_mla { kv_lora_rank } else { 1 }];
    let mut mla_kv_b = vec![
        0.0_f32;
        if is_mla {
            n_heads * (qk_nope_dim + v_head_dim)
        } else {
            1
        }
    ];
    let mut att_out = vec![0.0_f32; if is_mla { mla_v_dim } else { q_dim }];
    let mut qk_norm_tmp = vec![0.0_f32; head_dim];
    let mut scores = vec![0.0_f32; max_seq];
    let mut gate = vec![0.0_f32; inter];
    let mut up = vec![0.0_f32; inter];
    let mut swiglu_buf = vec![0.0_f32; inter];
    let mut router_logits = vec![0.0_f32; num_experts.max(1)];
    let mut logits = vec![0.0_f32; cfg.vocab_size];

    let lm_head_name = if cfg.tie_word_embeddings || st.tensor("lm_head.weight").is_err() {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };

    let mut forward_one = |token_id: u32, pos: usize, compute_logits: bool| -> Result<u32, String> {
        read_embedding_row(&st, "model.embed_tokens.weight", token_id, &mut x)?;

        for layer in 0..cfg.num_hidden_layers {
            let ln1 = format!("model.layers.{layer}.input_layernorm.weight");
            read_vector_f32(&st, &ln1, &mut norm_w[..hidden])?;
            rmsnorm(&mut xb, &x, &norm_w[..hidden], cfg.rms_norm_eps);

            if is_mla {
                // DeepSeek-V2 Multi-Head Latent Attention (MLA)
                matvec_tensor(
                    &mut q,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.self_attn.q_proj.weight"),
                    &xb,
                )?;
                for h in 0..n_heads {
                    let pe_start = h * q_head_dim + qk_nope_dim;
                    rope_interleaved_inplace(
                        &mut q[pe_start..pe_start + qk_rope_dim],
                        pos,
                        1,
                        qk_rope_dim,
                        cfg.rope_theta,
                    );
                }

                matvec_tensor(
                    &mut mla_kv_a,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.self_attn.kv_a_proj_with_mqa.weight"),
                    &xb,
                )?;
                read_vector_f32(
                    &st,
                    &format!("model.layers.{layer}.self_attn.kv_a_layernorm.weight"),
                    &mut norm_w[..kv_lora_rank],
                )?;
                rmsnorm(
                    &mut mla_c_kv,
                    &mla_kv_a[..kv_lora_rank],
                    &norm_w[..kv_lora_rank],
                    cfg.rms_norm_eps,
                );
                rope_interleaved_inplace(
                    &mut mla_kv_a[kv_lora_rank..kv_lora_rank + qk_rope_dim],
                    pos,
                    1,
                    qk_rope_dim,
                    cfg.rope_theta,
                );
                matvec_tensor(
                    &mut mla_kv_b,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.self_attn.kv_b_proj.weight"),
                    &mla_c_kv,
                )?;

                let k_base = (layer * max_seq + pos) * mla_q_dim;
                let v_base = (layer * max_seq + pos) * mla_v_dim;
                let kv_b_stride = qk_nope_dim + v_head_dim;
                for h in 0..n_heads {
                    let src = h * kv_b_stride;
                    let k_dst = k_base + h * q_head_dim;
                    mla_k_cache[k_dst..k_dst + qk_nope_dim]
                        .copy_from_slice(&mla_kv_b[src..src + qk_nope_dim]);
                    mla_k_cache[k_dst + qk_nope_dim..k_dst + q_head_dim]
                        .copy_from_slice(&mla_kv_a[kv_lora_rank..kv_lora_rank + qk_rope_dim]);

                    let v_dst = v_base + h * v_head_dim;
                    mla_v_cache[v_dst..v_dst + v_head_dim]
                        .copy_from_slice(&mla_kv_b[src + qk_nope_dim..src + kv_b_stride]);
                }

                let inv_sqrt_d = 1.0_f32 / (q_head_dim as f32).sqrt();
                att_out.fill(0.0);
                for h in 0..n_heads {
                    let q_head = &q[h * q_head_dim..(h + 1) * q_head_dim];
                    for t in 0..=pos {
                        let k_off = (layer * max_seq + t) * mla_q_dim + h * q_head_dim;
                        let k_head = &mla_k_cache[k_off..k_off + q_head_dim];
                        let mut dot = 0.0_f32;
                        for d in 0..q_head_dim {
                            dot += q_head[d] * k_head[d];
                        }
                        scores[t] = dot * inv_sqrt_d;
                    }
                    softmax_inplace(&mut scores[..=pos]);

                    let out_head = &mut att_out[h * v_head_dim..(h + 1) * v_head_dim];
                    for t in 0..=pos {
                        let v_off = (layer * max_seq + t) * mla_v_dim + h * v_head_dim;
                        let v_head = &mla_v_cache[v_off..v_off + v_head_dim];
                        let w = scores[t];
                        for d in 0..v_head_dim {
                            out_head[d] += w * v_head[d];
                        }
                    }
                }
            } else {
                matvec_tensor(
                    &mut q,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.self_attn.q_proj.weight"),
                    &xb,
                )?;
                add_optional_bias(
                    &mut q,
                    &st,
                    &format!("model.layers.{layer}.self_attn.q_proj.bias"),
                )?;
                matvec_tensor(
                    &mut k,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.self_attn.k_proj.weight"),
                    &xb,
                )?;
                add_optional_bias(
                    &mut k,
                    &st,
                    &format!("model.layers.{layer}.self_attn.k_proj.bias"),
                )?;
                matvec_tensor(
                    &mut v,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.self_attn.v_proj.weight"),
                    &xb,
                )?;
                add_optional_bias(
                    &mut v,
                    &st,
                    &format!("model.layers.{layer}.self_attn.v_proj.bias"),
                )?;

                // Qwen3 optional per-head QK-Norm (`q_norm.weight` & `k_norm.weight`)
                let q_norm_name = format!("model.layers.{layer}.self_attn.q_norm.weight");
                if st.tensor(&q_norm_name).is_ok() {
                    read_vector_f32(&st, &q_norm_name, &mut norm_w[..head_dim])?;
                    for h in 0..n_heads {
                        let slice = &mut q[h * head_dim..(h + 1) * head_dim];
                        rmsnorm(&mut qk_norm_tmp, slice, &norm_w[..head_dim], cfg.rms_norm_eps);
                        slice.copy_from_slice(&qk_norm_tmp);
                    }
                }
                let k_norm_name = format!("model.layers.{layer}.self_attn.k_norm.weight");
                if st.tensor(&k_norm_name).is_ok() {
                    read_vector_f32(&st, &k_norm_name, &mut norm_w[..head_dim])?;
                    for h in 0..n_kv_heads {
                        let slice = &mut k[h * head_dim..(h + 1) * head_dim];
                        rmsnorm(&mut qk_norm_tmp, slice, &norm_w[..head_dim], cfg.rms_norm_eps);
                        slice.copy_from_slice(&qk_norm_tmp);
                    }
                }

                rope_inplace(&mut q, pos, n_heads, head_dim, cfg.rope_theta);
                rope_inplace(&mut k, pos, n_kv_heads, head_dim, cfg.rope_theta);

                kv_cache.append(layer, pos, &k, &v);

                // Grouped-Query Attention (GQA) — AVX2+FMA SIMD + head-parallel for long context
                let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
                att_out.fill(0.0);
                if pos >= 128 && n_heads >= 4 {
                    let q_ref = &q;
                    let kv_ref = &kv_cache;
                    std::thread::scope(|s| {
                        for (h, out_head) in att_out.chunks_mut(head_dim).enumerate().take(n_heads) {
                            s.spawn(move || {
                                let q_head = &q_ref[h * head_dim..(h + 1) * head_dim];
                                let kv_h = h / kv_mul;
                                let kv_off = kv_h * head_dim;
                                let mut local_scores = vec![0.0_f32; pos + 1];
                                for t in 0..=pos {
                                    let (k_t, _) = kv_ref.get(layer, t);
                                    let k_head = &k_t[kv_off..kv_off + head_dim];
                                    local_scores[t] = dot_f32(q_head, k_head) * inv_sqrt_d;
                                }
                                softmax_inplace(&mut local_scores);
                                for (t, &w) in local_scores.iter().enumerate() {
                                    let (_, v_t) = kv_ref.get(layer, t);
                                    let v_head = &v_t[kv_off..kv_off + head_dim];
                                    axpy_f32(out_head, v_head, w);
                                }
                            });
                        }
                    });
                } else {
                    for h in 0..n_heads {
                        let q_head = &q[h * head_dim..(h + 1) * head_dim];
                        let kv_h = h / kv_mul;
                        let kv_off = kv_h * head_dim;

                        for t in 0..=pos {
                            let (k_t, _) = kv_cache.get(layer, t);
                            let k_head = &k_t[kv_off..kv_off + head_dim];
                            scores[t] = dot_f32(q_head, k_head) * inv_sqrt_d;
                        }
                        softmax_inplace(&mut scores[..=pos]);

                        let out_head = &mut att_out[h * head_dim..(h + 1) * head_dim];
                        for t in 0..=pos {
                            let (_, v_t) = kv_cache.get(layer, t);
                            let v_head = &v_t[kv_off..kv_off + head_dim];
                            axpy_f32(out_head, v_head, scores[t]);
                        }
                    }
                }
            }

            matvec_tensor(
                &mut xb2,
                &st,
                gpu_state,
                &format!("model.layers.{layer}.self_attn.o_proj.weight"),
                &att_out,
            )?;
            for i in 0..hidden {
                x[i] += xb2[i];
            }

            let ln2 = format!("model.layers.{layer}.post_attention_layernorm.weight");
            read_vector_f32(&st, &ln2, &mut norm_w[..hidden])?;
            rmsnorm(&mut xb, &x, &norm_w[..hidden], cfg.rms_norm_eps);

            let router_name = format!("model.layers.{layer}.mlp.gate.weight");
            if num_experts > 0 && st.tensor(&router_name).is_ok() {
                // MoE Top-K Router Forward Pass (OLMoE / Qwen3-MoE / Mixtral layout)
                let moe_inter = cfg.moe_inter_size();
                matvec_tensor(
                    &mut router_logits[..num_experts],
                    &st,
                    gpu_state,
                    &router_name,
                    &xb,
                )?;
                softmax_inplace(&mut router_logits[..num_experts]);

                // Select Top-K experts by router probability.
                let mut selected: Vec<(usize, f32)> = router_logits[..num_experts]
                    .iter()
                    .copied()
                    .enumerate()
                    .collect();
                selected.sort_by(|a, b| b.1.total_cmp(&a.1));
                selected.truncate(top_k);
                let w_sum: f32 = selected.iter().map(|(_, w)| *w).sum::<f32>().max(1e-9);

                for (exp_id, raw_w) in selected {
                    let norm_exp_w = raw_w / w_sum;
                    matvec_tensor(
                        &mut gate[..moe_inter],
                        &st,
                        gpu_state,
                        &format!("model.layers.{layer}.mlp.experts.{exp_id}.gate_proj.weight"),
                        &xb,
                    )?;
                    matvec_tensor(
                        &mut up[..moe_inter],
                        &st,
                        gpu_state,
                        &format!("model.layers.{layer}.mlp.experts.{exp_id}.up_proj.weight"),
                        &xb,
                    )?;
                    swiglu(
                        &mut swiglu_buf[..moe_inter],
                        &gate[..moe_inter],
                        &up[..moe_inter],
                    );
                    matvec_tensor(
                        &mut xb2,
                        &st,
                        gpu_state,
                        &format!("model.layers.{layer}.mlp.experts.{exp_id}.down_proj.weight"),
                        &swiglu_buf[..moe_inter],
                    )?;
                    for i in 0..hidden {
                        x[i] += norm_exp_w * xb2[i];
                    }
                }

                // DeepSeek-V2 Shared Experts (if present in this layer)
                let shared_gate = format!("model.layers.{layer}.mlp.shared_experts.gate_proj.weight");
                if shared_inter > 0 && st.tensor(&shared_gate).is_ok() {
                    matvec_tensor(
                        &mut gate[..shared_inter],
                        &st,
                        gpu_state,
                        &shared_gate,
                        &xb,
                    )?;
                    matvec_tensor(
                        &mut up[..shared_inter],
                        &st,
                        gpu_state,
                        &format!("model.layers.{layer}.mlp.shared_experts.up_proj.weight"),
                        &xb,
                    )?;
                    swiglu(
                        &mut swiglu_buf[..shared_inter],
                        &gate[..shared_inter],
                        &up[..shared_inter],
                    );
                    matvec_tensor(
                        &mut xb2,
                        &st,
                        gpu_state,
                        &format!("model.layers.{layer}.mlp.shared_experts.down_proj.weight"),
                        &swiglu_buf[..shared_inter],
                    )?;
                    for i in 0..hidden {
                        x[i] += xb2[i];
                    }
                }
            } else {
                matvec_tensor(
                    &mut gate[..cfg.intermediate_size],
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.mlp.gate_proj.weight"),
                    &xb,
                )?;
                matvec_tensor(
                    &mut up[..cfg.intermediate_size],
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.mlp.up_proj.weight"),
                    &xb,
                )?;
                swiglu(
                    &mut swiglu_buf[..cfg.intermediate_size],
                    &gate[..cfg.intermediate_size],
                    &up[..cfg.intermediate_size],
                );
                matvec_tensor(
                    &mut xb2,
                    &st,
                    gpu_state,
                    &format!("model.layers.{layer}.mlp.down_proj.weight"),
                    &swiglu_buf[..cfg.intermediate_size],
                )?;
                for i in 0..hidden {
                    x[i] += xb2[i];
                }
            }
        }

        if compute_logits {
            read_vector_f32(&st, "model.norm.weight", &mut norm_w[..hidden])?;
            rmsnorm(&mut xb, &x, &norm_w[..hidden], cfg.rms_norm_eps);
            matvec_tensor(&mut logits, &st, gpu_state, lm_head_name, &xb)?;
            return Ok(sample_next_token(&logits, temperature, pos as u64));
        }
        Ok(0)
    };

    let t_start = Instant::now();
    // 1. Prefill prompt tokens (skipping cached prefix tokens!) with live progress logging.
    let last_prompt_idx = prompt_ids.len() - 1;
    let total_compute = prompt_ids.len().saturating_sub(prefix_hit);
    let mut next_token = 0u32;
    println!(
        "[PREFILL] prompt={} tok | prefix_cache_hit={} tok | compute={} tok",
        prompt_ids.len(),
        prefix_hit,
        total_compute
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
    for (step_i, (pos, &tok)) in prompt_ids.iter().enumerate().skip(prefix_hit).enumerate() {
        next_token = forward_one(tok, pos, pos == last_prompt_idx)?;
        let done = step_i + 1;
        if total_compute >= 200 && (done % 250 == 0 || done == total_compute) {
            let secs = t_start.elapsed().as_secs_f32().max(0.001);
            let tps = done as f32 / secs;
            let rem_secs = ((total_compute - done) as f32 / tps.max(0.01)) as u64;
            println!(
                "[PREFILL] {done}/{total_compute} tok ({:.1}%) • {:.1} tok/s • ETA {}m {:02}s",
                (done as f32 / total_compute as f32) * 100.0,
                tps,
                rem_secs / 60,
                rem_secs % 60
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }

    // 2. Autoregressive decode loop with real-time UTF-8 delta streaming.
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut emitted_len = 0usize;

    for step in 0..max_new_tokens {
        if eos_ids.contains(&next_token) {
            break;
        }
        generated.push(next_token);
        let decoded_so_far = tokenizer.decode(&generated);
        if decoded_so_far.len() > emitted_len && decoded_so_far.is_char_boundary(emitted_len) {
            let delta = &decoded_so_far[emitted_len..];
            if !delta.is_empty() {
                emitted_len = decoded_so_far.len();
                if !on_token(delta) {
                    break;
                }
            }
        }
        let pos = prompt_ids.len() + step;
        next_token = forward_one(next_token, pos, true)?;
    }

    drop(forward_one);
    if !is_mla {
        entry.cached_prefix_ids = prompt_ids;
        entry.cached_kv_cache = Some(kv_cache);
    }

    let elapsed = t_start.elapsed().as_secs_f32().max(0.001);
    let tok_per_sec = generated.len() as f32 / elapsed;
    let text = tokenizer.decode(&generated).trim().to_string();

    Ok(GenerationResult {
        text,
        tokens_generated: generated.len(),
        elapsed_secs: elapsed,
        tok_per_sec,
    })
}

fn sample_next_token(logits: &[f32], temperature: f32, step_seed: u64) -> u32 {
    if temperature <= 0.05 {
        return argmax(logits);
    }
    // Lightweight top-k=40 temperature sampling (zero external crates).
    let mut top: [(usize, f32); 40] = [(0, f32::NEG_INFINITY); 40];
    for (i, &val) in logits.iter().enumerate() {
        if val > top[39].1 {
            top[39] = (i, val);
            let mut j = 39;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    let max_v = top[0].1;
    let inv_t = 1.0 / temperature.max(0.05);
    let mut probs = [0.0_f32; 40];
    let mut sum = 0.0_f32;
    for k in 0..40 {
        if top[k].1.is_finite() {
            let p = ((top[k].1 - max_v) * inv_t).exp();
            probs[k] = p;
            sum += p;
        }
    }
    if sum <= 0.0 {
        return top[0].0 as u32;
    }
    let now_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(12345);
    let mut rng = now_nanos ^ (step_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    let target = ((rng as f64 / u64::MAX as f64) as f32) * sum;
    let mut cdf = 0.0_f32;
    for k in 0..40 {
        cdf += probs[k];
        if cdf >= target {
            return top[k].0 as u32;
        }
    }
    top[0].0 as u32
}

fn argmax(vals: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}
