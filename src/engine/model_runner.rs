use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::engine::cpu_fallback::{
    bf16_to_f32, f16_to_f32, matvec_bf16, matvec_f16, matvec_f32, rmsnorm, rope_inplace,
    softmax_inplace, swiglu,
};
use crate::engine::kv_cache::PagedKvCache;
use crate::tokenizer::BpeTokenizer;

/// Subset of HuggingFace `config.json` fields required for Llama/SmolLM2/Qwen2.5 forward pass.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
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
        self.hidden_size / self.num_attention_heads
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

fn matvec_tensor(out: &mut [f32], st: &SafeTensors<'_>, name: &str, x: &[f32]) -> Result<(), String> {
    let view = st
        .tensor(name)
        .map_err(|_| format!("Tensor '{name}' tidak ditemukan di .safetensors"))?;
    let shape = view.shape();
    if shape.len() != 2 {
        return Err(format!("Tensor '{name}' bukan matriks 2D: {shape:?}"));
    }
    let out_dim = shape[0];
    let in_dim = shape[1];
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

fn read_vector_f32(st: &SafeTensors<'_>, name: &str, out: &mut [f32]) -> Result<(), String> {
    let view = st
        .tensor(name)
        .map_err(|_| format!("Tensor '{name}' tidak ditemukan"))?;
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
    st: &SafeTensors<'_>,
    name: &str,
    token_id: u32,
    out: &mut [f32],
) -> Result<(), String> {
    let view = st
        .tensor(name)
        .map_err(|_| format!("Tensor embedding '{name}' tidak ditemukan"))?;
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

/// Checks if `model_dir` contains a runnable HuggingFace checkpoint (`config.json` +
/// `tokenizer.json` + `model.safetensors`).
pub fn is_runnable_hf_dir(model_dir: &Path) -> bool {
    model_dir.join("config.json").is_file()
        && model_dir.join("tokenizer.json").is_file()
        && model_dir.join("model.safetensors").is_file()
}

/// Executes a full autoregressive forward pass on a HuggingFace checkpoint directory
/// (`SmolLM2-135M-Instruct`, `Qwen2.5-0.5B-Instruct`, Llama-family) using zero-copy `mmap`
/// weights and `PagedKvCache`.
pub fn generate_reply_from_dir(
    model_dir: &Path,
    user_prompt: &str,
    max_new_tokens: usize,
) -> Result<GenerationResult, String> {
    let cfg_raw = fs::read_to_string(model_dir.join("config.json"))
        .map_err(|e| format!("Gagal membaca config.json: {e}"))?;
    let cfg: ModelConfig =
        serde_json::from_str(&cfg_raw).map_err(|e| format!("config.json tidak valid: {e}"))?;

    let tokenizer = BpeTokenizer::from_file(&model_dir.join("tokenizer.json"))?;
    let st_file = File::open(model_dir.join("model.safetensors"))
        .map_err(|e| format!("Gagal membuka model.safetensors: {e}"))?;
    // SAFETY: `model.safetensors` is an immutable read-only checkpoint file.
    let mmap = unsafe { Mmap::map(&st_file).map_err(|e| format!("mmap gagal: {e}"))? };
    let st = SafeTensors::deserialize(&mmap[..])
        .map_err(|e| format!("Safetensors header error: {e}"))?;

    let formatted = tokenizer.format_chat_prompt(user_prompt);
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
    let inter = cfg.intermediate_size;
    let n_heads = cfg.num_attention_heads;
    let n_kv_heads = cfg.kv_heads();
    let head_dim = cfg.head_dim();
    let kv_dim = n_kv_heads * head_dim;
    let kv_mul = n_heads / n_kv_heads;
    let max_seq = prompt_ids.len() + max_new_tokens + 4;

    let mut kv_cache = PagedKvCache::new(cfg.num_hidden_layers, n_kv_heads, head_dim, max_seq);

    // Pre-allocated scratch buffers (zero heap allocation inside decode loop).
    let mut x = vec![0.0_f32; hidden];
    let mut xb = vec![0.0_f32; hidden];
    let mut xb2 = vec![0.0_f32; hidden];
    let mut norm_w = vec![0.0_f32; hidden];
    let mut q = vec![0.0_f32; hidden];
    let mut k = vec![0.0_f32; kv_dim];
    let mut v = vec![0.0_f32; kv_dim];
    let mut att_out = vec![0.0_f32; hidden];
    let mut scores = vec![0.0_f32; max_seq];
    let mut gate = vec![0.0_f32; inter];
    let mut up = vec![0.0_f32; inter];
    let mut swiglu_buf = vec![0.0_f32; inter];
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
            read_vector_f32(&st, &ln1, &mut norm_w)?;
            rmsnorm(&mut xb, &x, &norm_w, cfg.rms_norm_eps);

            matvec_tensor(
                &mut q,
                &st,
                &format!("model.layers.{layer}.self_attn.q_proj.weight"),
                &xb,
            )?;
            matvec_tensor(
                &mut k,
                &st,
                &format!("model.layers.{layer}.self_attn.k_proj.weight"),
                &xb,
            )?;
            matvec_tensor(
                &mut v,
                &st,
                &format!("model.layers.{layer}.self_attn.v_proj.weight"),
                &xb,
            )?;

            rope_inplace(&mut q, pos, n_heads, head_dim, cfg.rope_theta);
            rope_inplace(&mut k, pos, n_kv_heads, head_dim, cfg.rope_theta);

            kv_cache.append(layer, pos, &k, &v);

            // Grouped-Query Attention (GQA)
            let inv_sqrt_d = 1.0_f32 / (head_dim as f32).sqrt();
            att_out.fill(0.0);
            for h in 0..n_heads {
                let q_head = &q[h * head_dim..(h + 1) * head_dim];
                let kv_h = h / kv_mul;
                let kv_off = kv_h * head_dim;

                for t in 0..=pos {
                    let (k_t, _) = kv_cache.get(layer, t);
                    let k_head = &k_t[kv_off..kv_off + head_dim];
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot += q_head[d] * k_head[d];
                    }
                    scores[t] = dot * inv_sqrt_d;
                }
                softmax_inplace(&mut scores[..=pos]);

                let out_head = &mut att_out[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let (_, v_t) = kv_cache.get(layer, t);
                    let v_head = &v_t[kv_off..kv_off + head_dim];
                    let w = scores[t];
                    for d in 0..head_dim {
                        out_head[d] += w * v_head[d];
                    }
                }
            }

            matvec_tensor(
                &mut xb2,
                &st,
                &format!("model.layers.{layer}.self_attn.o_proj.weight"),
                &att_out,
            )?;
            for i in 0..hidden {
                x[i] += xb2[i];
            }

            let ln2 = format!("model.layers.{layer}.post_attention_layernorm.weight");
            read_vector_f32(&st, &ln2, &mut norm_w)?;
            rmsnorm(&mut xb, &x, &norm_w, cfg.rms_norm_eps);

            matvec_tensor(
                &mut gate,
                &st,
                &format!("model.layers.{layer}.mlp.gate_proj.weight"),
                &xb,
            )?;
            matvec_tensor(
                &mut up,
                &st,
                &format!("model.layers.{layer}.mlp.up_proj.weight"),
                &xb,
            )?;
            swiglu(&mut swiglu_buf, &gate, &up);
            matvec_tensor(
                &mut xb2,
                &st,
                &format!("model.layers.{layer}.mlp.down_proj.weight"),
                &swiglu_buf,
            )?;
            for i in 0..hidden {
                x[i] += xb2[i];
            }
        }

        if compute_logits {
            read_vector_f32(&st, "model.norm.weight", &mut norm_w)?;
            rmsnorm(&mut xb, &x, &norm_w, cfg.rms_norm_eps);
            matvec_tensor(&mut logits, &st, lm_head_name, &xb)?;
            return Ok(argmax(&logits));
        }
        Ok(0)
    };

    let t_start = Instant::now();
    // 1. Prefill prompt tokens.
    let last_prompt_idx = prompt_ids.len() - 1;
    let mut next_token = 0u32;
    for (pos, &tok) in prompt_ids.iter().enumerate() {
        next_token = forward_one(tok, pos, pos == last_prompt_idx)?;
    }

    // 2. Autoregressive decode loop (greedy argmax for deterministic, clean output).
    let mut generated = Vec::with_capacity(max_new_tokens);

    for step in 0..max_new_tokens {
        if eos_ids.contains(&next_token) {
            break;
        }
        generated.push(next_token);
        let pos = prompt_ids.len() + step;
        next_token = forward_one(next_token, pos, true)?;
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
