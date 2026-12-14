use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{MemoryError, ShardKey, ShardKind, MIN_ALIGNMENT_BYTES};

/// Target model family execution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArch {
    Moe,
    Dense,
}

/// Placement hint indicating the preferred memory tier for a shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierHint {
    Tier0PinnedVram,
    Tier1DynamicVram,
    Tier2PinnedRam,
    Tier3NvmeCold,
}

/// Weight storage / quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantFormat {
    Fp32,
    Fp16,
    Bf16,
    Fp8,
    W4a16,
    #[serde(rename = "q4_k_m")]
    Q4KM,
    #[serde(rename = "iq4_xs")]
    Iq4Xs,
}

/// Single shard descriptor inside `shard_index.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardEntry {
    pub id: String,
    pub layer_id: u16,
    pub expert_id: Option<u16>,
    pub kind: ShardKind,
    pub tier_hint: TierHint,
    pub file: String,
    pub tensor_names: Vec<String>,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub quant: QuantFormat,
    pub group_size: Option<u32>,
}

impl ShardEntry {
    /// Returns the compact lookup key for this shard.
    pub fn key(&self) -> ShardKey {
        ShardKey {
            layer_id: self.layer_id,
            expert_id: self.expert_id,
            kind: self.kind,
        }
    }
}

/// Root manifest describing a sharded `.safetensors` checkpoint (`shard_index.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardManifest {
    pub format_version: u32,
    pub model_name: String,
    pub arch: ModelArch,
    pub num_layers: u16,
    pub num_experts: u16,
    pub num_experts_per_tok: u16,
    pub alignment_bytes: u64,
    pub shards: Vec<ShardEntry>,
}

impl ShardManifest {
    /// Loads `shard_index.json` from disk and validates all structural, alignment, and range invariants.
    pub fn load_and_validate(path: &Path) -> Result<Self, MemoryError> {
        let raw = fs::read_to_string(path)?;
        let manifest: ShardManifest = serde_json::from_str(&raw)?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        manifest.validate(base_dir)?;
        Ok(manifest)
    }

    /// Validates manifest metadata, alignment, file bounds, duplicate keys, and range overlaps.
    pub fn validate(&self, base_dir: &Path) -> Result<(), MemoryError> {
        if self.format_version != 1 {
            return Err(MemoryError::InvalidManifest(format!(
                "unsupported format_version {}, expected 1",
                self.format_version
            )));
        }

        let min_align = MIN_ALIGNMENT_BYTES as u64;
        if self.alignment_bytes < min_align || !self.alignment_bytes.is_power_of_two() {
            return Err(MemoryError::InvalidManifest(format!(
                "alignment_bytes ({}) must be a power of two >= {}",
                self.alignment_bytes, min_align
            )));
        }

        if self.arch == ModelArch::Moe
            && (self.num_experts == 0
                || self.num_experts_per_tok == 0
                || self.num_experts_per_tok > self.num_experts)
        {
            return Err(MemoryError::InvalidManifest(format!(
                "invalid MoE parameters: num_experts={}, num_experts_per_tok={}",
                self.num_experts, self.num_experts_per_tok
            )));
        }

        if self.shards.is_empty() {
            return Err(MemoryError::InvalidManifest(
                "manifest contains zero shards".to_string(),
            ));
        }

        let mut seen_keys = HashSet::with_capacity(self.shards.len());
        let mut file_lengths: HashMap<&str, u64> = HashMap::new();
        let mut per_file_entries: HashMap<&str, Vec<&ShardEntry>> = HashMap::new();

        for entry in &self.shards {
            let key = entry.key();
            if !seen_keys.insert(key) {
                return Err(MemoryError::DuplicateShardKey(key));
            }

            if entry.byte_len == 0 {
                return Err(MemoryError::InvalidManifest(format!(
                    "shard '{}' has zero byte_len",
                    entry.id
                )));
            }

            if entry.byte_offset % self.alignment_bytes != 0 {
                return Err(MemoryError::AlignmentViolation {
                    shard_id: entry.id.clone(),
                    field: "byte_offset",
                    value: entry.byte_offset,
                    required: self.alignment_bytes,
                });
            }

            if entry.byte_len % self.alignment_bytes != 0 {
                return Err(MemoryError::AlignmentViolation {
                    shard_id: entry.id.clone(),
                    field: "byte_len",
                    value: entry.byte_len,
                    required: self.alignment_bytes,
                });
            }

            let file_len = match file_lengths.get(entry.file.as_str()) {
                Some(&len) => len,
                None => {
                    let full_path = base_dir.join(&entry.file);
                    let meta = fs::metadata(&full_path).map_err(|err| {
                        MemoryError::InvalidManifest(format!(
                            "failed to stat shard file '{}': {err}",
                            full_path.display()
                        ))
                    })?;
                    let len = meta.len();
                    file_lengths.insert(entry.file.as_str(), len);
                    len
                }
            };

            let end_offset = entry.byte_offset.checked_add(entry.byte_len).ok_or_else(|| {
                MemoryError::InvalidManifest(format!("shard '{}' byte range overflows u64", entry.id))
            })?;

            if end_offset > file_len {
                return Err(MemoryError::InvalidManifest(format!(
                    "shard '{}' range [{}..{}) exceeds file '{}' length ({})",
                    entry.id, entry.byte_offset, end_offset, entry.file, file_len
                )));
            }

            per_file_entries
                .entry(entry.file.as_str())
                .or_default()
                .push(entry);
        }

        for (file, mut entries) in per_file_entries {
            entries.sort_by_key(|e| e.byte_offset);
            for pair in entries.windows(2) {
                let prev = pair[0];
                let curr = pair[1];
                let prev_end = prev.byte_offset + prev.byte_len;
                if prev_end > curr.byte_offset {
                    return Err(MemoryError::OverlapDetected {
                        file: file.to_string(),
                        shard_a: prev.id.clone(),
                        shard_b: curr.id.clone(),
                    });
                }
            }
        }

        Ok(())
    }

    /// Returns the maximum shard payload length in bytes across all entries.
    pub fn max_shard_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.byte_len).max().unwrap_or(0)
    }
}
