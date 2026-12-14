use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dashmap::DashMap;
use memmap2::Mmap;
use safetensors::SafeTensors;

use crate::metrics::MetricsCollector;

use super::manifest::{ModelArch, QuantFormat, ShardEntry, ShardManifest, TierHint};
use super::{MemoryError, ShardKey, ShardKind, MIN_ALIGNMENT_BYTES};

/// Zero-copy read-only byte slice backed by a lazy memory-mapped `.safetensors` file.
#[derive(Debug, Clone)]
pub struct ShardSlice {
    mmap: Arc<Mmap>,
    offset: usize,
    len: usize,
    entry: ShardEntry,
}

impl ShardSlice {
    /// Returns the manifest entry metadata associated with this slice.
    pub fn entry(&self) -> &ShardEntry {
        &self.entry
    }
}

impl Deref for ShardSlice {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.mmap[self.offset..self.offset + self.len]
    }
}

impl AsRef<[u8]> for ShardSlice {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

/// Tier 3 NVMe storage manager that lazily memory-maps `.safetensors` files on demand.
pub struct Tier3ShardStore {
    base_dir: PathBuf,
    manifest: ShardManifest,
    key_to_idx: HashMap<ShardKey, usize>,
    mmaps: DashMap<String, Arc<Mmap>>,
    metrics: Arc<MetricsCollector>,
    referenced_file_count: usize,
}

impl Tier3ShardStore {
    /// Opens and validates `shard_index.json` without mapping any weight files yet.
    pub fn open(manifest_path: &Path, metrics: Arc<MetricsCollector>) -> Result<Self, MemoryError> {
        let manifest = ShardManifest::load_and_validate(manifest_path)?;
        let base_dir = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let mut key_to_idx = HashMap::with_capacity(manifest.shards.len());
        let mut unique_files = HashSet::new();
        for (idx, shard) in manifest.shards.iter().enumerate() {
            key_to_idx.insert(shard.key(), idx);
            unique_files.insert(shard.file.as_str());
        }

        let referenced_file_count = unique_files.len();

        Ok(Self {
            base_dir,
            manifest,
            key_to_idx,
            mmaps: DashMap::new(),
            metrics,
            referenced_file_count,
        })
    }

    fn get_or_map_file(&self, file_name: &str) -> Result<Arc<Mmap>, MemoryError> {
        if let Some(existing) = self.mmaps.get(file_name) {
            return Ok(Arc::clone(existing.value()));
        }

        let full_path = self.base_dir.join(file_name);
        let file = File::open(&full_path)?;
        // SAFETY: The shard files are immutable read-only checkpoints during inference;
        // manifest validation ensures offsets remain within file bounds.
        let mmap = unsafe { Mmap::map(&file)? };
        let arc_mmap = Arc::new(mmap);

        // If another thread raced to map the same file, return the canonical entry.
        let entry = self
            .mmaps
            .entry(file_name.to_string())
            .or_insert_with(|| Arc::clone(&arc_mmap));
        Ok(Arc::clone(entry.value()))
    }

    /// Returns a zero-copy `ShardSlice` from Tier 3 NVMe, lazily mapping the backing file if needed.
    pub fn get_shard(&self, key: ShardKey) -> Result<ShardSlice, MemoryError> {
        let &idx = self
            .key_to_idx
            .get(&key)
            .ok_or(MemoryError::ShardNotFound(key))?;
        let entry = &self.manifest.shards[idx];
        let mmap = self.get_or_map_file(&entry.file)?;

        let offset = usize::try_from(entry.byte_offset).map_err(|_| {
            MemoryError::InvalidManifest(format!("offset overflow for shard '{}'", entry.id))
        })?;
        let len = usize::try_from(entry.byte_len).map_err(|_| {
            MemoryError::InvalidManifest(format!("length overflow for shard '{}'", entry.id))
        })?;

        if offset.checked_add(len).is_none_or(|end| end > mmap.len()) {
            return Err(MemoryError::InvalidManifest(format!(
                "mapped bounds check failed for shard '{}'",
                entry.id
            )));
        }

        self.metrics.record_tier3_read(entry.byte_len);

        Ok(ShardSlice {
            mmap,
            offset,
            len,
            entry: entry.clone(),
        })
    }

    /// Parses the backing `.safetensors` header via the `safetensors` crate and returns tensor names.
    pub fn verify_safetensors_file(&self, file_name: &str) -> Result<Vec<String>, MemoryError> {
        let mmap = self.get_or_map_file(file_name)?;
        let st = SafeTensors::deserialize(&mmap[..])
            .map_err(|e| MemoryError::Safetensors(format!("{file_name}: {e}")))?;
        Ok(st.names().into_iter().cloned().collect())
    }

    /// Advises the OS to release clean page-cache pages for a cold shard after Tier 2 copy.
    pub fn advise_dontneed(&self, key: ShardKey) -> Result<(), MemoryError> {
        let &idx = self
            .key_to_idx
            .get(&key)
            .ok_or(MemoryError::ShardNotFound(key))?;
        let entry = &self.manifest.shards[idx];
        let Some(mmap) = self.mmaps.get(&entry.file) else {
            return Ok(());
        };

        #[cfg(unix)]
        {
            let offset = usize::try_from(entry.byte_offset).unwrap_or(0);
            let len = usize::try_from(entry.byte_len).unwrap_or(0);
            mmap.advise_range(memmap2::Advice::DontNeed, offset, len)?;
        }

        #[cfg(not(unix))]
        {
            // Windows mmap page-cache management relies on working-set limits or unbuffered I/O;
            // kept as an explicit no-op hook here to avoid panicking across platforms.
            let _ = &mmap;
        }

        Ok(())
    }

    pub fn manifest(&self) -> &ShardManifest {
        &self.manifest
    }

    pub fn mapped_file_count(&self) -> usize {
        self.mmaps.len()
    }

    pub fn total_referenced_files(&self) -> usize {
        self.referenced_file_count
    }

    pub fn shard_entry(&self, key: ShardKey) -> Option<&ShardEntry> {
        self.key_to_idx
            .get(&key)
            .map(|&idx| &self.manifest.shards[idx])
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }
}

/// Writes a valid HuggingFace `.safetensors` file where the data start and every tensor payload
/// are aligned to `alignment` bytes (minimum 128). Returns `(absolute_byte_offset, byte_len)` per tensor.
pub fn write_aligned_safetensors(
    out_path: &Path,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    alignment: usize,
) -> Result<HashMap<String, (u64, u64)>, MemoryError> {
    if alignment < MIN_ALIGNMENT_BYTES || !alignment.is_power_of_two() {
        return Err(MemoryError::InvalidManifest(format!(
            "alignment ({alignment}) must be a power of two >= {MIN_ALIGNMENT_BYTES}"
        )));
    }

    let mut cursor = 0usize;
    let mut header_map = serde_json::Map::new();
    let mut relative_ranges = Vec::with_capacity(tensors.len());

    for (name, dtype, shape, payload) in tensors {
        if payload.is_empty() || payload.len() % alignment != 0 {
            return Err(MemoryError::AlignmentViolation {
                shard_id: (*name).to_string(),
                field: "byte_len",
                value: payload.len() as u64,
                required: alignment as u64,
            });
        }
        let start = cursor;
        let end = cursor + payload.len();
        cursor = end;

        let mut meta = serde_json::Map::new();
        meta.insert("dtype".to_string(), serde_json::json!(dtype));
        meta.insert("shape".to_string(), serde_json::json!(shape));
        meta.insert("data_offsets".to_string(), serde_json::json!([start, end]));
        header_map.insert((*name).to_string(), serde_json::Value::Object(meta));
        relative_ranges.push(((*name).to_string(), start, payload.len()));
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    // Pad JSON header with trailing ASCII spaces so `8 + header_len` lands on an alignment boundary.
    let unpadded_data_start = 8 + header_bytes.len();
    let rem = unpadded_data_start % alignment;
    if rem != 0 {
        let pad = alignment - rem;
        header_bytes.resize(header_bytes.len() + pad, b' ');
    }
    let data_start = 8 + header_bytes.len();
    debug_assert_eq!(data_start % alignment, 0);

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = File::create(out_path)?;
    let header_len_u64 = header_bytes.len() as u64;
    file.write_all(&header_len_u64.to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for (_, _, _, payload) in tensors {
        file.write_all(payload)?;
    }
    file.flush()?;

    let mut abs_ranges = HashMap::with_capacity(relative_ranges.len());
    for (name, rel_start, len) in relative_ranges {
        abs_ranges.insert(name, ((data_start + rel_start) as u64, len as u64));
    }
    Ok(abs_ranges)
}

/// Generates a deterministic, 128-byte aligned synthetic Mini-MoE checkpoint (`shard_index.json` +
/// `.safetensors`) for fast offline testing and GUI/CLI verification without downloading large models.
pub fn generate_dummy_moe_shards(
    out_dir: &Path,
    num_layers: u16,
    num_experts: u16,
    experts_per_tok: u16,
    tensor_bytes: usize,
) -> Result<PathBuf, MemoryError> {
    if tensor_bytes < MIN_ALIGNMENT_BYTES || tensor_bytes % MIN_ALIGNMENT_BYTES != 0 {
        return Err(MemoryError::InvalidManifest(format!(
            "tensor_bytes ({tensor_bytes}) must be a non-zero multiple of {MIN_ALIGNMENT_BYTES}"
        )));
    }
    if num_layers == 0 || num_experts == 0 || experts_per_tok == 0 || experts_per_tok > num_experts
    {
        return Err(MemoryError::InvalidManifest(
            "invalid dummy MoE dimensions".to_string(),
        ));
    }

    fs::create_dir_all(out_dir)?;
    let mut shards = Vec::new();
    let num_elems = tensor_bytes / 2; // F16-sized elements (2 bytes each)

    for layer in 0..num_layers {
        // Tier 0 file: Attention + Router for this layer.
        let attn_file = format!("layer_{layer:02}_attn.safetensors");
        let attn_tensor_name = format!("model.layers.{layer}.self_attn.qkv_proj.weight");
        let router_tensor_name = format!("model.layers.{layer}.mlp.gate.weight");

        let attn_payload = vec![((layer as u8).wrapping_mul(17)).wrapping_add(1); tensor_bytes];
        let router_payload = vec![((layer as u8).wrapping_mul(31)).wrapping_add(3); tensor_bytes];

        let attn_ranges = write_aligned_safetensors(
            &out_dir.join(&attn_file),
            &[
                (
                    attn_tensor_name.as_str(),
                    "F16",
                    vec![1, num_elems],
                    attn_payload,
                ),
                (
                    router_tensor_name.as_str(),
                    "F16",
                    vec![1, num_elems],
                    router_payload,
                ),
            ],
            MIN_ALIGNMENT_BYTES,
        )?;

        let (attn_off, attn_len) = attn_ranges[&attn_tensor_name];
        shards.push(ShardEntry {
            id: format!("L{layer:02}_ATTN"),
            layer_id: layer,
            expert_id: None,
            kind: ShardKind::Attention,
            tier_hint: TierHint::Tier0PinnedVram,
            file: attn_file.clone(),
            tensor_names: vec![attn_tensor_name],
            byte_offset: attn_off,
            byte_len: attn_len,
            quant: QuantFormat::Fp16,
            group_size: None,
        });

        let (rtr_off, rtr_len) = attn_ranges[&router_tensor_name];
        shards.push(ShardEntry {
            id: format!("L{layer:02}_RTR"),
            layer_id: layer,
            expert_id: None,
            kind: ShardKind::Router,
            tier_hint: TierHint::Tier0PinnedVram,
            file: attn_file,
            tensor_names: vec![router_tensor_name],
            byte_offset: rtr_off,
            byte_len: rtr_len,
            quant: QuantFormat::Fp16,
            group_size: None,
        });

        // Tier 1 file: Routed Experts for this layer.
        let exp_file = format!("layer_{layer:02}_experts.safetensors");
        let mut exp_tensors_owned: Vec<(String, Vec<u8>)> = Vec::with_capacity(num_experts as usize);
        for eid in 0..num_experts {
            let tname = format!("model.layers.{layer}.mlp.experts.{eid}.weight");
            let mut payload = Vec::with_capacity(tensor_bytes);
            let base_seed = ((layer as u8).wrapping_mul(37)) ^ ((eid as u8).wrapping_mul(13));
            for i in 0..tensor_bytes {
                payload.push(base_seed.wrapping_add((i & 0xFF) as u8));
            }
            exp_tensors_owned.push((tname, payload));
        }

        let exp_tensor_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = exp_tensors_owned
            .iter()
            .map(|(name, data)| (name.as_str(), "U8", vec![1, data.len()], data.clone()))
            .collect();

        let exp_ranges = write_aligned_safetensors(
            &out_dir.join(&exp_file),
            &exp_tensor_refs,
            MIN_ALIGNMENT_BYTES,
        )?;

        for eid in 0..num_experts {
            let tname = format!("model.layers.{layer}.mlp.experts.{eid}.weight");
            let (off, len) = exp_ranges[&tname];
            shards.push(ShardEntry {
                id: format!("L{layer:02}_E{eid:03}"),
                layer_id: layer,
                expert_id: Some(eid),
                kind: ShardKind::RoutedExpert,
                tier_hint: TierHint::Tier1DynamicVram,
                file: exp_file.clone(),
                tensor_names: vec![tname],
                byte_offset: off,
                byte_len: len,
                quant: QuantFormat::W4a16,
                group_size: Some(128),
            });
        }
    }

    let manifest = ShardManifest {
        format_version: 1,
        model_name: "dummy-mini-moe".to_string(),
        arch: ModelArch::Moe,
        num_layers,
        num_experts,
        num_experts_per_tok: experts_per_tok,
        alignment_bytes: MIN_ALIGNMENT_BYTES as u64,
        shards,
    };

    let manifest_path = out_dir.join("shard_index.json");
    let json = serde_json::to_string_pretty(&manifest)?;
    fs::write(&manifest_path, json)?;
    Ok(manifest_path)
}
