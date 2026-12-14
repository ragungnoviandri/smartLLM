pub mod manifest;
pub mod pinned_pool;
pub mod sharder;
pub mod vram_cache;

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Minimum required alignment in bytes for Tensor Core compatibility and DMA transfers.
pub const MIN_ALIGNMENT_BYTES: usize = 128;

/// Functional category of a model weight shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardKind {
    Embedding,
    Attention,
    Router,
    Norm,
    SharedExpert,
    RoutedExpert,
    DenseLayer,
    LmHead,
}

impl ShardKind {
    fn short_tag(self) -> &'static str {
        match self {
            ShardKind::Embedding => "EMB",
            ShardKind::Attention => "ATTN",
            ShardKind::Router => "RTR",
            ShardKind::Norm => "NORM",
            ShardKind::SharedExpert => "SEXP",
            ShardKind::RoutedExpert => "EXP",
            ShardKind::DenseLayer => "DENSE",
            ShardKind::LmHead => "HEAD",
        }
    }
}

/// Compact allocation-free key identifying a shard in Tier 1/2/3 lookup maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShardKey {
    pub layer_id: u16,
    pub expert_id: Option<u16>,
    pub kind: ShardKind,
}

impl fmt::Display for ShardKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.expert_id {
            Some(eid) if self.kind == ShardKind::RoutedExpert => {
                write!(f, "L{:02}_E{:03}", self.layer_id, eid)
            }
            Some(eid) => {
                write!(
                    f,
                    "L{:02}_{}{:03}",
                    self.layer_id,
                    self.kind.short_tag(),
                    eid
                )
            }
            None => write!(f, "L{:02}_{}", self.layer_id, self.kind.short_tag()),
        }
    }
}

/// Errors produced by manifest validation, Tier 3 mmap loading, and Tier 2 slab management.
#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid manifest: {0}")]
    InvalidManifest(String),

    #[error(
        "alignment violation in shard '{shard_id}' ({field}={value}): must be a multiple of {required} bytes"
    )]
    AlignmentViolation {
        shard_id: String,
        field: &'static str,
        value: u64,
        required: u64,
    },

    #[error("overlapping byte ranges in file '{file}' between shards '{shard_a}' and '{shard_b}'")]
    OverlapDetected {
        file: String,
        shard_a: String,
        shard_b: String,
    },

    #[error("duplicate shard key: {0}")]
    DuplicateShardKey(ShardKey),

    #[error("shard not found: {0}")]
    ShardNotFound(ShardKey),

    #[error("shard '{shard_id}' ({byte_len} bytes) exceeds Tier 2 slot size ({slot_size} bytes)")]
    ShardTooLarge {
        shard_id: String,
        byte_len: usize,
        slot_size: usize,
    },

    #[error("invalid pinned pool configuration: {0}")]
    InvalidPoolConfig(String),

    #[error("all Tier 2 pinned pool slots are currently pinned in-flight")]
    AllSlotsPinned,

    #[error("safetensors parse error: {0}")]
    Safetensors(String),
}
