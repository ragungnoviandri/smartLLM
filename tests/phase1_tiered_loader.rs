#[cfg(feature = "gui")]
use std::fs;
#[cfg(feature = "gui")]
use std::path::Path;
use std::sync::Arc;

use smart_llm::memory::manifest::{ModelArch, ShardManifest};
use smart_llm::memory::pinned_pool::{PinnedPool, PinnedPoolConfig};
use smart_llm::memory::sharder::{generate_dummy_moe_shards, Tier3ShardStore};
use smart_llm::memory::{MemoryError, ShardKey, ShardKind, MIN_ALIGNMENT_BYTES};
use smart_llm::metrics::MetricsCollector;
use tempfile::TempDir;

fn setup_dummy_dir(layers: u16, experts: u16, tensor_bytes: usize) -> (TempDir, std::path::PathBuf) {
    let dir = TempDir::new().expect("create temp dir");
    let manifest_path =
        generate_dummy_moe_shards(dir.path(), layers, experts, 2, tensor_bytes)
            .expect("generate dummy MoE shards");
    (dir, manifest_path)
}

#[test]
fn test_manifest_validation_rejects_bad_alignment_and_overlap() {
    let (_dir, manifest_path) = setup_dummy_dir(2, 5, 1024);
    let base_dir = manifest_path.parent().unwrap();
    let valid = ShardManifest::load_and_validate(&manifest_path).expect("valid manifest");
    assert_eq!(valid.arch, ModelArch::Moe);
    assert_eq!(valid.alignment_bytes, MIN_ALIGNMENT_BYTES as u64);

    // 1. Unaligned byte_offset
    let mut bad_offset = valid.clone();
    bad_offset.shards[0].byte_offset += 16;
    bad_offset.shards[0].byte_len -= 128; // keep inside file
    let err = bad_offset.validate(base_dir).unwrap_err();
    assert!(matches!(
        err,
        MemoryError::AlignmentViolation {
            field: "byte_offset",
            ..
        }
    ));

    // 2. Unaligned byte_len
    let mut bad_len = valid.clone();
    bad_len.shards[0].byte_len -= 32;
    let err = bad_len.validate(base_dir).unwrap_err();
    assert!(matches!(
        err,
        MemoryError::AlignmentViolation {
            field: "byte_len",
            ..
        }
    ));

    // 3. Overlapping byte ranges in the same file
    let mut overlap = valid.clone();
    overlap.shards[1].byte_offset = overlap.shards[0].byte_offset;
    let err = overlap.validate(base_dir).unwrap_err();
    assert!(matches!(err, MemoryError::OverlapDetected { .. }));

    // 4. Duplicate ShardKey
    let mut dup = valid.clone();
    let cloned = dup.shards[0].clone();
    dup.shards.push(cloned);
    let err = dup.validate(base_dir).unwrap_err();
    assert!(matches!(err, MemoryError::DuplicateShardKey(_)));
}

#[test]
fn test_tier3_lazy_mmap_and_safetensors_compat() {
    let (_dir, manifest_path) = setup_dummy_dir(2, 5, 1024);
    let metrics = Arc::new(MetricsCollector::new());
    let store = Tier3ShardStore::open(&manifest_path, Arc::clone(&metrics)).expect("open store");

    // Strictly lazy: zero files mapped before first shard access.
    assert_eq!(store.mapped_file_count(), 0);
    assert_eq!(store.total_referenced_files(), 4);

    // Access layer 0 expert 2 -> maps only layer_00_experts.safetensors.
    let key = ShardKey {
        layer_id: 0,
        expert_id: Some(2),
        kind: ShardKind::RoutedExpert,
    };
    let slice = store.get_shard(key).expect("read shard from Tier 3");
    assert_eq!(store.mapped_file_count(), 1);
    assert_eq!(slice.len(), 1024);

    // Verify deterministic payload pattern generated for layer 0, expert 2.
    let base_seed = 0u8.wrapping_mul(37) ^ 2u8.wrapping_mul(13);
    assert_eq!(slice[0], base_seed);
    assert_eq!(slice[17], base_seed.wrapping_add(17));

    // Verify backing file parses cleanly with the official `safetensors` crate.
    let tensor_names = store
        .verify_safetensors_file("layer_00_experts.safetensors")
        .expect("parse safetensors");
    assert_eq!(tensor_names.len(), 5);
    assert!(tensor_names
        .iter()
        .any(|n| n == "model.layers.0.mlp.experts.2.weight"));

    // Explicit page-cache release hook works across platforms without error.
    store.advise_dontneed(key).expect("advise_dontneed");

    let snap = metrics.snapshot();
    assert_eq!(snap.tier3_reads, 1);
    assert_eq!(snap.tier3_bytes_read, 1024);
}

#[test]
fn test_tier2_pinned_pool_alignment_lfu_decay_and_eviction() {
    let (_dir, manifest_path) = setup_dummy_dir(2, 5, 1024);
    let metrics = Arc::new(MetricsCollector::new());
    let store = Tier3ShardStore::open(&manifest_path, Arc::clone(&metrics)).expect("open store");

    let pool = PinnedPool::new(
        PinnedPoolConfig {
            num_slots: 4,
            slot_size_bytes: 1024,
            decay_gamma: 0.92,
        },
        Arc::clone(&metrics),
    )
    .expect("create pool");

    // Every pre-allocated slot pointer must be 128-byte aligned.
    for slot_idx in 0..pool.num_slots() {
        let addr = pool.slot_ptr(slot_idx) as usize;
        assert_eq!(addr % MIN_ALIGNMENT_BYTES, 0);
    }

    let hot_a = ShardKey {
        layer_id: 0,
        expert_id: Some(0),
        kind: ShardKind::RoutedExpert,
    };
    let hot_b = ShardKey {
        layer_id: 0,
        expert_id: Some(1),
        kind: ShardKind::RoutedExpert,
    };

    // Build high frequency on hot_a and hot_b.
    for _ in 0..6 {
        drop(pool.get_or_load(hot_a, &store).unwrap());
        drop(pool.get_or_load(hot_b, &store).unwrap());
    }

    // Stream 8 colder shards across the 4-slot pool; hot_a and hot_b must survive eviction!
    for layer in 0..2u16 {
        for eid in 2..5u16 {
            let cold = ShardKey {
                layer_id: layer,
                expert_id: Some(eid),
                kind: ShardKind::RoutedExpert,
            };
            let g = pool.get_or_load(cold, &store).unwrap();
            assert_eq!((g.as_ptr() as usize) % MIN_ALIGNMENT_BYTES, 0);
            drop(g);
        }
    }
    let attn0 = ShardKey {
        layer_id: 0,
        expert_id: None,
        kind: ShardKind::Attention,
    };
    let attn1 = ShardKey {
        layer_id: 1,
        expert_id: None,
        kind: ShardKind::Attention,
    };
    drop(pool.get_or_load(attn0, &store).unwrap());
    drop(pool.get_or_load(attn1, &store).unwrap());

    assert!(pool.contains(hot_a), "hot_a should remain resident in Tier 2");
    assert!(pool.contains(hot_b), "hot_b should remain resident in Tier 2");

    // Verify exponential decay allows a new topic (4 new experts hammered repeatedly) to
    // overtake stale hot_a and hot_b after enough steps.
    let new_topic = [
        ShardKey {
            layer_id: 1,
            expert_id: Some(0),
            kind: ShardKind::RoutedExpert,
        },
        ShardKey {
            layer_id: 1,
            expert_id: Some(1),
            kind: ShardKind::RoutedExpert,
        },
        ShardKey {
            layer_id: 1,
            expert_id: Some(2),
            kind: ShardKind::RoutedExpert,
        },
        ShardKey {
            layer_id: 1,
            expert_id: Some(3),
            kind: ShardKind::RoutedExpert,
        },
    ];

    for _ in 0..12 {
        for &k in &new_topic {
            drop(pool.get_or_load(k, &store).unwrap());
        }
    }

    for &k in &new_topic {
        assert!(
            pool.contains(k),
            "new topic shard {k} should replace decayed stale shards"
        );
    }
    assert!(!pool.contains(hot_a));
    assert!(!pool.contains(hot_b));

    let snap = metrics.snapshot();
    assert!(snap.tier2_hits > 0);
    assert!(snap.tier2_misses > 0);
    assert!(snap.tier2_evictions >= 6);
    assert_eq!(snap.tier2_bytes_copied, snap.tier2_misses * 1024);
}

#[test]
fn test_tier2_pin_guard_prevents_eviction_of_in_use_slot() {
    let (_dir, manifest_path) = setup_dummy_dir(1, 5, 1024);
    let metrics = Arc::new(MetricsCollector::new());
    let store = Tier3ShardStore::open(&manifest_path, Arc::clone(&metrics)).expect("open store");
    let pool = PinnedPool::new(
        PinnedPoolConfig {
            num_slots: 4,
            slot_size_bytes: 1024,
            decay_gamma: 0.95,
        },
        Arc::clone(&metrics),
    )
    .expect("create pool");

    let mut guards = Vec::new();
    for eid in 0..4u16 {
        let key = ShardKey {
            layer_id: 0,
            expert_id: Some(eid),
            kind: ShardKind::RoutedExpert,
        };
        guards.push(pool.get_or_load(key, &store).expect("load pinned slot"));
    }
    assert_eq!(pool.occupied_slots(), 4);

    // Loading a 5th shard while all 4 slots are pinned must fail safely without corrupting memory.
    let fifth = ShardKey {
        layer_id: 0,
        expert_id: Some(4),
        kind: ShardKind::RoutedExpert,
    };
    let err = pool.get_or_load(fifth, &store).err().expect("must fail while all slots pinned");
    assert!(matches!(err, MemoryError::AllSlotsPinned));

    // Drop one guard -> slot becomes evictable and 5th shard succeeds immediately.
    let freed_slot = guards[0].slot_idx();
    drop(guards.remove(0));

    let g5 = pool.get_or_load(fifth, &store).expect("succeeds after unpin");
    assert_eq!(g5.slot_idx(), freed_slot);
    assert_eq!(g5.len(), 1024);
}

#[cfg(feature = "gui")]
#[test]
fn test_export_workspace_ico_asset() {
    let ico_path = Path::new("assets/smartllm.ico");
    smart_llm::gui::icon::write_ico_file(ico_path).expect("write smartllm.ico");
    let bytes = fs::read(ico_path).expect("read smartllm.ico");
    assert!(bytes.len() > 22);
    assert_eq!(&bytes[0..6], &[0, 0, 1, 0, 1, 0]);
}

#[test]
fn test_regenerate_dummy_after_dropping_store() {
    let dir = TempDir::new().expect("create temp dir");
    let metrics = Arc::new(MetricsCollector::new());

    let manifest_path =
        generate_dummy_moe_shards(dir.path(), 2, 4, 2, 1024).expect("first dummy generate");
    let store = Tier3ShardStore::open(&manifest_path, Arc::clone(&metrics)).expect("open first");
    let key = ShardKey {
        layer_id: 0,
        expert_id: Some(0),
        kind: ShardKind::RoutedExpert,
    };
    let _slice = store.get_shard(key).expect("map file before regenerate");
    assert_eq!(store.mapped_file_count(), 1);

    // Drop slice & store so Windows unmaps all `.safetensors` sections prior to overwrite.
    drop(_slice);
    drop(store);

    let manifest_path_2 =
        generate_dummy_moe_shards(dir.path(), 2, 4, 2, 1024).expect("regenerate dummy shards");
    let store_2 =
        Tier3ShardStore::open(&manifest_path_2, Arc::clone(&metrics)).expect("reopen after regen");
    let slice_2 = store_2.get_shard(key).expect("read regenerated shard");
    assert_eq!(slice_2.len(), 1024);
}
