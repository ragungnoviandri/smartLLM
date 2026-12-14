use std::sync::Arc;

use smart_llm::memory::pinned_pool::{PinnedPool, PinnedPoolConfig};
use smart_llm::memory::sharder::{generate_dummy_moe_shards, Tier3ShardStore};
use smart_llm::memory::vram_cache::{ExecutionPhase, VramCache, VramCacheConfig, VramLookup};
use smart_llm::memory::{MemoryError, ShardKey, ShardKind, MIN_ALIGNMENT_BYTES};
use smart_llm::metrics::MetricsCollector;
use tempfile::TempDir;

fn setup_dummy(layers: u16, experts: u16, tensor_bytes: usize) -> (TempDir, Tier3ShardStore, PinnedPool, Arc<MetricsCollector>) {
    let dir = TempDir::new().expect("create temp dir");
    let manifest_path =
        generate_dummy_moe_shards(dir.path(), layers, experts, 2, tensor_bytes)
            .expect("generate dummy MoE");
    let metrics = Arc::new(MetricsCollector::new());
    let store = Tier3ShardStore::open(&manifest_path, Arc::clone(&metrics)).expect("open store");
    let tier2 = PinnedPool::new(
        PinnedPoolConfig {
            num_slots: 8,
            slot_size_bytes: tensor_bytes,
            decay_gamma: 0.95,
        },
        Arc::clone(&metrics),
    )
    .expect("create tier2");
    (dir, store, tier2, metrics)
}

#[test]
fn test_fase2_tier0_permanent_pin_never_evicted() {
    let (_dir, store, tier2, metrics) = setup_dummy(2, 6, 1024);
    let vram = VramCache::new(
        VramCacheConfig {
            tier0_budget_bytes: 8 * 1024,
            tier1_num_slots: 4,
            tier1_slot_size_bytes: 1024,
            decay_gamma: 0.92,
            admission_min_hits: 1,
        },
        Arc::clone(&metrics),
    )
    .expect("create vram cache");

    let attn0 = ShardKey {
        layer_id: 0,
        expert_id: None,
        kind: ShardKind::Attention,
    };
    let rtr0 = ShardKey {
        layer_id: 0,
        expert_id: None,
        kind: ShardKind::Router,
    };
    let ptr_attn = vram.pin_tier0_shard(attn0, &store).expect("pin attn0");
    let ptr_rtr = vram.pin_tier0_shard(rtr0, &store).expect("pin rtr0");
    assert_eq!((ptr_attn as usize) % MIN_ALIGNMENT_BYTES, 0);
    assert_eq!((ptr_rtr as usize) % MIN_ALIGNMENT_BYTES, 0);

    // Swap 12 routed experts across 4 Tier 1 slots; Tier 0 shards must remain resident.
    for layer in 0..2u16 {
        for eid in 0..6u16 {
            let key = ShardKey {
                layer_id: layer,
                expert_id: Some(eid),
                kind: ShardKind::RoutedExpert,
            };
            let res = vram
                .access_shard(key, ExecutionPhase::Prefill, &tier2, &store)
                .expect("promote expert");
            assert!(matches!(res, VramLookup::PromotedToTier1 { .. }));
        }
    }

    assert!(vram.contains_tier0(attn0));
    assert!(vram.contains_tier0(rtr0));
    let hit = vram
        .access_shard(attn0, ExecutionPhase::DecodeSingleToken, &tier2, &store)
        .expect("tier0 hit");
    assert!(matches!(hit, VramLookup::Tier0Hit { .. }));
}

#[test]
fn test_fase2_admission_guard_blocks_one_hit_wonder_in_decode() {
    let (_dir, store, tier2, metrics) = setup_dummy(2, 6, 1024);
    let vram = VramCache::new(
        VramCacheConfig {
            tier0_budget_bytes: 4 * 1024,
            tier1_num_slots: 4,
            tier1_slot_size_bytes: 1024,
            decay_gamma: 0.95,
            admission_min_hits: 2,
        },
        Arc::clone(&metrics),
    )
    .expect("create vram cache");

    // Warm 4 hot experts via Prefill (always admitted).
    let hot_keys: Vec<ShardKey> = (0..4u16)
        .map(|eid| ShardKey {
            layer_id: 0,
            expert_id: Some(eid),
            kind: ShardKind::RoutedExpert,
        })
        .collect();
    for &k in &hot_keys {
        let res = vram
            .access_shard(k, ExecutionPhase::Prefill, &tier2, &store)
            .expect("warm hot");
        assert!(matches!(res, VramLookup::PromotedToTier1 { .. }));
    }
    assert_eq!(vram.tier1_evictions(), 0);

    // Access 6 cold experts ONCE each in DecodeSingleToken -> all rejected to CPU Cold-Miss!
    for eid in 0..6u16 {
        let cold = ShardKey {
            layer_id: 1,
            expert_id: Some(eid),
            kind: ShardKind::RoutedExpert,
        };
        let res = vram
            .access_shard(cold, ExecutionPhase::DecodeSingleToken, &tier2, &store)
            .expect("cold miss");
        assert!(matches!(
            res,
            VramLookup::CpuColdMiss {
                observed_hits: 1,
                ..
            }
        ));
    }

    // Zero evictions and all 4 hot experts survived!
    assert_eq!(vram.tier1_evictions(), 0);
    for &k in &hot_keys {
        assert!(vram.contains_tier1(k));
    }

    // Accessing a cold expert a 2nd time passes admission and promotes it to Tier 1.
    let promoted_cold = ShardKey {
        layer_id: 1,
        expert_id: Some(0),
        kind: ShardKind::RoutedExpert,
    };
    let res = vram
        .access_shard(
            promoted_cold,
            ExecutionPhase::DecodeSingleToken,
            &tier2,
            &store,
        )
        .expect("second hit promotes");
    assert!(matches!(res, VramLookup::PromotedToTier1 { .. }));
    assert!(vram.contains_tier1(promoted_cold));
    assert_eq!(vram.tier1_evictions(), 1);
}

#[test]
fn test_fase2_safe_eviction_guard_respects_inflight_compute_event() {
    let (_dir, store, tier2, metrics) = setup_dummy(1, 6, 1024);
    let vram = VramCache::new(
        VramCacheConfig {
            tier0_budget_bytes: 4 * 1024,
            tier1_num_slots: 4,
            tier1_slot_size_bytes: 1024,
            decay_gamma: 0.95,
            admission_min_hits: 1,
        },
        Arc::clone(&metrics),
    )
    .expect("create vram cache");

    let mut events = Vec::new();
    for eid in 0..4u16 {
        let key = ShardKey {
            layer_id: 0,
            expert_id: Some(eid),
            kind: ShardKind::RoutedExpert,
        };
        match vram
            .access_shard(key, ExecutionPhase::Prefill, &tier2, &store)
            .expect("load slot")
        {
            VramLookup::PromotedToTier1 { compute_done, .. } => {
                compute_done.mock_set_in_flight(true);
                events.push(compute_done);
            }
            _ => panic!("expected PromotedToTier1"),
        }
    }

    // All 4 slots are in-flight -> promoting a 5th shard MUST fail safely with AllSlotsPinned!
    let fifth = ShardKey {
        layer_id: 0,
        expert_id: Some(4),
        kind: ShardKind::RoutedExpert,
    };
    let err = vram
        .access_shard(fifth, ExecutionPhase::Prefill, &tier2, &store)
        .unwrap_err();
    assert!(matches!(err, MemoryError::AllSlotsPinned));

    // Mark slot 2 complete -> eviction immediately chooses slot 2!
    events[2].mock_set_in_flight(false);
    let res = vram
        .access_shard(fifth, ExecutionPhase::Prefill, &tier2, &store)
        .expect("succeeds once slot 2 completes");
    match res {
        VramLookup::PromotedToTier1 { slot_idx, .. } => assert_eq!(slot_idx, 2),
        _ => panic!("expected PromotedToTier1 into slot 2"),
    }
}

#[test]
fn test_fase2_swap_10_shards_and_verify_gemm_accuracy() {
    let (_dir, store, tier2, metrics) = setup_dummy(2, 5, 1024);
    let vram = VramCache::new(
        VramCacheConfig {
            tier0_budget_bytes: 4 * 1024,
            tier1_num_slots: 4,
            tier1_slot_size_bytes: 1024,
            decay_gamma: 0.95,
            admission_min_hits: 1,
        },
        Arc::clone(&metrics),
    )
    .expect("create vram cache");

    // Verify all 4 Tier 1 slot pointers are 128-byte aligned.
    for slot_idx in 0..vram.tier1_num_slots() {
        assert_eq!(
            (vram.tier1_slot_ptr(slot_idx) as usize) % MIN_ALIGNMENT_BYTES,
            0
        );
    }

    // Swap 10 distinct shards across 4 slots without leaks or errors.
    for layer in 0..2u16 {
        for eid in 0..5u16 {
            let key = ShardKey {
                layer_id: layer,
                expert_id: Some(eid),
                kind: ShardKind::RoutedExpert,
            };
            let res = vram
                .access_shard(key, ExecutionPhase::Prefill, &tier2, &store)
                .expect("swap shard");
            assert!(matches!(res, VramLookup::PromotedToTier1 { .. }));
        }
    }
    assert_eq!(vram.tier1_evictions(), 6);

    // Verify reference GEMM C[2x2] = A[2x3] * B[3x2] through GpuBackend FFI.
    let a: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: [f32; 6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c: [f32; 4] = [0.0; 4];

    unsafe {
        vram.backend()
            .gemm_f32(
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                2,
                2,
                3,
                vram.compute_stream(),
            )
            .expect("gemm_f32");
    }

    // Expected: [1*7+2*9+3*11, 1*8+2*10+3*12; 4*7+5*9+6*11, 4*8+5*10+6*12] = [58, 64, 139, 154]
    assert!((c[0] - 58.0).abs() < 1e-5);
    assert!((c[1] - 64.0).abs() < 1e-5);
    assert!((c[2] - 139.0).abs() < 1e-5);
    assert!((c[3] - 154.0).abs() < 1e-5);
}
