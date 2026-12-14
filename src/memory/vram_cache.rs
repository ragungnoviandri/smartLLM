use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::engine::ffi::{EventHandle, EventStatus, GpuBackend, StreamHandle, VramBuffer};
use crate::memory::pinned_pool::PinnedPool;
use crate::memory::sharder::Tier3ShardStore;
use crate::memory::{MemoryError, ShardKey, MIN_ALIGNMENT_BYTES};
use crate::metrics::MetricsCollector;

/// Execution phase controlling cache admission policy (Guardrail #5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionPhase {
    /// Memory-bandwidth-bound single-token decode: enforce admission guard to prevent cache pollution.
    DecodeSingleToken,
    /// Compute-bound multi-token prefill: PCIe transfer is amortized across many tokens -> always admit.
    Prefill,
    /// Multi-token speculative verification: PCIe transfer is amortized across 3–5 draft tokens -> admit.
    SpeculativeMultiToken,
}

/// Configuration for Tier 0 (Permanent Pinned VRAM) + Tier 1 (Dynamic VRAM Slab Pool).
#[derive(Debug, Clone, Copy)]
pub struct VramCacheConfig {
    pub tier0_budget_bytes: usize,
    pub tier1_num_slots: usize,
    pub tier1_slot_size_bytes: usize,
    pub decay_gamma: f64,
    /// Minimum observed accesses before a cold routed expert is admitted to Tier 1 in Decode mode.
    pub admission_min_hits: u32,
}

impl Default for VramCacheConfig {
    fn default() -> Self {
        Self {
            tier0_budget_bytes: 2 * 1024 * 1024,
            tier1_num_slots: 4,
            tier1_slot_size_bytes: 64 * 1024,
            decay_gamma: 0.95,
            admission_min_hits: 2,
        }
    }
}

/// Outcome of a Tier 0 / Tier 1 VRAM lookup.
#[derive(Debug, Clone)]
pub enum VramLookup {
    /// Permanently pinned Tier 0 shard (Attention, Router, Norms, Shared Experts).
    Tier0Hit { device_ptr: *const u8, len: usize },
    /// Hot routed expert already resident in Tier 1 VRAM Slab Pool.
    Tier1Hit {
        slot_idx: usize,
        device_ptr: *const u8,
        len: usize,
        compute_done: EventHandle,
    },
    /// Routed expert promoted asynchronously from Tier 2 Pinned RAM into Tier 1 VRAM.
    PromotedToTier1 {
        slot_idx: usize,
        device_ptr: *const u8,
        len: usize,
        transfer_done: EventHandle,
        compute_done: EventHandle,
    },
    /// Cold miss rejected by Admission Policy in Decode mode — execute directly on CPU SIMD.
    CpuColdMiss { key: ShardKey, observed_hits: u32 },
}

#[derive(Debug, Clone)]
struct Tier0Entry {
    offset: usize,
    len: usize,
}

struct VramSlot {
    occupant: Option<ShardKey>,
    used_len: usize,
    freq: f64,
    last_step: u64,
    transfer_done: EventHandle,
    compute_done: EventHandle,
}

impl VramSlot {
    fn effective_score(&self, current_step: u64, gamma: f64) -> f64 {
        let dt = current_step.saturating_sub(self.last_step) as f64;
        self.freq * gamma.powf(dt)
    }
}

struct VramCacheState {
    step: u64,
    tier0_cursor: usize,
    tier0_map: HashMap<ShardKey, Tier0Entry>,
    slots: Vec<VramSlot>,
    tier1_map: HashMap<ShardKey, usize>,
    admission_hits: HashMap<ShardKey, u32>,
    evictions: u64,
}

/// Pre-allocated VRAM manager implementing Tier 0 permanent pinning + Tier 1 Dynamic Slab Pool
/// with LFU+Decay eviction, Admission Guard, and CUDA Event Safe Eviction Guard.
pub struct VramCache {
    config: VramCacheConfig,
    backend: GpuBackend,
    tier0_buf: VramBuffer,
    tier1_buf: VramBuffer,
    transfer_stream: StreamHandle,
    compute_stream: StreamHandle,
    state: Mutex<VramCacheState>,
    metrics: Arc<MetricsCollector>,
}

impl VramCache {
    pub fn new(
        config: VramCacheConfig,
        metrics: Arc<MetricsCollector>,
    ) -> Result<Self, MemoryError> {
        if config.tier0_budget_bytes == 0
            || !config.tier0_budget_bytes.is_multiple_of(MIN_ALIGNMENT_BYTES)
        {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "tier0_budget_bytes ({}) must be a non-zero multiple of {MIN_ALIGNMENT_BYTES}",
                config.tier0_budget_bytes
            )));
        }
        if config.tier1_num_slots == 0 {
            return Err(MemoryError::InvalidPoolConfig(
                "tier1_num_slots must be > 0".to_string(),
            ));
        }
        if config.tier1_slot_size_bytes == 0
            || !config
                .tier1_slot_size_bytes
                .is_multiple_of(MIN_ALIGNMENT_BYTES)
        {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "tier1_slot_size_bytes ({}) must be a non-zero multiple of {MIN_ALIGNMENT_BYTES}",
                config.tier1_slot_size_bytes
            )));
        }
        if !(config.decay_gamma > 0.0 && config.decay_gamma <= 1.0) || config.decay_gamma.is_nan() {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "decay_gamma ({}) must be in (0.0, 1.0]",
                config.decay_gamma
            )));
        }

        let backend = GpuBackend::new();
        let tier0_buf = backend.alloc_vram(config.tier0_budget_bytes)?;
        let tier1_total = config
            .tier1_num_slots
            .checked_mul(config.tier1_slot_size_bytes)
            .ok_or_else(|| {
                MemoryError::InvalidPoolConfig("tier1_num_slots * slot_size overflow".to_string())
            })?;
        let tier1_buf = backend.alloc_vram(tier1_total)?;

        let transfer_stream = backend.create_stream("transfer_stream")?;
        let compute_stream = backend.create_stream("compute_stream")?;

        let mut slots = Vec::with_capacity(config.tier1_num_slots);
        for _ in 0..config.tier1_num_slots {
            slots.push(VramSlot {
                occupant: None,
                used_len: 0,
                freq: 0.0,
                last_step: 0,
                transfer_done: backend.create_event()?,
                compute_done: backend.create_event()?,
            });
        }

        Ok(Self {
            config,
            backend,
            tier0_buf,
            tier1_buf,
            transfer_stream,
            compute_stream,
            state: Mutex::new(VramCacheState {
                step: 0,
                tier0_cursor: 0,
                tier0_map: HashMap::new(),
                slots,
                tier1_map: HashMap::new(),
                admission_hits: HashMap::new(),
                evictions: 0,
            }),
            metrics,
        })
    }

    /// Permanently pins a Tier 0 shard (Attention, Router, Norms, Shared Experts) into VRAM.
    /// Tier 0 shards are never candidates for eviction.
    pub fn pin_tier0_shard(
        &self,
        key: ShardKey,
        store: &Tier3ShardStore,
    ) -> Result<*const u8, MemoryError> {
        let slice = store.get_shard(key)?;
        let len = slice.len();
        let aligned_len = {
            let rem = len % MIN_ALIGNMENT_BYTES;
            if rem == 0 {
                len
            } else {
                len + (MIN_ALIGNMENT_BYTES - rem)
            }
        };

        let mut state = self
            .state
            .lock()
            .map_err(|_| MemoryError::InvalidPoolConfig("vram cache mutex poisoned".to_string()))?;

        if let Some(existing) = state.tier0_map.get(&key) {
            return Ok(unsafe { self.tier0_buf.as_ptr().add(existing.offset) });
        }

        let end = state
            .tier0_cursor
            .checked_add(aligned_len)
            .ok_or_else(|| MemoryError::InvalidPoolConfig("tier0 cursor overflow".to_string()))?;
        if end > self.config.tier0_budget_bytes {
            return Err(MemoryError::ShardTooLarge {
                shard_id: slice.entry().id.clone(),
                byte_len: aligned_len,
                slot_size: self.config.tier0_budget_bytes - state.tier0_cursor,
            });
        }

        let offset = state.tier0_cursor;
        let dst = unsafe { self.tier0_buf.as_mut_ptr().add(offset) };
        unsafe {
            self.backend
                .memcpy_h2d_async(dst, slice.as_ptr(), len, &self.transfer_stream)?;
        }
        state.tier0_cursor = end;
        state.tier0_map.insert(key, Tier0Entry { offset, len });
        Ok(dst as *const u8)
    }

    /// Looks up `key` across Tier 0 and Tier 1 VRAM, enforcing Admission Policy and Safe Eviction Guard.
    pub fn access_shard(
        &self,
        key: ShardKey,
        phase: ExecutionPhase,
        tier2_pool: &PinnedPool,
        store: &Tier3ShardStore,
    ) -> Result<VramLookup, MemoryError> {
        // 1. Check Tier 0 (permanent pinned) & Tier 1 (hot dynamic slab).
        {
            let mut state = self.state.lock().map_err(|_| {
                MemoryError::InvalidPoolConfig("vram cache mutex poisoned".to_string())
            })?;

            if let Some(t0) = state.tier0_map.get(&key) {
                self.metrics.record_tier1_hit();
                return Ok(VramLookup::Tier0Hit {
                    device_ptr: unsafe { self.tier0_buf.as_ptr().add(t0.offset) },
                    len: t0.len,
                });
            }

            if let Some(&slot_idx) = state.tier1_map.get(&key) {
                state.step += 1;
                let step = state.step;
                let slot = &mut state.slots[slot_idx];
                let decayed = slot.effective_score(step, self.config.decay_gamma);
                slot.freq = decayed + 1.0;
                slot.last_step = step;
                let len = slot.used_len;
                let compute_done = slot.compute_done.clone();
                drop(state);

                self.metrics.record_tier1_hit();
                let device_ptr = unsafe {
                    self.tier1_buf
                        .as_ptr()
                        .add(slot_idx * self.config.tier1_slot_size_bytes)
                };
                return Ok(VramLookup::Tier1Hit {
                    slot_idx,
                    device_ptr,
                    len,
                    compute_done,
                });
            }

            // 2. Miss path: Admission Policy check (Guardrail #5).
            self.metrics.record_tier1_miss();
            let hits = state.admission_hits.entry(key).or_insert(0);
            *hits = hits.saturating_add(1);
            let observed_hits = *hits;

            if phase == ExecutionPhase::DecodeSingleToken
                && observed_hits < self.config.admission_min_hits
            {
                return Ok(VramLookup::CpuColdMiss { key, observed_hits });
            }
        }

        // 3. Admitted miss: fetch from Tier 2 Pinned RAM (loads from Tier 3 NVMe if needed).
        let pinned_guard = tier2_pool.get_or_load(key, store)?;
        let byte_len = pinned_guard.len();
        if byte_len > self.config.tier1_slot_size_bytes {
            return Err(MemoryError::ShardTooLarge {
                shard_id: key.to_string(),
                byte_len,
                slot_size: self.config.tier1_slot_size_bytes,
            });
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| MemoryError::InvalidPoolConfig("vram cache mutex poisoned".to_string()))?;

        state.step += 1;
        let step = state.step;
        let gamma = self.config.decay_gamma;

        // Pick a free slot first, else lowest LFU+Decay score slot whose `compute_done` is Ready!
        let mut chosen_slot: Option<usize> = None;
        for (idx, slot) in state.slots.iter().enumerate() {
            if slot.occupant.is_none()
                && self.backend.query_event(&slot.compute_done)? == EventStatus::Ready
            {
                chosen_slot = Some(idx);
                break;
            }
        }

        if chosen_slot.is_none() {
            let mut best: Option<(usize, f64, u64)> = None;
            for (idx, slot) in state.slots.iter().enumerate() {
                if self.backend.query_event(&slot.compute_done)? != EventStatus::Ready {
                    continue;
                }
                let score = slot.effective_score(step, gamma);
                let replace = match best {
                    None => true,
                    Some((b_idx, b_score, b_step)) => {
                        score
                            .total_cmp(&b_score)
                            .then_with(|| slot.last_step.cmp(&b_step))
                            .then_with(|| idx.cmp(&b_idx))
                            .is_lt()
                    }
                };
                if replace {
                    best = Some((idx, score, slot.last_step));
                }
            }
            chosen_slot = best.map(|(idx, _, _)| idx);
        }

        let Some(slot_idx) = chosen_slot else {
            return Err(MemoryError::AllSlotsPinned);
        };

        if let Some(old_key) = state.slots[slot_idx].occupant.take() {
            state.tier1_map.remove(&old_key);
            state.evictions += 1;
        }

        let dst = unsafe {
            self.tier1_buf
                .as_mut_ptr()
                .add(slot_idx * self.config.tier1_slot_size_bytes)
        };
        unsafe {
            self.backend.memcpy_h2d_async(
                dst,
                pinned_guard.as_ptr(),
                byte_len,
                &self.transfer_stream,
            )?;
        }

        let slot = &mut state.slots[slot_idx];
        self.backend
            .record_event(&slot.transfer_done, &self.transfer_stream)?;
        self.backend
            .stream_wait_event(&self.compute_stream, &slot.transfer_done)?;

        slot.occupant = Some(key);
        slot.used_len = byte_len;
        slot.freq = 1.0;
        slot.last_step = step;
        let transfer_done = slot.transfer_done.clone();
        let compute_done = slot.compute_done.clone();
        state.tier1_map.insert(key, slot_idx);
        drop(state);

        Ok(VramLookup::PromotedToTier1 {
            slot_idx,
            device_ptr: dst as *const u8,
            len: byte_len,
            transfer_done,
            compute_done,
        })
    }

    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    pub fn compute_stream(&self) -> &StreamHandle {
        &self.compute_stream
    }

    pub fn tier1_slot_ptr(&self, slot_idx: usize) -> *const u8 {
        assert!(slot_idx < self.config.tier1_num_slots);
        unsafe {
            self.tier1_buf
                .as_ptr()
                .add(slot_idx * self.config.tier1_slot_size_bytes)
        }
    }

    pub fn contains_tier0(&self, key: ShardKey) -> bool {
        self.state
            .lock()
            .map(|s| s.tier0_map.contains_key(&key))
            .unwrap_or(false)
    }

    pub fn contains_tier1(&self, key: ShardKey) -> bool {
        self.state
            .lock()
            .map(|s| s.tier1_map.contains_key(&key))
            .unwrap_or(false)
    }

    pub fn tier1_evictions(&self) -> u64 {
        self.state.lock().map(|s| s.evictions).unwrap_or(0)
    }

    pub fn tier1_num_slots(&self) -> usize {
        self.config.tier1_num_slots
    }
}
