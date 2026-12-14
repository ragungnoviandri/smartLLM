use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

use crate::metrics::MetricsCollector;

use super::sharder::Tier3ShardStore;
use super::{MemoryError, ShardKey, MIN_ALIGNMENT_BYTES};

/// Pre-allocated host memory slab aligned to at least 128 bytes.
struct AlignedSlab {
    ptr: NonNull<u8>,
    layout: Layout,
    total_bytes: usize,
}

// SAFETY: Access to sub-regions of `AlignedSlab` is synchronized through `PinnedPool`'s
// slot pin-counting and mutex-protected control plane metadata.
unsafe impl Send for AlignedSlab {}
unsafe impl Sync for AlignedSlab {}

impl AlignedSlab {
    fn allocate(total_bytes: usize) -> Result<Self, MemoryError> {
        if total_bytes == 0 {
            return Err(MemoryError::InvalidPoolConfig(
                "total slab bytes must be > 0".to_string(),
            ));
        }

        let layout = Layout::from_size_align(total_bytes, MIN_ALIGNMENT_BYTES).map_err(|e| {
            MemoryError::InvalidPoolConfig(format!("failed to construct aligned layout: {e}"))
        })?;

        #[cfg(feature = "cpu-mock")]
        let raw_ptr = unsafe { alloc_zeroed(layout) };

        // Fase 2 hook: replace with `cudaHostAlloc` when building with `cuda` and without `cpu-mock`.
        #[cfg(all(feature = "cuda", not(feature = "cpu-mock")))]
        let raw_ptr = unsafe { alloc_zeroed(layout) };

        #[cfg(all(not(feature = "cpu-mock"), not(feature = "cuda")))]
        let raw_ptr = unsafe { alloc_zeroed(layout) };

        let ptr = NonNull::new(raw_ptr).ok_or_else(|| {
            MemoryError::InvalidPoolConfig(format!(
                "out of memory allocating {total_bytes} bytes for Tier 2 PinnedPool"
            ))
        })?;

        if !(ptr.as_ptr() as usize).is_multiple_of(MIN_ALIGNMENT_BYTES) {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "allocated slab pointer {:p} is not aligned to {} bytes",
                ptr.as_ptr(),
                MIN_ALIGNMENT_BYTES
            )));
        }

        Ok(Self {
            ptr,
            layout,
            total_bytes,
        })
    }

    fn slot_mut_ptr(&self, slot_idx: usize, slot_size: usize) -> *mut u8 {
        let offset = slot_idx * slot_size;
        debug_assert!(offset + slot_size <= self.total_bytes);
        // SAFETY: `offset + slot_size <= self.total_bytes` is enforced at pool construction.
        unsafe { self.ptr.as_ptr().add(offset) }
    }

    fn slot_const_ptr(&self, slot_idx: usize, slot_size: usize) -> *const u8 {
        self.slot_mut_ptr(slot_idx, slot_size) as *const u8
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `AlignedSlab::allocate`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// Configuration for the Tier 2 Pinned Host RAM Pool.
#[derive(Debug, Clone, Copy)]
pub struct PinnedPoolConfig {
    pub num_slots: usize,
    pub slot_size_bytes: usize,
    pub decay_gamma: f64,
}

impl Default for PinnedPoolConfig {
    fn default() -> Self {
        Self {
            num_slots: 8,
            slot_size_bytes: 64 * 1024,
            decay_gamma: 0.95,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct SlotMeta {
    occupant: Option<ShardKey>,
    occupant_id: Option<String>,
    used_len: usize,
    pin_count: u32,
    freq: f64,
    last_step: u64,
}

impl SlotMeta {
    fn effective_score(&self, current_step: u64, gamma: f64) -> f64 {
        let dt = current_step.saturating_sub(self.last_step) as f64;
        self.freq * gamma.powf(dt)
    }
}

#[derive(Debug)]
struct PoolState {
    step: u64,
    slots: Vec<SlotMeta>,
    key_to_slot: HashMap<ShardKey, usize>,
}

/// Snapshot of a single Tier 2 pool slot for diagnostics and GUI visualization.
#[derive(Debug, Clone)]
pub struct SlotSnapshot {
    pub slot_idx: usize,
    pub occupant: Option<ShardKey>,
    pub occupant_id: Option<String>,
    pub used_len: usize,
    pub pin_count: u32,
    pub effective_score: f64,
    pub aligned_addr: usize,
}

/// RAII pin guard keeping a Tier 2 slot safe from eviction while its bytes are in use.
pub struct PinnedGuard<'a> {
    pool: &'a PinnedPool,
    slot_idx: usize,
    ptr: *const u8,
    len: usize,
    key: ShardKey,
}

impl<'a> PinnedGuard<'a> {
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` points into `pool.slab` for `self.len` valid bytes and the slot's
        // `pin_count > 0` prevents eviction or overwrite until `PinnedGuard` is dropped.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn slot_idx(&self) -> usize {
        self.slot_idx
    }

    pub fn key(&self) -> ShardKey {
        self.key
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for PinnedGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.pool.state.lock() {
            if let Some(slot) = state.slots.get_mut(self.slot_idx) {
                slot.pin_count = slot.pin_count.saturating_sub(1);
            }
        }
    }
}

/// Pre-allocated Tier 2 Pinned Host RAM cache managed with LFU + Exponential Decay eviction.
pub struct PinnedPool {
    config: PinnedPoolConfig,
    slab: AlignedSlab,
    state: Mutex<PoolState>,
    metrics: Arc<MetricsCollector>,
}

impl PinnedPool {
    /// Allocates the full Tier 2 slab pool upfront so no heap allocation occurs in the hot path.
    pub fn new(
        config: PinnedPoolConfig,
        metrics: Arc<MetricsCollector>,
    ) -> Result<Self, MemoryError> {
        if config.num_slots == 0 {
            return Err(MemoryError::InvalidPoolConfig(
                "num_slots must be > 0".to_string(),
            ));
        }
        if config.slot_size_bytes == 0 || !config.slot_size_bytes.is_multiple_of(MIN_ALIGNMENT_BYTES)
        {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "slot_size_bytes ({}) must be a non-zero multiple of {MIN_ALIGNMENT_BYTES}",
                config.slot_size_bytes
            )));
        }
        if !(config.decay_gamma > 0.0 && config.decay_gamma <= 1.0) || config.decay_gamma.is_nan() {
            return Err(MemoryError::InvalidPoolConfig(format!(
                "decay_gamma ({}) must be in (0.0, 1.0]",
                config.decay_gamma
            )));
        }

        let total_bytes = config
            .num_slots
            .checked_mul(config.slot_size_bytes)
            .ok_or_else(|| {
                MemoryError::InvalidPoolConfig("num_slots * slot_size_bytes overflow".to_string())
            })?;

        let slab = AlignedSlab::allocate(total_bytes)?;
        let slots = vec![SlotMeta::default(); config.num_slots];

        Ok(Self {
            config,
            slab,
            state: Mutex::new(PoolState {
                step: 0,
                slots,
                key_to_slot: HashMap::with_capacity(config.num_slots),
            }),
            metrics,
        })
    }

    /// Returns a pinned reference to `key`, loading it from Tier 3 `store` on a cache miss.
    pub fn get_or_load(
        &self,
        key: ShardKey,
        store: &Tier3ShardStore,
    ) -> Result<PinnedGuard<'_>, MemoryError> {
        // Fast path: check for cache hit.
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| MemoryError::InvalidPoolConfig("pool mutex poisoned".to_string()))?;

            if let Some(&slot_idx) = state.key_to_slot.get(&key) {
                state.step += 1;
                let step = state.step;
                let slot = &mut state.slots[slot_idx];
                let decayed = slot.effective_score(step, self.config.decay_gamma);
                slot.freq = decayed + 1.0;
                slot.last_step = step;
                slot.pin_count += 1;
                let len = slot.used_len;
                drop(state);

                self.metrics.record_tier2_hit();
                return Ok(PinnedGuard {
                    pool: self,
                    slot_idx,
                    ptr: self.slab.slot_const_ptr(slot_idx, self.config.slot_size_bytes),
                    len,
                    key,
                });
            }
        }

        // Miss path: read from Tier 3 outside the pool lock.
        self.metrics.record_tier2_miss();
        let slice = store.get_shard(key)?;
        let byte_len = slice.len();
        if byte_len > self.config.slot_size_bytes {
            return Err(MemoryError::ShardTooLarge {
                shard_id: slice.entry().id.clone(),
                byte_len,
                slot_size: self.config.slot_size_bytes,
            });
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| MemoryError::InvalidPoolConfig("pool mutex poisoned".to_string()))?;

        // Re-check in case another thread populated the same shard while we mapped Tier 3.
        if let Some(&slot_idx) = state.key_to_slot.get(&key) {
            state.step += 1;
            let step = state.step;
            let slot = &mut state.slots[slot_idx];
            let decayed = slot.effective_score(step, self.config.decay_gamma);
            slot.freq = decayed + 1.0;
            slot.last_step = step;
            slot.pin_count += 1;
            let len = slot.used_len;
            drop(state);

            return Ok(PinnedGuard {
                pool: self,
                slot_idx,
                ptr: self.slab.slot_const_ptr(slot_idx, self.config.slot_size_bytes),
                len,
                key,
            });
        }

        state.step += 1;
        let step = state.step;
        let gamma = self.config.decay_gamma;

        let chosen_slot = state
            .slots
            .iter()
            .enumerate()
            .find(|(_, s)| s.occupant.is_none() && s.pin_count == 0)
            .map(|(idx, _)| idx)
            .or_else(|| {
                state
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.pin_count == 0)
                    .min_by(|(idx_a, a), (idx_b, b)| {
                        let score_a = a.effective_score(step, gamma);
                        let score_b = b.effective_score(step, gamma);
                        score_a
                            .total_cmp(&score_b)
                            .then_with(|| a.last_step.cmp(&b.last_step))
                            .then_with(|| idx_a.cmp(idx_b))
                    })
                    .map(|(idx, _)| idx)
            });

        let Some(slot_idx) = chosen_slot else {
            return Err(MemoryError::AllSlotsPinned);
        };

        if let Some(old_key) = state.slots[slot_idx].occupant.take() {
            state.key_to_slot.remove(&old_key);
            self.metrics.record_tier2_eviction();
        }

        // Copy payload directly into the pre-allocated aligned slot while holding exclusive lock
        // and mark pinned before releasing.
        let dst = self.slab.slot_mut_ptr(slot_idx, self.config.slot_size_bytes);
        // SAFETY: `byte_len <= slot_size_bytes`, `dst` is uniquely owned here, and `slice` is disjoint.
        unsafe {
            ptr::copy_nonoverlapping(slice.as_ptr(), dst, byte_len);
        }

        let slot = &mut state.slots[slot_idx];
        slot.occupant = Some(key);
        slot.occupant_id = Some(slice.entry().id.clone());
        slot.used_len = byte_len;
        slot.pin_count = 1;
        slot.freq = 1.0;
        slot.last_step = step;
        state.key_to_slot.insert(key, slot_idx);
        drop(state);

        self.metrics.record_tier2_bytes_copied(byte_len as u64);

        Ok(PinnedGuard {
            pool: self,
            slot_idx,
            ptr: dst as *const u8,
            len: byte_len,
            key,
        })
    }

    /// Returns the base pointer for `slot_idx`.
    pub fn slot_ptr(&self, slot_idx: usize) -> *const u8 {
        assert!(slot_idx < self.config.num_slots, "slot_idx out of bounds");
        self.slab.slot_const_ptr(slot_idx, self.config.slot_size_bytes)
    }

    pub fn contains(&self, key: ShardKey) -> bool {
        self.state
            .lock()
            .map(|s| s.key_to_slot.contains_key(&key))
            .unwrap_or(false)
    }

    pub fn occupied_slots(&self) -> usize {
        self.state
            .lock()
            .map(|s| s.slots.iter().filter(|slot| slot.occupant.is_some()).count())
            .unwrap_or(0)
    }

    pub fn capacity_bytes(&self) -> usize {
        self.config.num_slots * self.config.slot_size_bytes
    }

    pub fn num_slots(&self) -> usize {
        self.config.num_slots
    }

    pub fn slot_size_bytes(&self) -> usize {
        self.config.slot_size_bytes
    }

    /// Clears all unpinned slots and resets occupancy/scores.
    pub fn reset(&self) -> Result<(), MemoryError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| MemoryError::InvalidPoolConfig("pool mutex poisoned".to_string()))?;
        if state.slots.iter().any(|s| s.pin_count > 0) {
            return Err(MemoryError::AllSlotsPinned);
        }
        state.step = 0;
        state.key_to_slot.clear();
        for slot in &mut state.slots {
            *slot = SlotMeta::default();
        }
        Ok(())
    }

    /// Returns a snapshot of every slot's current occupant, pin count, score, and aligned address.
    pub fn slot_snapshots(&self) -> Vec<SlotSnapshot> {
        let Ok(state) = self.state.lock() else {
            return Vec::new();
        };
        let step = state.step;
        let gamma = self.config.decay_gamma;

        state
            .slots
            .iter()
            .enumerate()
            .map(|(slot_idx, meta)| SlotSnapshot {
                slot_idx,
                occupant: meta.occupant,
                occupant_id: meta.occupant_id.clone(),
                used_len: meta.used_len,
                pin_count: meta.pin_count,
                effective_score: if meta.occupant.is_some() {
                    meta.effective_score(step, gamma)
                } else {
                    0.0
                },
                aligned_addr: self.slab.slot_const_ptr(slot_idx, self.config.slot_size_bytes)
                    as usize,
            })
            .collect()
    }
}
