use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot of runtime memory and cache telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetricsSnapshot {
    pub tier1_hits: u64,
    pub tier1_misses: u64,
    pub tier2_hits: u64,
    pub tier2_misses: u64,
    pub tier2_evictions: u64,
    pub tier3_reads: u64,
    pub tier3_bytes_read: u64,
    pub tier2_bytes_copied: u64,
}

impl MetricsSnapshot {
    /// Returns the Tier 1 VRAM Hot-Cache hit rate in the range `[0.0, 1.0]`.
    pub fn tier1_hit_rate(&self) -> f64 {
        let total = self.tier1_hits + self.tier1_misses;
        if total == 0 {
            0.0
        } else {
            self.tier1_hits as f64 / total as f64
        }
    }

    /// Returns the Tier 2 Pinned RAM hit rate in the range `[0.0, 1.0]`.
    pub fn tier2_hit_rate(&self) -> f64 {
        let total = self.tier2_hits + self.tier2_misses;
        if total == 0 {
            0.0
        } else {
            self.tier2_hits as f64 / total as f64
        }
    }

    /// Returns the Tier 3 NVMe fault rate (Tier 2 misses over total Tier 2 lookups) in `[0.0, 1.0]`.
    pub fn tier3_fault_rate(&self) -> f64 {
        let total = self.tier2_hits + self.tier2_misses;
        if total == 0 {
            0.0
        } else {
            self.tier2_misses as f64 / total as f64
        }
    }
}

/// Lock-free atomic telemetry collector for tiered cache hits, misses, evictions, and I/O volume.
#[derive(Debug, Default)]
pub struct MetricsCollector {
    tier1_hits: AtomicU64,
    tier1_misses: AtomicU64,
    tier2_hits: AtomicU64,
    tier2_misses: AtomicU64,
    tier2_evictions: AtomicU64,
    tier3_reads: AtomicU64,
    tier3_bytes_read: AtomicU64,
    tier2_bytes_copied: AtomicU64,
}

impl MetricsCollector {
    /// Creates a zero-initialized collector.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all atomic counters to zero.
    pub fn reset(&self) {
        self.tier1_hits.store(0, Ordering::Relaxed);
        self.tier1_misses.store(0, Ordering::Relaxed);
        self.tier2_hits.store(0, Ordering::Relaxed);
        self.tier2_misses.store(0, Ordering::Relaxed);
        self.tier2_evictions.store(0, Ordering::Relaxed);
        self.tier3_reads.store(0, Ordering::Relaxed);
        self.tier3_bytes_read.store(0, Ordering::Relaxed);
        self.tier2_bytes_copied.store(0, Ordering::Relaxed);
    }

    pub fn record_tier1_hit(&self) {
        self.tier1_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tier1_miss(&self) {
        self.tier1_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tier2_hit(&self) {
        self.tier2_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tier2_miss(&self) {
        self.tier2_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tier2_eviction(&self) {
        self.tier2_evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_tier2_bytes_copied(&self, bytes: u64) {
        self.tier2_bytes_copied.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn record_tier3_read(&self, bytes: u64) {
        self.tier3_reads.fetch_add(1, Ordering::Relaxed);
        self.tier3_bytes_read.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Captures a point-in-time snapshot of all telemetry counters.
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            tier1_hits: self.tier1_hits.load(Ordering::Relaxed),
            tier1_misses: self.tier1_misses.load(Ordering::Relaxed),
            tier2_hits: self.tier2_hits.load(Ordering::Relaxed),
            tier2_misses: self.tier2_misses.load(Ordering::Relaxed),
            tier2_evictions: self.tier2_evictions.load(Ordering::Relaxed),
            tier3_reads: self.tier3_reads.load(Ordering::Relaxed),
            tier3_bytes_read: self.tier3_bytes_read.load(Ordering::Relaxed),
            tier2_bytes_copied: self.tier2_bytes_copied.load(Ordering::Relaxed),
        }
    }
}
