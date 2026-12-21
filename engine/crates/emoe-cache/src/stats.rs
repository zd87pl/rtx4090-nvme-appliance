//! Full hit/miss/promotion/eviction/pin/zero-copy accounting for [`crate::TieredCache`].

#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_misses: u64,
    pub promotions_nvme_to_ram: u64,
    pub promotions_ram_to_vram: u64,
    pub promotions_nvme_to_vram: u64,
    pub evictions_vram: u64,
    pub evictions_ram: u64,
    pub pin_promotions: u64,
    pub pin_evictions: u64,
    /// Total NVMe bytes read (`bytes_read_nvme_demand + bytes_read_nvme_prefetch`).
    pub bytes_read_nvme: u64,
    /// Demand-path NVMe bytes read due to cache misses during `acquire*`.
    pub bytes_read_nvme_demand: u64,
    /// Speculative NVMe bytes read due to `prefetch_nvme_to_ram`.
    pub bytes_read_nvme_prefetch: u64,
    /// Number of speculative NVMe->RAM prefetch reads issued.
    pub nvme_prefetch_reads: u64,
    pub bytes_uploaded_h2d: u64,
    pub zero_copy_hits: u64,
    pub total_fetch_latency_us: f64,
    pub total_requests: u64,
    pub vram_used_bytes: u64,
    pub vram_pinned_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_protected_bytes: u64,
    pub pinned_experts_count: usize,
    pub decay_epochs: u64,
    /// Number of VRAM evictions redirected away from a spiking layer by soft tail-stall bias.
    pub tail_stall_evictions_avoided: u64,
    /// Per-layer total cache hits (VRAM + RAM), indexed by `layer_id`.
    pub layer_hits: Vec<u64>,
    /// Per-layer Tier 0 VRAM hits, indexed by `layer_id`.
    pub layer_vram_hits: Vec<u64>,
    /// Per-layer Tier 1 RAM hits, indexed by `layer_id`.
    pub layer_ram_hits: Vec<u64>,
    /// Per-layer Tier 2 NVMe misses, indexed by `layer_id`.
    pub layer_misses: Vec<u64>,
    /// Maximum NVMe miss count observed on any single layer.
    pub max_layer_misses: u64,
    /// Layer exhibiting the highest miss rate (tie-broken by highest misses, then lowest id).
    pub worst_layer_id: Option<u32>,
    /// Worst per-layer NVMe miss rate across layers with at least one request.
    pub worst_layer_miss_rate: f64,
    /// Number of layers that received at least one access.
    pub total_layer_count: usize,
}

impl CacheStats {
    pub fn vram_hit_rate(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.vram_hits as f64 / self.total_requests as f64
        }
    }

    pub fn ram_hit_rate(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.ram_hits as f64 / self.total_requests as f64
        }
    }

    pub fn nvme_miss_rate(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.nvme_misses as f64 / self.total_requests as f64
        }
    }

    pub fn avg_fetch_latency_us(&self) -> f64 {
        if self.total_requests == 0 {
            0.0
        } else {
            self.total_fetch_latency_us / self.total_requests as f64
        }
    }

    pub fn layer_miss_rate(&self, layer: u32) -> f64 {
        let idx = layer as usize;
        let hits = self.layer_hits.get(idx).copied().unwrap_or(0);
        let misses = self.layer_misses.get(idx).copied().unwrap_or(0);
        let total = hits + misses;
        if total == 0 {
            0.0
        } else {
            misses as f64 / total as f64
        }
    }

    pub fn layer_hit_rate(&self, layer: u32) -> f64 {
        let idx = layer as usize;
        let hits = self.layer_hits.get(idx).copied().unwrap_or(0);
        let misses = self.layer_misses.get(idx).copied().unwrap_or(0);
        let total = hits + misses;
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    pub fn nvme_prefetch_byte_fraction(&self) -> f64 {
        if self.bytes_read_nvme == 0 {
            0.0
        } else {
            self.bytes_read_nvme_prefetch as f64 / self.bytes_read_nvme as f64
        }
    }
}
