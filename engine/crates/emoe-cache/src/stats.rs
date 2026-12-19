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
    pub bytes_read_nvme: u64,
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
}
