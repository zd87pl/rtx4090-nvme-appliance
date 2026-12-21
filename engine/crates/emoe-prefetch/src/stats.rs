//! Prefetch accuracy, coverage, timeliness, and queue-skip telemetry.

#[derive(Debug, Clone, Default)]
pub struct PrefetchStats {
    pub issued_nvme: u64,
    pub issued_h2d: u64,
    pub useful_hits: u64,
    pub late_hits: u64,
    pub wasted_prefetches: u64,
    pub expired_inflight: u64,
    pub skipped_resident: u64,
    pub skipped_low_conf: u64,
    pub skipped_queue_full: u64,
    pub total_next_layer_activations: u64,
}

impl PrefetchStats {
    pub fn resolved(&self) -> u64 {
        self.useful_hits + self.wasted_prefetches
    }

    pub fn accuracy(&self) -> f64 {
        let denom = self.resolved();
        if denom == 0 {
            0.0
        } else {
            self.useful_hits as f64 / denom as f64
        }
    }

    pub fn coverage(&self) -> f64 {
        if self.total_next_layer_activations == 0 {
            0.0
        } else {
            self.useful_hits as f64 / self.total_next_layer_activations as f64
        }
    }
}
