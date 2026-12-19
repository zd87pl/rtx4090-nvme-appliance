//! Bounded async lookahead prefetcher coordinating NVMe->RAM and RAM->VRAM queues.

use std::collections::{HashMap, HashSet};

use emoe_cache::{ExpertId, PrefetchOutcome, Tier, TieredCache};

use crate::predictor::RouterPredictor;
use crate::stats::PrefetchStats;

#[derive(Debug, Clone)]
pub struct PrefetchConfig {
    pub min_confidence: f32,
    pub top_n_candidates: usize,
    pub max_nvme_inflight: usize,
    pub max_h2d_inflight: usize,
    pub enable_h2d_prefetch: bool,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.15,
            top_n_candidates: 4,
            max_nvme_inflight: 8,
            max_h2d_inflight: 4,
            enable_h2d_prefetch: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingPrefetch {
    issued_step: u64,
    ready: bool,
}

/// Coordinates next-layer predictions with bounded Tier 2->1 and Tier 1->0 async queues.
pub struct LookaheadPrefetcher<P: RouterPredictor> {
    cfg: PrefetchConfig,
    predictor: P,
    nvme_inflight: HashMap<ExpertId, PendingPrefetch>,
    h2d_inflight: HashMap<ExpertId, PendingPrefetch>,
    step_counter: u64,
    stats: PrefetchStats,
}

impl<P: RouterPredictor> LookaheadPrefetcher<P> {
    pub fn new(predictor: P, cfg: PrefetchConfig) -> Self {
        Self {
            cfg,
            predictor,
            nvme_inflight: HashMap::new(),
            h2d_inflight: HashMap::new(),
            step_counter: 0,
            stats: PrefetchStats::default(),
        }
    }

    pub fn predictor(&self) -> &P {
        &self.predictor
    }

    pub fn predictor_mut(&mut self) -> &mut P {
        &mut self.predictor
    }

    pub fn stats(&self) -> &PrefetchStats {
        &self.stats
    }

    pub fn queue_pressure(&self) -> f64 {
        if self.cfg.max_nvme_inflight == 0 {
            return 0.0;
        }
        (self.nvme_inflight.len() as f64 / self.cfg.max_nvme_inflight as f64).clamp(0.0, 1.0)
    }

    /// Issue bounded lookahead prefetches for `layer + 1` given layer `layer`'s active experts.
    pub fn schedule_after_layer(
        &mut self,
        cache: &TieredCache,
        layer: u32,
        next_layer: u32,
        active: &[u32],
    ) {
        self.step_counter += 1;
        let preds = self
            .predictor
            .predict_next(layer, active, self.cfg.top_n_candidates);

        for (expert, conf) in preds {
            if conf < self.cfg.min_confidence {
                self.stats.skipped_low_conf += 1;
                continue;
            }
            let id = ExpertId::new(next_layer, expert);
            if self.nvme_inflight.contains_key(&id) || self.h2d_inflight.contains_key(&id) {
                self.stats.skipped_resident += 1;
                continue;
            }

            match cache.tier_of(id) {
                Some(Tier::Vram) => {
                    self.stats.skipped_resident += 1;
                }
                Some(Tier::Ram) => {
                    if !self.cfg.enable_h2d_prefetch {
                        self.stats.skipped_resident += 1;
                        continue;
                    }
                    if self.h2d_inflight.len() >= self.cfg.max_h2d_inflight {
                        self.stats.skipped_queue_full += 1;
                        continue;
                    }
                    if matches!(
                        cache.prefetch_ram_to_vram(id),
                        PrefetchOutcome::Promoted { .. }
                    ) {
                        self.stats.issued_h2d += 1;
                        self.h2d_inflight.insert(
                            id,
                            PendingPrefetch {
                                issued_step: self.step_counter,
                                ready: false,
                            },
                        );
                    } else {
                        self.stats.skipped_queue_full += 1;
                    }
                }
                Some(Tier::Nvme) => {
                    if self.nvme_inflight.len() >= self.cfg.max_nvme_inflight {
                        self.stats.skipped_queue_full += 1;
                        continue;
                    }
                    if matches!(
                        cache.prefetch_nvme_to_ram(id),
                        PrefetchOutcome::Promoted { .. }
                    ) {
                        self.stats.issued_nvme += 1;
                        self.nvme_inflight.insert(
                            id,
                            PendingPrefetch {
                                issued_step: self.step_counter,
                                ready: false,
                            },
                        );
                    } else {
                        self.stats.skipped_queue_full += 1;
                    }
                }
                None => {}
            }
        }
    }

    /// Mark prefetches issued prior to the current compute window as completed/ready.
    pub fn mark_inflight_ready(&mut self, mark_all: bool) {
        let cur = self.step_counter;
        for entry in self.nvme_inflight.values_mut() {
            if mark_all || entry.issued_step < cur {
                entry.ready = true;
            }
        }
        for entry in self.h2d_inflight.values_mut() {
            if mark_all || entry.issued_step < cur {
                entry.ready = true;
            }
        }
    }

    /// Resolve layer `dst_layer` actual activations: update accuracy/coverage/late/waste stats
    /// and train the underlying `L -> L+1` transition predictor.
    pub fn observe_actual(
        &mut self,
        src_layer: u32,
        src_active: &[u32],
        dst_layer: u32,
        dst_active: &[u32],
    ) {
        self.stats.total_next_layer_activations += dst_active.len() as u64;
        let actual_set: HashSet<u32> = dst_active.iter().copied().collect();

        let mut remaining_nvme = HashMap::new();
        for (id, pending) in self.nvme_inflight.drain() {
            if id.layer == dst_layer {
                if actual_set.contains(&id.expert) {
                    if pending.ready {
                        self.stats.useful_hits += 1;
                    } else {
                        self.stats.late_hits += 1;
                        self.stats.useful_hits += 1;
                    }
                } else {
                    self.stats.wasted_prefetches += 1;
                }
            } else {
                remaining_nvme.insert(id, pending);
            }
        }
        self.nvme_inflight = remaining_nvme;

        let mut remaining_h2d = HashMap::new();
        for (id, pending) in self.h2d_inflight.drain() {
            if id.layer == dst_layer {
                if actual_set.contains(&id.expert) {
                    if pending.ready {
                        self.stats.useful_hits += 1;
                    } else {
                        self.stats.late_hits += 1;
                        self.stats.useful_hits += 1;
                    }
                } else {
                    self.stats.wasted_prefetches += 1;
                }
            } else {
                remaining_h2d.insert(id, pending);
            }
        }
        self.h2d_inflight = remaining_h2d;

        self.predictor
            .observe(src_layer, src_active, dst_layer, dst_active);
    }

    /// Flush remaining unmatched prefetches as wasted at end-of-run.
    pub fn finalize(&mut self) {
        self.stats.wasted_prefetches += (self.nvme_inflight.len() + self.h2d_inflight.len()) as u64;
        self.nvme_inflight.clear();
        self.h2d_inflight.clear();
    }
}
