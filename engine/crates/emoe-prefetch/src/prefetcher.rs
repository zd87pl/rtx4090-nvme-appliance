//! Bounded async multi-layer lookahead prefetcher (`W = 1..=3`) coordinating NVMe->RAM and RAM->VRAM queues.

use std::collections::{HashMap, HashSet};

use emoe_cache::{ExpertId, PrefetchOutcome, Tier, TieredCache};

use crate::predictor::RouterPredictor;
use crate::stats::PrefetchStats;

/// Maximum supported multi-layer lookahead window (`L -> L+1..=L+3`).
pub const MAX_LOOKAHEAD_WINDOW: usize = 3;

#[derive(Debug, Clone)]
pub struct PrefetchConfig {
    pub min_confidence: f32,
    pub top_n_candidates: usize,
    pub max_nvme_inflight: usize,
    pub max_h2d_inflight: usize,
    pub enable_h2d_prefetch: bool,
    /// Multi-layer lookahead horizon in layers (`1..=3`). Values outside are clamped.
    pub lookahead_window: usize,
    /// Optional explicit max age (in `schedule*` steps) before an unmatched inflight entry
    /// expires. `0` uses `effective_lookahead_window() + 1`.
    pub inflight_max_age_steps: u64,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.15,
            top_n_candidates: 4,
            max_nvme_inflight: 8,
            max_h2d_inflight: 4,
            enable_h2d_prefetch: true,
            lookahead_window: 2,
            inflight_max_age_steps: 0,
        }
    }
}

/// Exact experts promoted during a single lookahead scheduling call.
#[derive(Debug, Clone, Default)]
pub struct PrefetchBatch {
    pub issued_nvme: Vec<ExpertId>,
    pub issued_h2d: Vec<ExpertId>,
}

#[derive(Debug, Clone, Copy)]
struct PendingPrefetch {
    issued_step: u64,
    target_layer: u32,
    ready: bool,
}

/// Coordinates multi-layer (`W = 1..=3`) predictions with bounded Tier 2->1 and Tier 1->0 async queues.
pub struct LookaheadPrefetcher<P: RouterPredictor> {
    cfg: PrefetchConfig,
    predictor: P,
    nvme_inflight: HashMap<ExpertId, PendingPrefetch>,
    h2d_inflight: HashMap<ExpertId, PendingPrefetch>,
    step_counter: u64,
    last_observed_layer: Option<u32>,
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
            last_observed_layer: None,
            stats: PrefetchStats::default(),
        }
    }

    pub fn lookahead_window(&self) -> usize {
        self.cfg.lookahead_window.clamp(1, MAX_LOOKAHEAD_WINDOW)
    }

    fn max_inflight_age(&self) -> u64 {
        if self.cfg.inflight_max_age_steps > 0 {
            self.cfg.inflight_max_age_steps
        } else {
            (self.lookahead_window() as u64) + 1
        }
    }

    pub fn inflight_count(&self) -> usize {
        self.nvme_inflight.len() + self.h2d_inflight.len()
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

    /// Issue bounded lookahead prefetches for single `next_layer` given `layer`'s active experts.
    pub fn schedule_after_layer(
        &mut self,
        cache: &TieredCache,
        layer: u32,
        next_layer: u32,
        active: &[u32],
    ) {
        let _ = self.schedule_window_after_layer(cache, layer, &[next_layer], active);
    }

    /// Issue bounded multi-layer lookahead prefetches across `targets` (clamped to `lookahead_window`,
    /// max `3`). Horizon 1 uses `predict_next`; horizons 2 and 3 chain `predict_next_weighted`
    /// through the preceding target layer's transition rows.
    pub fn schedule_window_after_layer(
        &mut self,
        cache: &TieredCache,
        layer: u32,
        targets: &[u32],
        active: &[u32],
    ) -> PrefetchBatch {
        self.step_counter += 1;
        let mut batch = PrefetchBatch::default();
        let max_h = self.lookahead_window().min(targets.len());
        if max_h == 0 || active.is_empty() {
            return batch;
        }

        let mut prev_layer = layer;
        let mut prev_weighted: Vec<(u32, f32)> = Vec::new();

        for (h_idx, &target_layer) in targets.iter().take(max_h).enumerate() {
            let preds = if h_idx == 0 {
                self.predictor
                    .predict_next(layer, active, self.cfg.top_n_candidates)
            } else {
                self.predictor.predict_next_weighted(
                    prev_layer,
                    &prev_weighted,
                    self.cfg.top_n_candidates,
                )
            };

            self.issue_for_target(cache, target_layer, &preds, &mut batch);

            prev_layer = target_layer;
            prev_weighted = preds
                .into_iter()
                .filter(|&(_, conf)| conf >= self.cfg.min_confidence)
                .collect();
            if prev_weighted.is_empty() {
                break;
            }
        }

        batch
    }

    fn issue_for_target(
        &mut self,
        cache: &TieredCache,
        next_layer: u32,
        preds: &[(u32, f32)],
        batch: &mut PrefetchBatch,
    ) {
        for &(expert, conf) in preds {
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
                                target_layer: next_layer,
                                ready: false,
                            },
                        );
                        batch.issued_h2d.push(id);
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
                                target_layer: next_layer,
                                ready: false,
                            },
                        );
                        batch.issued_nvme.push(id);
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

    /// Mark a specific inflight expert prefetch as completed/ready (used when per-expert
    /// transfer completion timestamps are tracked).
    pub fn mark_expert_ready(&mut self, id: ExpertId) {
        if let Some(entry) = self.nvme_inflight.get_mut(&id) {
            entry.ready = true;
        }
        if let Some(entry) = self.h2d_inflight.get_mut(&id) {
            entry.ready = true;
        }
    }

    /// Explicitly clear all inflight entries (e.g. on speculative rollback/cancel),
    /// recording them as expired and wasted.
    pub fn expire_all_inflight(&mut self) -> u64 {
        let expired = (self.nvme_inflight.len() + self.h2d_inflight.len()) as u64;
        self.stats.expired_inflight += expired;
        self.stats.wasted_prefetches += expired;
        self.nvme_inflight.clear();
        self.h2d_inflight.clear();
        expired
    }

    fn is_stale_entry(
        pending: PendingPrefetch,
        dst_layer: u32,
        prev_layer: Option<u32>,
        cur_step: u64,
        max_age: u64,
    ) -> bool {
        if cur_step.saturating_sub(pending.issued_step) > max_age {
            return true;
        }
        if let Some(prev) = prev_layer {
            // Skipped forward layer: prev < target < dst.
            if dst_layer > prev + 1 && pending.target_layer > prev && pending.target_layer < dst_layer
            {
                return true;
            }
            // Rolled back layer (dst < prev and not wrapping into layer 0).
            if dst_layer < prev && dst_layer != 0 && pending.target_layer > dst_layer {
                return true;
            }
        }
        false
    }

    /// Resolve layer `dst_layer` actual activations, expire stale inflight entries caused by
    /// skipped or rolled-back layers, and train the underlying transition predictor.
    pub fn observe_actual(
        &mut self,
        src_layer: u32,
        src_active: &[u32],
        dst_layer: u32,
        dst_active: &[u32],
    ) {
        self.stats.total_next_layer_activations += dst_active.len() as u64;
        let actual_set: HashSet<u32> = dst_active.iter().copied().collect();
        let prev_layer = self.last_observed_layer;
        let cur_step = self.step_counter;
        let max_age = self.max_inflight_age();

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
            } else if Self::is_stale_entry(pending, dst_layer, prev_layer, cur_step, max_age) {
                self.stats.expired_inflight += 1;
                self.stats.wasted_prefetches += 1;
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
            } else if Self::is_stale_entry(pending, dst_layer, prev_layer, cur_step, max_age) {
                self.stats.expired_inflight += 1;
                self.stats.wasted_prefetches += 1;
            } else {
                remaining_h2d.insert(id, pending);
            }
        }
        self.h2d_inflight = remaining_h2d;

        self.last_observed_layer = Some(dst_layer);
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
