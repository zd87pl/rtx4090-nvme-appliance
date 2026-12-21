//! Online `L -> L+1` routing transition predictor with exponential decay, pruning,
//! and marginal fallback.

use std::collections::HashMap;

use emoe_format::TransitionPrior;

/// Decayed entries below this threshold are pruned to prevent unbounded `O(L * E^2)` growth.
pub const DEFAULT_PRUNE_EPS: f32 = 1e-3;

/// Predicts layer `L+1` expert activations given layer `L` active experts.
pub trait RouterPredictor: Send {
    fn predict_next(&self, layer: u32, active: &[u32], top_n: usize) -> Vec<(u32, f32)>;

    /// Predict next-layer activations given probability-weighted active experts at `layer`
    /// (used for chained multi-layer lookahead `W = 2..3`).
    fn predict_next_weighted(
        &self,
        layer: u32,
        weighted_active: &[(u32, f32)],
        top_n: usize,
    ) -> Vec<(u32, f32)> {
        let active: Vec<u32> = weighted_active.iter().map(|&(e, _)| e).collect();
        self.predict_next(layer, &active, top_n)
    }

    fn observe(&mut self, src_layer: u32, src_active: &[u32], dst_layer: u32, dst_active: &[u32]);
    fn seed_priors(&mut self, priors: &[TransitionPrior]);
}

/// Sparse online transition matrix `(src_layer, src_expert) -> (dst_expert -> decayed_count)`.
pub struct TransitionMatrixPredictor {
    transitions: HashMap<(u32, u32), HashMap<u32, f32>>,
    src_totals: HashMap<(u32, u32), f32>,
    /// Per-destination-layer marginal frequency fallback when a `(layer, expert)` pair is unseen.
    marginals: HashMap<u32, HashMap<u32, f32>>,
    marginal_totals: HashMap<u32, f32>,
    decay: f32,
    prune_eps: f32,
}

impl Default for TransitionMatrixPredictor {
    fn default() -> Self {
        Self::new(0.995)
    }
}

impl TransitionMatrixPredictor {
    pub fn new(decay: f32) -> Self {
        Self::with_prune_eps(decay, DEFAULT_PRUNE_EPS)
    }

    pub fn with_prune_eps(decay: f32, prune_eps: f32) -> Self {
        Self {
            transitions: HashMap::new(),
            src_totals: HashMap::new(),
            marginals: HashMap::new(),
            marginal_totals: HashMap::new(),
            decay: decay.clamp(0.5, 1.0),
            prune_eps: prune_eps.max(0.0),
        }
    }

    /// Total live `(src_layer, src_expert, dst_expert)` transition cells currently stored.
    pub fn transition_entry_count(&self) -> usize {
        self.transitions.values().map(HashMap::len).sum()
    }

    /// Total live destination marginal cells currently stored.
    pub fn marginal_entry_count(&self) -> usize {
        self.marginals.values().map(HashMap::len).sum()
    }

    /// Current denominator stored for `(src_layer, src_expert)`, if any.
    pub fn source_total(&self, src_layer: u32, src_expert: u32) -> f32 {
        self.src_totals
            .get(&(src_layer, src_expert))
            .copied()
            .unwrap_or(0.0)
    }

    pub fn decay_layer(&mut self, src_layer: u32) {
        self.decay_pair(src_layer, src_layer.saturating_add(1));
    }

    /// Decay source transition rows for `src_layer` and destination marginals for `dst_layer`,
    /// pruning entries that fall below `prune_eps` to keep memory bounded.
    pub fn decay_pair(&mut self, src_layer: u32, dst_layer: u32) {
        let d = self.decay;
        let eps = self.prune_eps;

        self.transitions.retain(|&(l, _), map| {
            if l == src_layer {
                map.retain(|_, v| {
                    *v *= d;
                    *v >= eps
                });
                !map.is_empty()
            } else {
                true
            }
        });
        self.src_totals.retain(|&(l, e), tot| {
            if l == src_layer {
                *tot *= d;
                *tot >= eps && self.transitions.contains_key(&(l, e))
            } else {
                true
            }
        });

        let mut drop_marg = false;
        if let Some(m) = self.marginals.get_mut(&dst_layer) {
            m.retain(|_, v| {
                *v *= d;
                *v >= eps
            });
            drop_marg = m.is_empty();
        }
        if drop_marg {
            self.marginals.remove(&dst_layer);
        }
        if let Some(mt) = self.marginal_totals.get_mut(&dst_layer) {
            *mt *= d;
            if *mt < eps || drop_marg {
                self.marginal_totals.remove(&dst_layer);
            }
        }
    }

    fn predict_weighted_impl(
        &self,
        layer: u32,
        weighted_active: &[(u32, f32)],
        top_n: usize,
        fallback_dst_layer: u32,
    ) -> Vec<(u32, f32)> {
        if top_n == 0 || weighted_active.is_empty() {
            return Vec::new();
        }

        let mut scores: HashMap<u32, f32> = HashMap::new();
        let mut matched_sources = 0usize;

        for &(src, weight) in weighted_active {
            let w = weight.clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            if let (Some(row), Some(&total)) = (
                self.transitions.get(&(layer, src)),
                self.src_totals.get(&(layer, src)),
            ) {
                if total > 1e-6 {
                    matched_sources += 1;
                    for (&dst, &cnt) in row {
                        let p = (w * (cnt / total)).clamp(0.0, 1.0);
                        let entry = scores.entry(dst).or_insert(0.0);
                        // Combined probability: P(dst in active_next) ~ 1 - prod(1 - w_i * p_i).
                        *entry = 1.0 - (1.0 - *entry) * (1.0 - p);
                    }
                }
            }
        }

        // Marginal fallback when no transition stats exist yet for active experts.
        if matched_sources == 0 {
            if let (Some(marg), Some(&tot)) = (
                self.marginals.get(&fallback_dst_layer),
                self.marginal_totals.get(&fallback_dst_layer),
            ) {
                if tot > 1e-6 {
                    for (&dst, &cnt) in marg {
                        scores.insert(dst, (cnt / tot).clamp(0.0, 1.0));
                    }
                }
            }
        }

        let mut ranked: Vec<(u32, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_n);
        ranked
    }
}

impl RouterPredictor for TransitionMatrixPredictor {
    fn predict_next(&self, layer: u32, active: &[u32], top_n: usize) -> Vec<(u32, f32)> {
        let weighted: Vec<(u32, f32)> = active.iter().map(|&e| (e, 1.0)).collect();
        self.predict_weighted_impl(layer, &weighted, top_n, layer.saturating_add(1))
    }

    fn predict_next_weighted(
        &self,
        layer: u32,
        weighted_active: &[(u32, f32)],
        top_n: usize,
    ) -> Vec<(u32, f32)> {
        self.predict_weighted_impl(layer, weighted_active, top_n, layer.saturating_add(1))
    }

    fn observe(&mut self, src_layer: u32, src_active: &[u32], dst_layer: u32, dst_active: &[u32]) {
        self.decay_pair(src_layer, dst_layer);

        for &src in src_active {
            let row = self.transitions.entry((src_layer, src)).or_default();
            let mut inc = 0.0f32;
            for &dst in dst_active {
                *row.entry(dst).or_insert(0.0) += 1.0;
                inc += 1.0;
            }
            // Keep denominator aligned to event count so conditional P(dst | src) sums properly
            // when top_k >= 1.
            let denom_inc = if inc > 0.0 { 1.0 } else { 0.0 };
            *self.src_totals.entry((src_layer, src)).or_insert(0.0) += denom_inc;
        }

        let marg = self.marginals.entry(dst_layer).or_default();
        for &dst in dst_active {
            *marg.entry(dst).or_insert(0.0) += 1.0;
        }
        *self.marginal_totals.entry(dst_layer).or_insert(0.0) += dst_active.len() as f32;
    }

    fn seed_priors(&mut self, priors: &[TransitionPrior]) {
        let seed_weight = 10.0f32;
        let mut grouped: HashMap<(u32, u32), (f32, f32)> = HashMap::new();

        for p in priors {
            let prob = p.prob();
            let w = prob * seed_weight;
            if w <= 0.0 || !w.is_finite() {
                continue;
            }
            let row = self
                .transitions
                .entry((p.src_layer, p.src_expert))
                .or_default();
            *row.entry(p.dst_expert).or_insert(0.0) += w;
            let acc = grouped
                .entry((p.src_layer, p.src_expert))
                .or_insert((0.0, 0.0));
            acc.0 += prob;
            acc.1 += w;

            let dst_layer = p.src_layer.saturating_add(1);
            let marg = self.marginals.entry(dst_layer).or_default();
            *marg.entry(p.dst_expert).or_insert(0.0) += w;
            *self.marginal_totals.entry(dst_layer).or_insert(0.0) += w;
        }

        // Preserve live counts instead of clobbering `*tot` upward to `seed_weight`:
        // - For fresh sources (`old_tot <= 0`), anchor denominator at `seed_weight * sum_p.max(1.0)`
        //   so single-prior probabilities remain calibrated in `[0, 1]`.
        // - For live sources (`old_tot > 0`), add only the seeded weight mass `sum_w`.
        for (src_key, (sum_p, sum_w)) in grouped {
            let tot = self.src_totals.entry(src_key).or_insert(0.0);
            if *tot <= 1e-6 {
                *tot = sum_w.max(sum_p.max(1.0) * seed_weight);
            } else {
                *tot += sum_w;
            }
        }
    }
}
