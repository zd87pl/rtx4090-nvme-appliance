//! Online `L -> L+1` routing transition predictor with exponential decay and marginal fallback.

use std::collections::HashMap;

use emoe_format::TransitionPrior;

/// Predicts layer `L+1` expert activations given layer `L` active experts.
pub trait RouterPredictor: Send {
    fn predict_next(&self, layer: u32, active: &[u32], top_n: usize) -> Vec<(u32, f32)>;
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
}

impl Default for TransitionMatrixPredictor {
    fn default() -> Self {
        Self::new(0.995)
    }
}

impl TransitionMatrixPredictor {
    pub fn new(decay: f32) -> Self {
        Self {
            transitions: HashMap::new(),
            src_totals: HashMap::new(),
            marginals: HashMap::new(),
            marginal_totals: HashMap::new(),
            decay: decay.clamp(0.5, 1.0),
        }
    }

    pub fn decay_layer(&mut self, src_layer: u32) {
        let d = self.decay;
        for (&(l, _), map) in &mut self.transitions {
            if l == src_layer {
                for v in map.values_mut() {
                    *v *= d;
                }
            }
        }
        for (&(l, _), tot) in &mut self.src_totals {
            if l == src_layer {
                *tot *= d;
            }
        }
        let dst_layer = src_layer + 1;
        if let Some(m) = self.marginals.get_mut(&dst_layer) {
            for v in m.values_mut() {
                *v *= d;
            }
        }
        if let Some(mt) = self.marginal_totals.get_mut(&dst_layer) {
            *mt *= d;
        }
    }
}

impl RouterPredictor for TransitionMatrixPredictor {
    fn predict_next(&self, layer: u32, active: &[u32], top_n: usize) -> Vec<(u32, f32)> {
        if top_n == 0 {
            return Vec::new();
        }

        let mut scores: HashMap<u32, f32> = HashMap::new();
        let mut matched_sources = 0usize;

        for &src in active {
            if let (Some(row), Some(&total)) = (
                self.transitions.get(&(layer, src)),
                self.src_totals.get(&(layer, src)),
            ) {
                if total > 1e-6 {
                    matched_sources += 1;
                    for (&dst, &cnt) in row {
                        let p = cnt / total;
                        let entry = scores.entry(dst).or_insert(0.0);
                        // Combined probability: P(dst in active_next) ~ 1 - prod(1 - p_i).
                        *entry = 1.0 - (1.0 - *entry) * (1.0 - p.clamp(0.0, 1.0));
                    }
                }
            }
        }

        // Marginal fallback when no transition stats exist yet for active experts.
        if matched_sources == 0 {
            let dst_layer = layer + 1;
            if let (Some(marg), Some(&tot)) = (
                self.marginals.get(&dst_layer),
                self.marginal_totals.get(&dst_layer),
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

    fn observe(&mut self, src_layer: u32, src_active: &[u32], dst_layer: u32, dst_active: &[u32]) {
        self.decay_layer(src_layer);

        for &src in src_active {
            let row = self.transitions.entry((src_layer, src)).or_default();
            let mut inc = 0.0f32;
            for &dst in dst_active {
                *row.entry(dst).or_insert(0.0) += 1.0;
                inc += 1.0;
            }
            // Keep denominator aligned to event count so conditional P(dst | src) sums properly
            // when top_k >= 1. Using max(1, dst_active.len()) normalizes single-target probability.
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
        for p in priors {
            let w = p.prob() * seed_weight;
            if w <= 0.0 {
                continue;
            }
            let row = self
                .transitions
                .entry((p.src_layer, p.src_expert))
                .or_default();
            *row.entry(p.dst_expert).or_insert(0.0) += w;
            let tot = self
                .src_totals
                .entry((p.src_layer, p.src_expert))
                .or_insert(0.0);
            *tot = (*tot).max(seed_weight);
            let marg = self.marginals.entry(p.src_layer + 1).or_default();
            *marg.entry(p.dst_expert).or_insert(0.0) += w;
            *self.marginal_totals.entry(p.src_layer + 1).or_insert(0.0) += w;
        }
    }
}
