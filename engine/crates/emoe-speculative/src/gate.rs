//! Dynamic cache-aware draft-length `K` gate with hysteresis and queue-pressure clamping.

use crate::cost_model::{CostParams, StepConditions};

#[derive(Debug, Clone, Copy)]
pub struct GateInputs {
    /// Fraction of requested experts hitting Tier 0 VRAM (`0.0..=1.0`).
    pub estimated_vram_hit_rate: f64,
    /// Fraction of requested experts hitting Tier 1 RAM (`0.0..=1.0 - vram`).
    pub estimated_ram_hit_rate: f64,
    /// Prefetch overlap coverage (`0.0..=1.0`).
    pub prefetch_coverage: f64,
    /// EWMA per-draft-token acceptance rate (`0.0..=1.0`).
    pub ewma_accept_rate: f64,
    /// Normalized NVMe queue pressure (`0.0..=1.0`).
    pub nvme_queue_pressure: f64,
}

#[derive(Debug, Clone)]
pub struct GateConfig {
    /// Hysteresis: require at least this speedup ratio over `K=0` before enabling `K>=1`.
    pub min_speedup_ratio: f64,
    /// Queue pressure above which speculative drafting is immediately gated down to `K=0`.
    pub queue_pressure_cutoff: f64,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_speedup_ratio: 1.03,
            queue_pressure_cutoff: 0.90,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GateDecision {
    pub chosen_k: u32,
    pub predicted_tok_s: f64,
    pub baseline_k0_tok_s: f64,
    pub predicted_speedup: f64,
    pub reason: &'static str,
}

/// Cache-aware speculative decoding gate dynamically choosing `K in 0..=K_max`.
#[derive(Debug, Clone)]
pub struct SpeculativeGate {
    params: CostParams,
    cfg: GateConfig,
}

impl SpeculativeGate {
    pub fn new(params: CostParams, cfg: GateConfig) -> Self {
        Self { params, cfg }
    }

    pub fn params(&self) -> &CostParams {
        &self.params
    }

    /// Computes a miss-risk-adjusted speedup threshold anchored at `cfg.min_speedup_ratio`.
    /// Relaxes hysteresis slightly when VRAM/RAM-hot and uncongested so borderline positive
    /// steps are not gated down unnecessarily, while tightening the margin as NVMe miss rate
    /// and queue pressure rise to keep cold/adversarial workloads safely at `K=0`.
    fn effective_min_speedup_ratio(&self, inputs: GateInputs) -> f64 {
        if self.cfg.min_speedup_ratio <= 1.0 {
            return self.cfg.min_speedup_ratio;
        }
        let h0 = inputs.estimated_vram_hit_rate.clamp(0.0, 1.0);
        let h1 = inputs.estimated_ram_hit_rate.clamp(0.0, 1.0 - h0);
        let h2 = (1.0 - h0 - h1).max(0.0);
        let q = inputs.nvme_queue_pressure.clamp(0.0, 1.0);

        let risk = (h2 * (1.0 + q)).clamp(0.0, 1.0);
        let base_margin = self.cfg.min_speedup_ratio - 1.0;
        let scale = (0.25 + 3.0 * risk).clamp(0.25, 2.50);
        1.0 + base_margin * scale
    }

    pub fn choose_draft_len(&self, inputs: GateInputs) -> GateDecision {
        let cov_ram = (inputs.prefetch_coverage * 0.90).clamp(0.0, 0.90);
        let cov_nvme = (inputs.prefetch_coverage * 0.60).clamp(0.0, 0.65);

        let cond = StepConditions {
            h0_vram: inputs.estimated_vram_hit_rate,
            h1_ram: inputs.estimated_ram_hit_rate,
            prefetch_cov_ram: cov_ram,
            prefetch_cov_nvme: cov_nvme,
            tau: inputs.ewma_accept_rate,
            queue_pressure: inputs.nvme_queue_pressure,
        };
        let k0_tok_s = self.params.expected_tok_s(0, &cond);

        if inputs.nvme_queue_pressure >= self.cfg.queue_pressure_cutoff {
            return GateDecision {
                chosen_k: 0,
                predicted_tok_s: k0_tok_s,
                baseline_k0_tok_s: k0_tok_s,
                predicted_speedup: 1.0,
                reason: "nvme_queue_saturated",
            };
        }

        let mut best_k = 0u32;
        let mut best_tok_s = k0_tok_s;

        for k in 1..=self.params.k_max {
            let tps = self.params.expected_tok_s(k, &cond);
            if tps > best_tok_s {
                best_tok_s = tps;
                best_k = k;
            }
        }

        let ratio = if k0_tok_s > 0.0 {
            best_tok_s / k0_tok_s
        } else {
            1.0
        };
        let min_ratio = self.effective_min_speedup_ratio(inputs);

        if best_k > 0 && ratio >= min_ratio {
            GateDecision {
                chosen_k: best_k,
                predicted_tok_s: best_tok_s,
                baseline_k0_tok_s: k0_tok_s,
                predicted_speedup: ratio,
                reason: "cache_hot_speedup",
            }
        } else {
            GateDecision {
                chosen_k: 0,
                predicted_tok_s: k0_tok_s,
                baseline_k0_tok_s: k0_tok_s,
                predicted_speedup: 1.0,
                reason: if best_k == 0 {
                    "cold_miss_penalty"
                } else {
                    "below_hysteresis"
                },
            }
        }
    }
}
