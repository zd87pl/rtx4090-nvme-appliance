//! Cache-aware speculative decoding draft-length `K` gate and baseline comparison.

pub mod compare;
pub mod cost_model;
pub mod gate;

pub use compare::{compare_strategies, ComparisonReport, StrategyMetrics, TraceStep};
pub use cost_model::{CostParams, StepConditions};
pub use gate::{GateConfig, GateDecision, GateInputs, SpeculativeGate};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gates_down_to_k0_on_cold_nvme_misses_and_beats_naive_mtp() {
        let params = CostParams::rtx4090_frontier_moe();
        let cfg = GateConfig::default();
        let gate = SpeculativeGate::new(params.clone(), cfg.clone());

        // Cold trace: mostly NVMe misses -> naive MTP (K=3) regresses significantly.
        let cold_decision = gate.choose_draft_len(GateInputs {
            estimated_vram_hit_rate: 0.15,
            estimated_ram_hit_rate: 0.25,
            prefetch_coverage: 0.10,
            ewma_accept_rate: 0.65,
            nvme_queue_pressure: 0.5,
        });
        assert_eq!(
            cold_decision.chosen_k, 0,
            "expected K=0 on cold NVMe misses"
        );

        let cold_trace = vec![
            TraceStep {
                vram_hit_rate: 0.15,
                ram_hit_rate: 0.25,
                prefetch_coverage: 0.10,
                accept_rate: 0.65,
                nvme_queue_pressure: 0.5,
            };
            50
        ];
        let rep = compare_strategies(&cold_trace, &params, &cfg, 3);
        assert!(
            rep.naive_mtp.tok_s < rep.standard.tok_s * 0.85,
            "expected naive MTP slowdown on cold NVMe, got {} vs {}",
            rep.naive_mtp.tok_s,
            rep.standard.tok_s
        );
        assert!(rep.adaptive.tok_s >= rep.standard.tok_s * 0.999);
        assert!(rep.adaptive.speedup_vs_naive_mtp > 1.15);
    }

    #[test]
    fn unlocks_positive_k_when_vram_hit_rate_is_high() {
        let params = CostParams::rtx4090_frontier_moe();
        let gate = SpeculativeGate::new(params, GateConfig::default());
        let hot = gate.choose_draft_len(GateInputs {
            estimated_vram_hit_rate: 0.96,
            estimated_ram_hit_rate: 0.04,
            prefetch_coverage: 0.80,
            ewma_accept_rate: 0.82,
            nvme_queue_pressure: 0.05,
        });
        assert!(hot.chosen_k >= 1, "expected K>=1 when hot, got {:?}", hot);
        assert!(hot.predicted_speedup > 1.10);
    }

    #[test]
    fn queue_pressure_forces_k0() {
        let params = CostParams::rtx4090_frontier_moe();
        let gate = SpeculativeGate::new(params, GateConfig::default());
        let d = gate.choose_draft_len(GateInputs {
            estimated_vram_hit_rate: 0.95,
            estimated_ram_hit_rate: 0.05,
            prefetch_coverage: 0.9,
            ewma_accept_rate: 0.9,
            nvme_queue_pressure: 0.95,
        });
        assert_eq!(d.chosen_k, 0);
        assert_eq!(d.reason, "nvme_queue_saturated");
    }
}
