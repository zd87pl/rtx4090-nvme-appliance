//! Trace replay comparing Standard (K=0), Naive MTP (fixed K=3), and Cache-Aware Adaptive.

use crate::cost_model::CostParams;
use crate::gate::{GateConfig, GateInputs, SpeculativeGate};

/// One decoded trace observation fed identically to all three speculative policies.
#[derive(Debug, Clone, Copy)]
pub struct TraceStep {
    pub vram_hit_rate: f64,
    pub ram_hit_rate: f64,
    pub prefetch_coverage: f64,
    pub accept_rate: f64,
    pub nvme_queue_pressure: f64,
}

#[derive(Debug, Clone)]
pub struct StrategyMetrics {
    pub name: &'static str,
    pub avg_k: f64,
    pub total_tokens: f64,
    pub total_time_ms: f64,
    pub tok_s: f64,
    pub relative_nvme_reads: f64,
    pub speedup_vs_standard: f64,
    pub speedup_vs_naive_mtp: f64,
}

#[derive(Debug, Clone)]
pub struct ComparisonReport {
    pub standard: StrategyMetrics,
    pub naive_mtp: StrategyMetrics,
    pub adaptive: StrategyMetrics,
    pub adaptive_gated_to_zero_frac: f64,
}

/// Replay `trace` through Standard (`K=0`), Naive MTP (fixed `naive_k`), and Cache-Aware Adaptive.
pub fn compare_strategies(
    trace: &[TraceStep],
    params: &CostParams,
    gate_cfg: &GateConfig,
    naive_k: u32,
) -> ComparisonReport {
    let gate = SpeculativeGate::new(params.clone(), gate_cfg.clone());

    let run = |mode: u8| -> (f64, f64, f64, f64, usize) {
        let mut sum_k = 0.0;
        let mut sum_tok = 0.0;
        let mut sum_ms = 0.0;
        let mut sum_nvme_reads = 0.0;
        let mut zero_steps = 0usize;

        for step in trace {
            let k = match mode {
                0 => 0,
                1 => naive_k,
                _ => {
                    gate.choose_draft_len(GateInputs {
                        estimated_vram_hit_rate: step.vram_hit_rate,
                        estimated_ram_hit_rate: step.ram_hit_rate,
                        prefetch_coverage: step.prefetch_coverage,
                        ewma_accept_rate: step.accept_rate,
                        nvme_queue_pressure: step.nvme_queue_pressure,
                    })
                    .chosen_k
                }
            };
            if k == 0 {
                zero_steps += 1;
            }
            let cov_ram = (step.prefetch_coverage * 0.90).clamp(0.0, 0.90);
            let cov_nvme = (step.prefetch_coverage * 0.60).clamp(0.0, 0.65);
            let accepted = CostParams::expected_accepted_tokens(k, step.accept_rate);
            let lat_ms = params.expected_step_latency_ms(
                k,
                step.vram_hit_rate,
                step.ram_hit_rate,
                cov_ram,
                cov_nvme,
                step.nvme_queue_pressure,
            );
            let nvme_frac = (1.0 - step.vram_hit_rate - step.ram_hit_rate).max(0.0);
            let nvme_reads =
                f64::from(params.num_layers) * params.expected_distinct_experts(k) * nvme_frac;

            sum_k += f64::from(k);
            sum_tok += accepted;
            sum_ms += lat_ms;
            sum_nvme_reads += nvme_reads;
        }
        (sum_k, sum_tok, sum_ms, sum_nvme_reads, zero_steps)
    };

    let n = trace.len().max(1) as f64;
    let (sk0, st0, sm0, sn0, _) = run(0);
    let (sk1, st1, sm1, sn1, _) = run(1);
    let (sk2, st2, sm2, sn2, z2) = run(2);

    let tps0 = if sm0 > 0.0 { st0 * 1000.0 / sm0 } else { 0.0 };
    let tps1 = if sm1 > 0.0 { st1 * 1000.0 / sm1 } else { 0.0 };
    let tps2 = if sm2 > 0.0 { st2 * 1000.0 / sm2 } else { 0.0 };
    let norm_nvme = sn0.max(1e-9);

    let mk = |name: &'static str, sk: f64, st: f64, sm: f64, sn: f64, tps: f64| StrategyMetrics {
        name,
        avg_k: sk / n,
        total_tokens: st,
        total_time_ms: sm,
        tok_s: tps,
        relative_nvme_reads: sn / norm_nvme,
        speedup_vs_standard: if tps0 > 0.0 { tps / tps0 } else { 1.0 },
        speedup_vs_naive_mtp: if tps1 > 0.0 { tps / tps1 } else { 1.0 },
    };

    ComparisonReport {
        standard: mk("standard-k0", sk0, st0, sm0, sn0, tps0),
        naive_mtp: mk("naive-mtp", sk1, st1, sm1, sn1, tps1),
        adaptive: mk("cache-aware-adaptive", sk2, st2, sm2, sn2, tps2),
        adaptive_gated_to_zero_frac: z2 as f64 / n,
    }
}
