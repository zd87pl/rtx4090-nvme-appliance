//! Analytical cost model for MoE speculative decoding across VRAM/RAM/NVMe tiers.

/// Calibrated hardware and model cost parameters for RTX 4090 + 128 GB RAM + NVMe.
#[derive(Debug, Clone)]
pub struct CostParams {
    /// Non-MoE dense + attention base step time in ms for a single token (`K = 0`).
    pub t_dense_base_ms: f64,
    /// Marginal dense/attention compute per extra speculative draft token in ms.
    pub t_dense_per_extra_tok_ms: f64,
    /// Per-expert execution latency when resident in Tier 0 VRAM (ms).
    pub t_vram_expert_ms: f64,
    /// Per-expert PCIe 4.0 x16 H2D transfer cost when hitting Tier 1 RAM (ms).
    pub t_pcie_expert_ms: f64,
    /// Per-expert NVMe read + H2D cost when missing to Tier 2 NVMe (ms).
    pub t_nvme_expert_ms: f64,
    pub num_layers: u32,
    pub top_k: u32,
    /// Cross-token expert diversity factor in `(0.0, 1.0]`:
    /// `0.0` = identical experts across draft tokens, `1.0` = fully disjoint experts.
    pub expert_overlap_gamma: f64,
    pub k_max: u32,
}

impl CostParams {
    /// Representative DeepSeek-V4.1-Flash / frontier ~552B MoE profile on RTX 4090 + Gen4 NVMe.
    pub fn rtx4090_frontier_moe() -> Self {
        Self {
            t_dense_base_ms: 8.0,
            t_dense_per_extra_tok_ms: 1.8,
            // ~10 MB Q4 slab: 1008 GB/s VRAM (~0.010 ms), 25 GB/s PCIe (~0.40 ms), 7 GB/s NVMe (~1.43 ms)
            t_vram_expert_ms: 0.015,
            t_pcie_expert_ms: 0.42,
            t_nvme_expert_ms: 1.60,
            num_layers: 40,
            top_k: 6,
            expert_overlap_gamma: 0.72,
            k_max: 4,
        }
    }

    /// Expected distinct experts touched per layer for batch size `B = K + 1`.
    pub fn expected_distinct_experts(&self, k: u32) -> f64 {
        let gamma = self.expert_overlap_gamma.clamp(0.0, 1.0);
        f64::from(self.top_k) * (1.0 + gamma * f64::from(k))
    }

    /// Expected accepted tokens per verification step given per-draft acceptance probability `tau`.
    pub fn expected_accepted_tokens(k: u32, tau: f64) -> f64 {
        let t = tau.clamp(0.0, 1.0);
        if (1.0 - t).abs() < 1e-9 {
            return f64::from(k + 1);
        }
        (1.0 - t.powi((k + 1) as i32)) / (1.0 - t)
    }

    /// Expected verification step latency (ms) given joint tier probabilities `h0, h1, h2 = 1-h0-h1`.
    pub fn expected_step_latency_ms(
        &self,
        k: u32,
        h0_vram: f64,
        h1_ram: f64,
        prefetch_cov_ram: f64,
        prefetch_cov_nvme: f64,
        queue_pressure: f64,
    ) -> f64 {
        let h0 = h0_vram.clamp(0.0, 1.0);
        let h1 = h1_ram.clamp(0.0, 1.0 - h0);
        let h2 = (1.0 - h0 - h1).max(0.0);
        let c_ram = prefetch_cov_ram.clamp(0.0, 0.95);
        let c_nvme = prefetch_cov_nvme.clamp(0.0, 0.95);
        let q = queue_pressure.clamp(0.0, 1.0);

        let t_dense = self.t_dense_base_ms + self.t_dense_per_extra_tok_ms * f64::from(k);
        let experts = f64::from(self.num_layers) * self.expected_distinct_experts(k);
        let per_expert_ms = h0 * self.t_vram_expert_ms
            + h1 * (1.0 - c_ram) * self.t_pcie_expert_ms
            + h2 * (1.0 - c_nvme) * (1.0 + q) * self.t_nvme_expert_ms;

        t_dense + experts * per_expert_ms
    }

    /// Expected effective decode throughput in tokens/sec.
    pub fn expected_tok_s(&self, k: u32, cond: &StepConditions) -> f64 {
        let lat_ms = self.expected_step_latency_ms(
            k,
            cond.h0_vram,
            cond.h1_ram,
            cond.prefetch_cov_ram,
            cond.prefetch_cov_nvme,
            cond.queue_pressure,
        );
        if lat_ms <= 0.0 {
            return 0.0;
        }
        Self::expected_accepted_tokens(k, cond.tau) * (1000.0 / lat_ms)
    }
}

/// Runtime tier hit rates and acceptance conditions passed into [`CostParams::expected_tok_s`].
#[derive(Debug, Clone, Copy)]
pub struct StepConditions {
    pub h0_vram: f64,
    pub h1_ram: f64,
    pub prefetch_cov_ram: f64,
    pub prefetch_cov_nvme: f64,
    pub tau: f64,
    pub queue_pressure: f64,
}
