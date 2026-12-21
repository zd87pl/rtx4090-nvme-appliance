//! Simulator configuration and workload selector.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use crate::hw_profile::HardwareProfile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    ZipfMarkov,
    PhaseShift,
    UniformAdversarial,
    Trace,
}

impl WorkloadKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZipfMarkov => "zipf-markov",
            Self::PhaseShift => "phase-shift",
            Self::UniformAdversarial => "uniform-adversarial",
            Self::Trace => "trace",
        }
    }
}

impl fmt::Display for WorkloadKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WorkloadKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "zipf-markov" | "zipf" | "markov" => Ok(Self::ZipfMarkov),
            "phase-shift" | "phase" => Ok(Self::PhaseShift),
            "uniform-adversarial" | "uniform" | "adversarial" => Ok(Self::UniformAdversarial),
            "trace" | "router-trace" => Ok(Self::Trace),
            other => Err(format!(
                "unknown workload '{other}' (expected zipf-markov, phase-shift, uniform-adversarial, or trace)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SimConfig {
    pub model_path: Option<PathBuf>,
    pub workload: WorkloadKind,
    pub tokens: usize,
    pub num_layers: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub vram_ratio: f64,
    pub ram_ratio: f64,
    pub vram_bw_gbps: f64,
    pub pcie_bw_gbps: f64,
    pub nvme_bw_gbps: f64,
    pub sim_slab_bytes: u64,
    pub staging_bytes: usize,
    pub enable_prefetch: bool,
    pub lookahead_window: usize,
    pub enable_real_io: bool,
    pub seed: u64,
    /// Optional path to a calibrated [`HardwareProfile`] JSON file (opt-in; `None` keeps exact default constants).
    pub hw_profile_path: Option<PathBuf>,
    /// Optional pre-loaded [`HardwareProfile`] (takes precedence over `hw_profile_path`).
    pub hw_profile: Option<HardwareProfile>,
    /// Optional path to a router-trace JSONL file for real MoE activation replay (opt-in).
    pub trace_path: Option<PathBuf>,
    /// Optional explicit `(max_layers, max_experts)` bounds when validating `trace_path` without `--model`.
    pub trace_bounds: Option<(u32, u32)>,
    /// Optional cap on replayed tokens when `trace_path` is used (`None` replays the full trace).
    pub trace_limit_tokens: Option<usize>,
    /// Opt-in live MFlashKV 4 KiB KV-tier + shared VRAM/RAM pool budget simulation.
    /// Defaults to `false` to preserve the `v2-tuned` MoE-only ratchet baseline.
    pub enable_kv_tier: bool,
    /// Initial fraction of total VRAM pool allocated to KV cache when `enable_kv_tier` is true.
    pub kv_vram_ratio: f64,
    /// Initial fraction of total RAM pool allocated to KV cache when `enable_kv_tier` is true.
    pub kv_ram_ratio: f64,
    /// Number of prefix tokens warmed into KV VRAM prior to decode when `enable_kv_tier` is true.
    pub kv_prefill_tokens: u64,
    /// Initial virtual context length (tokens) registered per session when `enable_kv_tier` is true.
    pub kv_context_tokens: u64,
    /// Number of KV attention heads for the `.ekv` page layout.
    pub kv_heads: u32,
    /// Attention head dimension for the `.ekv` page layout.
    pub kv_head_dim: u32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            workload: WorkloadKind::ZipfMarkov,
            tokens: 128,
            num_layers: 32,
            num_experts: 64,
            top_k: 4,
            vram_ratio: 0.25,
            ram_ratio: 0.45,
            vram_bw_gbps: 1008.0,
            pcie_bw_gbps: 25.0,
            nvme_bw_gbps: 7.0,
            sim_slab_bytes: 8 * 1024 * 1024,
            staging_bytes: 64 * 1024 * 1024,
            enable_prefetch: true,
            lookahead_window: 2,
            enable_real_io: true,
            seed: 42,
            hw_profile_path: None,
            hw_profile: None,
            trace_path: None,
            trace_bounds: None,
            trace_limit_tokens: None,
            enable_kv_tier: false,
            kv_vram_ratio: 0.15,
            kv_ram_ratio: 0.15,
            kv_prefill_tokens: 64,
            kv_context_tokens: 256,
            kv_heads: 2,
            kv_head_dim: 64,
        }
    }
}
