//! Simulator configuration and workload selector.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    ZipfMarkov,
    PhaseShift,
    UniformAdversarial,
}

impl WorkloadKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZipfMarkov => "zipf-markov",
            Self::PhaseShift => "phase-shift",
            Self::UniformAdversarial => "uniform-adversarial",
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
            other => Err(format!(
                "unknown workload '{other}' (expected zipf-markov, phase-shift, or uniform-adversarial)"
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
    pub enable_real_io: bool,
    pub seed: u64,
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
            enable_real_io: true,
            seed: 42,
        }
    }
}
