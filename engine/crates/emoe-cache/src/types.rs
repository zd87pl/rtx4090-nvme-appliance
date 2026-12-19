//! Core identifiers, tier enums, metadata, and cache configuration.

use std::fmt;

/// Unique identifier for one MoE expert slab `(layer, expert)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertId {
    pub layer: u32,
    pub expert: u32,
}

impl ExpertId {
    pub const fn new(layer: u32, expert: u32) -> Self {
        Self { layer, expert }
    }
}

impl fmt::Display for ExpertId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L{}E{}", self.layer, self.expert)
    }
}

/// Storage hierarchy tier from fastest to largest.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    Vram = 0,
    Ram = 1,
    Nvme = 2,
}

impl Tier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::Ram => "ram",
            Self::Nvme => "nvme",
        }
    }
}

/// Backing metadata describing an expert slab in Tier 2 (NVMe `.emoe`).
#[derive(Debug, Clone, Copy)]
pub struct ExpertMeta {
    pub size_bytes: u64,
    pub file_offset: u64,
    pub quant_type: u32,
}

/// Cache sizing and policy parameters.
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Tier 0 VRAM budget in bytes (e.g., 16-18 GiB after KV cache & dense weights on a 24 GB 4090).
    pub vram_budget_bytes: u64,
    /// Tier 1 RAM budget in bytes (e.g., 96-112 GiB on a 128 GB host).
    pub ram_budget_bytes: u64,
    /// Maximum fraction of VRAM reserved for decayed-frequency pinned experts (`0.0..=0.9`).
    pub pin_ratio: f64,
    /// Decayed access frequency threshold required to promote an expert into the pinned VRAM region.
    pub pin_min_hits: u32,
    /// Every `decay_interval` accesses, multiply all frequency scores by `decay_factor`.
    pub decay_interval: u64,
    /// Exponential decay multiplier in `(0.0, 1.0)`.
    pub decay_factor: f64,
    /// Fraction of Tier 1 RAM SLRU allocated to the protected segment (`0.1..=0.9`).
    pub ram_protected_ratio: f64,
    /// Track zero-copy pinned host slot reuse when promoting RAM -> VRAM.
    pub enable_zero_copy_ram_slots: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            vram_budget_bytes: 16 * 1024 * 1024 * 1024,
            ram_budget_bytes: 96 * 1024 * 1024 * 1024,
            pin_ratio: 0.40,
            pin_min_hits: 3,
            decay_interval: 256,
            decay_factor: 0.5,
            ram_protected_ratio: 0.50,
            enable_zero_copy_ram_slots: true,
        }
    }
}
