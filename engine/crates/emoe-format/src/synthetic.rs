//! Deterministic synthetic MoE `.emoe` generator (SplitMix64 PRNG, zero external crates).

use std::path::Path;

use crate::header::{EmoeHeader, EmoeHeaderConfig, QuantType, DEFAULT_ALIGNMENT};
use crate::slab::TransitionPrior;
use crate::writer::EmoeWriter;
use crate::FormatError;

/// Deterministic SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }

    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let mut i = 0;
        while i < dst.len() {
            let v = self.next_u64().to_le_bytes();
            let take = (dst.len() - i).min(8);
            dst[i..i + take].copy_from_slice(&v[..take]);
            i += take;
        }
    }
}

/// Parameters controlling synthetic `.emoe` archive generation.
#[derive(Debug, Clone)]
pub struct SyntheticModelConfig {
    pub model_name: String,
    pub num_layers: u32,
    pub num_experts_per_layer: u32,
    pub top_k: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub quant_type: QuantType,
    /// Optional explicit payload size per expert slab (defaults to SwiGLU gate+up+down estimate).
    pub slab_bytes_override: Option<usize>,
    /// If true, emit mixed quantization (`Q8_0` for expert 0..num_experts/8, `quant_type` for rest).
    pub mixed_quant: bool,
    /// Emit Markov router transition priors (~72% predictability) into the `.emoe` file.
    pub include_router_priors: bool,
    pub alignment: u64,
    pub seed: u64,
    pub enable_slab_crc32c: bool,
    pub enable_file_sha256: bool,
}

impl Default for SyntheticModelConfig {
    fn default() -> Self {
        Self {
            model_name: "synthetic-moe".to_string(),
            num_layers: 8,
            num_experts_per_layer: 16,
            top_k: 2,
            hidden_dim: 256,
            intermediate_dim: 512,
            quant_type: QuantType::Q4_0,
            slab_bytes_override: Some(16 * 1024),
            mixed_quant: false,
            include_router_priors: true,
            alignment: DEFAULT_ALIGNMENT,
            seed: 42,
            enable_slab_crc32c: true,
            enable_file_sha256: true,
        }
    }
}

/// Estimate payload bytes for a single SwiGLU MoE expert (gate + up + down projections).
pub fn estimate_slab_bytes(hidden_dim: u32, intermediate_dim: u32, quant: QuantType) -> usize {
    let elems = 3u64 * u64::from(hidden_dim) * u64::from(intermediate_dim);
    let bs = u64::from(quant.block_size());
    let blocks = elems.div_ceil(bs);
    (blocks * quant.bytes_per_block() as u64) as usize
}

/// Generate a deterministic synthetic `.emoe` archive with aligned slabs and optional router priors.
pub fn generate_synthetic_emoe<P: AsRef<Path>>(
    path: P,
    cfg: &SyntheticModelConfig,
) -> Result<EmoeHeader, FormatError> {
    let priors = if cfg.include_router_priors && cfg.num_layers > 1 {
        build_synthetic_priors(cfg.num_layers, cfg.num_experts_per_layer, cfg.seed)
    } else {
        Vec::new()
    };

    let mut hcfg = EmoeHeaderConfig::new(
        &cfg.model_name,
        cfg.num_layers,
        cfg.num_experts_per_layer,
        cfg.top_k,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        cfg.quant_type,
    );
    hcfg.source_desc = format!("synthetic-seed-{}", cfg.seed);
    hcfg.alignment = cfg.alignment;
    hcfg.enable_slab_crc32c = cfg.enable_slab_crc32c;
    hcfg.enable_file_sha256 = cfg.enable_file_sha256;
    hcfg.reserved_router_priors = priors.len();

    let mut writer = EmoeWriter::create(path, hcfg)?;
    let mut rng = SplitMix64::new(cfg.seed);
    let hot_threshold = (cfg.num_experts_per_layer / 8).max(1);

    for layer in 0..cfg.num_layers {
        for expert in 0..cfg.num_experts_per_layer {
            let qt = if cfg.mixed_quant && expert < hot_threshold {
                QuantType::Q8_0
            } else {
                cfg.quant_type
            };
            let payload_len = cfg
                .slab_bytes_override
                .unwrap_or_else(|| estimate_slab_bytes(cfg.hidden_dim, cfg.intermediate_dim, qt));
            let mut payload = vec![0u8; payload_len];
            rng.fill_bytes(&mut payload);
            // Tag slab header bytes deterministically for fast visual/unit inspection.
            if payload.len() >= 8 {
                payload[0..4].copy_from_slice(&layer.to_le_bytes());
                payload[4..8].copy_from_slice(&expert.to_le_bytes());
            }
            writer.write_slab(layer, expert, qt as u32, 0x07, &payload)?;
        }
    }

    if !priors.is_empty() {
        writer.write_router_stats(&priors)?;
    }

    writer.finish()
}

fn build_synthetic_priors(num_layers: u32, num_experts: u32, seed: u64) -> Vec<TransitionPrior> {
    let mut priors = Vec::new();
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let fanout = 2.min(num_experts);
    for layer in 0..num_layers.saturating_sub(1) {
        for src in 0..num_experts {
            let primary = ((src as u64 + rng.next_u64() % 3) % u64::from(num_experts)) as u32;
            priors.push(TransitionPrior::from_prob(layer, src, primary, 0.72));
            if fanout > 1 {
                let secondary = (primary + 1) % num_experts;
                priors.push(TransitionPrior::from_prob(layer, src, secondary, 0.16));
            }
        }
    }
    priors
}
