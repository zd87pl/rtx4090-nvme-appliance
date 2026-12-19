//! End-to-end 3-tier MoE decoder simulator.

pub mod config;
pub mod json;
pub mod report;
pub mod simulator;
pub mod workload;

pub use config::{SimConfig, WorkloadKind};
pub use report::{IoMeasurement, SimReport};
pub use simulator::run_simulation;

#[cfg(test)]
mod tests {
    use super::*;
    use emoe_format::{generate_synthetic_emoe, SyntheticModelConfig};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_path(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("emoe-sim-test-{}-{id}-{name}", std::process::id()))
    }

    #[test]
    fn e2e_sim_zipf_markov_and_uniform_adversarial() {
        let p = tmp_path("sim-model.emoe");
        let scfg = SyntheticModelConfig {
            model_name: "e2e-test-moe".into(),
            num_layers: 8,
            num_experts_per_layer: 16,
            top_k: 2,
            slab_bytes_override: Some(8192),
            include_router_priors: true,
            ..SyntheticModelConfig::default()
        };
        generate_synthetic_emoe(&p, &scfg).expect("gen");

        let zipf = run_simulation(&SimConfig {
            model_path: Some(p.clone()),
            workload: WorkloadKind::ZipfMarkov,
            tokens: 64,
            vram_ratio: 0.30,
            ram_ratio: 0.45,
            ..SimConfig::default()
        })
        .expect("zipf sim");
        assert!(zipf.decode_tok_s > 0.0);
        assert!(zipf.io_measurement.enabled);
        assert!(zipf.prefetch.accuracy() > 0.40);
        let j = zipf.to_json();
        assert!(j.contains("\"schema_version\":1"));
        assert!(j.contains("\"decode_tok_s\":"));

        let adv = run_simulation(&SimConfig {
            model_path: Some(p.clone()),
            workload: WorkloadKind::UniformAdversarial,
            tokens: 64,
            vram_ratio: 0.15,
            ram_ratio: 0.25,
            ..SimConfig::default()
        })
        .expect("adv sim");
        assert!(
            adv.speculative.adaptive.tok_s >= adv.speculative.naive_mtp.tok_s,
            "adaptive must avoid naive MTP slowdown"
        );
        assert!(adv.speculative.adaptive_gated_to_zero_frac > 0.5);

        let _ = std::fs::remove_file(&p);
    }
}
