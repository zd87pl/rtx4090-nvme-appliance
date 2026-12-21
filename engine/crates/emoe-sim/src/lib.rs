//! End-to-end 3-tier MoE decoder simulator.

pub mod config;
pub mod hw_profile;
pub mod json;
pub mod report;
pub mod simulator;
pub mod trace;
pub mod workload;

pub use config::{SimConfig, WorkloadKind};
pub use hw_profile::{CalibrationMetadata, HardwareProfile, HARDWARE_PROFILE_SCHEMA_VERSION};
pub use report::{IoMeasurement, SimReport};
pub use simulator::run_simulation;
pub use trace::{load_router_trace, parse_router_trace_jsonl, LoadedTrace, TraceMetadata};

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
        assert!(zipf.hw_profile_name.is_none());
        assert!(zipf.trace_path.is_none());
        let j = zipf.to_json();
        assert!(j.contains("\"schema_version\":1"));
        assert!(j.contains("\"decode_tok_s\":"));
        assert!(!j.contains("\"hw_profile\":"));
        assert!(!j.contains("\"trace_path\":"));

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

    #[test]
    fn default_synthetic_mode_is_deterministic_and_matches_explicit_defaults() {
        let cfg = SimConfig {
            workload: WorkloadKind::ZipfMarkov,
            tokens: 64,
            seed: 42,
            ..SimConfig::default()
        };
        let r1 = run_simulation(&cfg).expect("r1");
        let r2 = run_simulation(&cfg).expect("r2");
        assert_eq!(r1.nvme_bw_gbps, 7.0);
        assert_eq!(r1.pcie_bw_gbps, 25.0);
        assert_eq!(r1.vram_bw_gbps, 1008.0);
        assert_eq!(r1.ttft_ms, r2.ttft_ms);
        assert_eq!(r1.decode_tok_s, r2.decode_tok_s);
        assert_eq!(r1.nvme_throughput_mb_s, r2.nvme_throughput_mb_s);
        assert_eq!(r1.cache.vram_hits, r2.cache.vram_hits);
        assert_eq!(r1.cache.ram_hits, r2.cache.ram_hits);
        assert_eq!(r1.cache.nvme_misses, r2.cache.nvme_misses);
        assert_eq!(r1.cache.bytes_read_nvme, r2.cache.bytes_read_nvme);
        assert_eq!(r1.speculative.adaptive.tok_s, r2.speculative.adaptive.tok_s);
        assert!(r1.hw_profile_name.is_none());
        assert!(r1.trace_path.is_none());
        assert!(!r1.to_json().contains("\"hw_profile\":"));
        assert!(!r1.to_json().contains("\"trace_path\":"));
    }

    #[test]
    fn hardware_profile_roundtrip_and_validation() {
        let mut prof = HardwareProfile {
            profile_name: "test-4090-gen4".into(),
            nvme_seq_bw_gbps: 6.8,
            nvme_rand_bw_gbps: 2.9,
            nvme_p50_latency_us: 31.5,
            nvme_p95_latency_us: 58.0,
            nvme_p99_latency_us: 120.25,
            pcie_h2d_bw_gbps: 24.4,
            vram_bw_gbps: 995.0,
            dense_layer_us: 195.0,
            vram_expert_us: 11.0,
            pcie_overhead_us: 3.5,
            queue_depth: 128,
            ..HardwareProfile::default()
        };
        prof.calibration_metadata.source = "unit-test".into();
        prof.calibration_metadata.host_os = Some("Linux".into());
        prof.calibration_metadata.pcie_link_gen = Some(4);
        prof.calibration_metadata.pcie_link_width = Some(16);
        prof.calibration_metadata.direct_io = Some(true);
        prof.calibration_metadata.notes.push("ok \"quoted\"".into());

        let json_str = prof.to_json();
        let parsed = HardwareProfile::from_json_str(&json_str).expect("parse roundtrip");
        assert_eq!(parsed, prof);

        // File loader
        let p = tmp_path("hw-profile.json");
        std::fs::write(&p, &json_str).expect("write");
        let loaded = HardwareProfile::from_json_file(&p).expect("load file");
        assert_eq!(loaded, prof);
        let _ = std::fs::remove_file(&p);

        // Invalid cases
        let mut bad = prof.clone();
        bad.nvme_p95_latency_us = 10.0;
        assert!(bad.validate().is_err());

        let mut bad_bw = prof.clone();
        bad_bw.pcie_h2d_bw_gbps = 0.0;
        assert!(bad_bw.validate().is_err());

        let mut bad_qd = prof.clone();
        bad_qd.queue_depth = 0;
        assert!(bad_qd.validate().is_err());

        let mut bad_ver = prof;
        bad_ver.schema_version = 99;
        assert!(bad_ver.validate().is_err());

        assert!(HardwareProfile::from_json_str("{\"schema_version\":1}").is_err());
    }

    #[test]
    fn opt_in_hw_profile_changes_sim_timings() {
        let base = run_simulation(&SimConfig {
            workload: WorkloadKind::ZipfMarkov,
            tokens: 48,
            num_layers: 8,
            num_experts: 16,
            top_k: 2,
            ..SimConfig::default()
        })
        .expect("base");

        let slow_prof = HardwareProfile {
            profile_name: "slow-nvme-profile".into(),
            nvme_seq_bw_gbps: 1.5,
            nvme_rand_bw_gbps: 1.0,
            nvme_p50_latency_us: 150.0,
            nvme_p95_latency_us: 250.0,
            nvme_p99_latency_us: 500.0,
            pcie_h2d_bw_gbps: 12.0,
            dense_layer_us: 300.0,
            ..HardwareProfile::default()
        };
        let slow = run_simulation(&SimConfig {
            workload: WorkloadKind::ZipfMarkov,
            tokens: 48,
            num_layers: 8,
            num_experts: 16,
            top_k: 2,
            hw_profile: Some(slow_prof),
            ..SimConfig::default()
        })
        .expect("slow");

        assert_eq!(slow.hw_profile_name.as_deref(), Some("slow-nvme-profile"));
        assert!(slow.decode_tok_s < base.decode_tok_s);
        assert!(slow.ttft_ms > base.ttft_ms);
        assert!(slow.to_json().contains("\"hw_profile\":\"slow-nvme-profile\""));
    }

    #[test]
    fn router_trace_parse_validate_and_replay() {
        let sample = "\
# comment line
{\"schema\":\"emoe-router-trace\",\"schema_version\":1,\"source\":\"fixture\",\"num_layers\":4,\"num_experts\":8,\"top_k\":2}
{\"token\":0,\"layer\":0,\"expert_ids\":[0,1]}
{\"token\":0,\"layer\":1,\"expert_ids\":[2,3]}
{\"token\":0,\"layer\":2,\"expert_ids\":[1,4]}
{\"token\":0,\"layer\":3,\"expert_ids\":[5,6]}
{\"token\":1,\"layer\":0,\"expert_ids\":[0,1]}
{\"token\":1,\"layer\":1,\"expert_ids\":[2,3]}
{\"token\":1,\"layer\":2,\"expert_ids\":[1,4]}
{\"token\":1,\"layer\":3,\"expert_ids\":[5,6]}
{\"token\":2,\"layer\":0,\"expert_ids\":[0,2]}
{\"token\":2,\"layer\":1,\"expert_ids\":[2,4]}
{\"token\":2,\"layer\":2,\"expert_ids\":[1,5]}
{\"token\":2,\"layer\":3,\"expert_ids\":[5,7]}
";
        let loaded = parse_router_trace_jsonl(sample, Some(4), Some(8)).expect("valid trace");
        assert_eq!(loaded.tokens.len(), 3);
        assert_eq!(loaded.num_layers, 4);
        assert_eq!(loaded.num_experts, 8);
        assert_eq!(loaded.max_top_k, 2);
        assert_eq!(loaded.records_count, 12);

        // Out-of-bounds expert
        assert!(parse_router_trace_jsonl(sample, Some(4), Some(7)).is_err());
        // Out-of-bounds layer
        assert!(parse_router_trace_jsonl(sample, Some(3), Some(8)).is_err());
        // Empty trace
        assert!(parse_router_trace_jsonl("# only comment\n\n", None, None).is_err());
        // Duplicate expert inside record
        assert!(parse_router_trace_jsonl(
            "{\"token\":0,\"layer\":0,\"expert_ids\":[1,1]}\n",
            None,
            None
        )
        .is_err());
        // Duplicate (token, layer)
        assert!(parse_router_trace_jsonl(
            "{\"token\":0,\"layer\":0,\"expert_ids\":[0,1]}\n{\"token\":0,\"layer\":0,\"expert_ids\":[2,3]}\n",
            None,
            None
        )
        .is_err());
        // Incomplete token missing layer 1
        assert!(parse_router_trace_jsonl(
            "{\"token\":0,\"layer\":0,\"expert_ids\":[0,1]}\n{\"token\":0,\"layer\":2,\"expert_ids\":[2,3]}\n",
            None,
            None
        )
        .is_err());

        // End-to-end replay via run_simulation
        let p = tmp_path("trace.jsonl");
        std::fs::write(&p, sample).expect("write trace");
        let rep = run_simulation(&SimConfig {
            trace_path: Some(p.clone()),
            vram_ratio: 0.25,
            ram_ratio: 0.50,
            ..SimConfig::default()
        })
        .expect("trace sim");
        assert_eq!(rep.workload, "trace");
        assert_eq!(rep.tokens, 3);
        assert_eq!(rep.num_layers, 4);
        assert_eq!(rep.num_experts, 8);
        assert_eq!(rep.top_k, 2);
        assert!(rep.decode_tok_s > 0.0);
        assert!(rep.to_json().contains("\"trace_path\":"));

        // Truncate via trace_limit_tokens
        let rep2 = run_simulation(&SimConfig {
            trace_path: Some(p.clone()),
            trace_limit_tokens: Some(2),
            ..SimConfig::default()
        })
        .expect("limited trace sim");
        assert_eq!(rep2.tokens, 2);

        // Missing trace_path with WorkloadKind::Trace fails cleanly
        assert!(run_simulation(&SimConfig {
            workload: WorkloadKind::Trace,
            ..SimConfig::default()
        })
        .is_err());

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn json_parser_handles_escapes_and_rejects_malformed() {
        let v = json::parse_json(r#"{"a":1,"b":-2.5e1,"c":"hi\n\"\\u0041\"","d":[true,false,null]}"#)
            .expect("parse");
        let o = v.as_object().expect("obj");
        assert_eq!(o.get("a").and_then(json::JsonValue::as_u64), Some(1));
        assert_eq!(o.get("b").and_then(json::JsonValue::as_f64), Some(-25.0));
        assert_eq!(
            o.get("c").and_then(json::JsonValue::as_str),
            Some("hi\n\"\\u0041\"")
        );
        assert!(json::parse_json("{\"a\":1").is_err());
        assert!(json::parse_json("{\"a\":1} trailing").is_err());
    }
}
