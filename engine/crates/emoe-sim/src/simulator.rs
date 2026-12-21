//! End-to-end simulation driver combining all engine crates + real `.emoe` I/O probes.

use std::time::{Duration, Instant};

use emoe_cache::{CacheConfig, ExpertId, ExpertMeta, Tier, TieredCache};
use emoe_format::{EmoeReader, QuantType};
use emoe_io::{
    GpuTransferBackend, IoBackend, PosixPreadBackend, SimulatedGpuTransfer, StagingRing,
};
use emoe_prefetch::{
    LookaheadPrefetcher, PrefetchConfig, RouterPredictor, TransitionMatrixPredictor,
};
use emoe_speculative::{compare_strategies, CostParams, GateConfig, TraceStep};

use crate::config::{SimConfig, WorkloadKind};
use crate::hw_profile::HardwareProfile;
use crate::report::{IoMeasurement, SimReport};
use crate::trace::load_router_trace;
use crate::workload::{generate_trace, RoutingTrace};

pub fn run_simulation(cfg: &SimConfig) -> Result<SimReport, String> {
    let resolved_profile: Option<HardwareProfile> = if let Some(ref p) = cfg.hw_profile {
        p.validate()?;
        Some(p.clone())
    } else if let Some(ref path) = cfg.hw_profile_path {
        Some(HardwareProfile::from_json_file(path)?)
    } else {
        None
    };

    let mut num_layers = cfg.num_layers;
    let mut num_experts = cfg.num_experts;
    let mut top_k = cfg.top_k;
    let mut model_name = format!("synthetic-{}L-{}E", num_layers, num_experts);
    let mut seeded_priors = Vec::new();
    let mut io_measurement = IoMeasurement::disabled();
    let mut staging_stats = None;
    let mut actual_slab_bytes = cfg.sim_slab_bytes;

    if let Some(ref model_path) = cfg.model_path {
        let reader = EmoeReader::open(model_path)
            .map_err(|e| format!("failed to open .emoe {}: {e}", model_path.display()))?;
        let hdr = reader.header();
        model_name = hdr.model_name.clone();
        num_layers = hdr.num_layers.max(1);
        num_experts = hdr.num_experts_per_layer.max(1);
        top_k = hdr.top_k.min(num_experts).max(1);
        seeded_priors = reader.router_priors().to_vec();
        if let Some(first) = reader.slabs().first() {
            // Use real slab size if it is already multi-megabyte; keep calibrated frontier slab size
            // when given a compact local smoke archive.
            if first.padded_bytes >= 1024 * 1024 {
                actual_slab_bytes = first.padded_bytes;
            }
        }

        if cfg.enable_real_io && !reader.slabs().is_empty() {
            io_measurement = measure_real_io(&reader, cfg)?;
            let ring_slots = 4usize;
            let slot_bytes = reader
                .slabs()
                .iter()
                .map(|s| s.padded_bytes as usize)
                .max()
                .unwrap_or(4096)
                .max(4096);
            if let Ok(ring) = StagingRing::new(ring_slots, slot_bytes, false) {
                let backend = PosixPreadBackend::open(model_path, 4, 16, true)
                    .map_err(|e| format!("io backend open failed: {e}"))?;
                let sample_count = reader.slabs().len().min(16);
                let mut completed = 0usize;
                for slab in reader.slabs().iter().take(sample_count) {
                    if let Ok((slot_idx, req_id)) = ring.acquire_for_read(Duration::from_secs(2)) {
                        if ring
                            .submit_read(
                                &backend,
                                slot_idx,
                                req_id,
                                slab.file_offset,
                                slab.padded_bytes as usize,
                                None,
                            )
                            .is_ok()
                        {
                            if let Some(c) = backend.wait_one(Duration::from_secs(2)) {
                                if c.result.is_ok() {
                                    let _ = ring.mark_read_complete(c.slot_idx, c.bytes_read);
                                    let _ = ring.begin_h2d_upload(c.slot_idx, |_| {});
                                    completed += 1;
                                }
                                ring.release_slot(c.slot_idx);
                            } else {
                                ring.release_slot(slot_idx);
                            }
                        }
                    }
                }
                let _ = completed;
                staging_stats = Some(ring.stats());
            }
        }
    }

    let use_trace = cfg.trace_path.is_some() || cfg.workload == WorkloadKind::Trace;
    let effective_workload = if use_trace {
        WorkloadKind::Trace
    } else {
        cfg.workload
    };

    let (trace, trace_path_str): (RoutingTrace, Option<String>) = if use_trace {
        let tpath = cfg
            .trace_path
            .as_ref()
            .ok_or_else(|| "workload 'trace' requires --trace <path>".to_string())?;
        let (bound_l, bound_e) = if cfg.model_path.is_some() {
            (Some(num_layers), Some(num_experts))
        } else if let Some((bl, be)) = cfg.trace_bounds {
            (Some(bl), Some(be))
        } else {
            (None, None)
        };
        let mut loaded = load_router_trace(tpath, bound_l, bound_e)?;
        if let Some(limit) = cfg.trace_limit_tokens {
            if limit == 0 {
                return Err("trace token limit must be >= 1".into());
            }
            if loaded.tokens.len() > limit {
                loaded.tokens.truncate(limit);
            }
        }
        if cfg.model_path.is_none() {
            if cfg.trace_bounds.is_none() {
                num_layers = loaded.num_layers;
                num_experts = loaded.num_experts;
                model_name = format!("trace-{}L-{}E", num_layers, num_experts);
            }
            top_k = loaded.max_top_k.min(num_experts).max(1);
        }
        let priors = seeded_priors.clone();
        (
            RoutingTrace {
                tokens: loaded.tokens,
                markov_priors: priors,
            },
            Some(tpath.display().to_string()),
        )
    } else {
        (
            generate_trace(
                effective_workload,
                cfg.tokens,
                num_layers,
                num_experts,
                top_k,
                cfg.seed,
                &seeded_priors,
            ),
            None,
        )
    };
    let effective_tokens = trace.tokens.len();

    let total_experts = u64::from(num_layers) * u64::from(num_experts);
    let total_model_bytes = total_experts * actual_slab_bytes;
    let vram_budget = ((total_model_bytes as f64) * cfg.vram_ratio.clamp(0.05, 0.95)) as u64;
    let ram_budget = ((total_model_bytes as f64) * cfg.ram_ratio.clamp(0.05, 0.95)) as u64;

    let cache = TieredCache::new(CacheConfig {
        vram_budget_bytes: vram_budget.max(actual_slab_bytes * u64::from(top_k) * 2),
        ram_budget_bytes: ram_budget.max(actual_slab_bytes * u64::from(top_k) * 2),
        pin_ratio: 0.40,
        pin_min_hits: 3,
        decay_interval: (u64::from(num_layers) * u64::from(top_k) * 8).max(64),
        decay_factor: 0.5,
        ram_protected_ratio: 0.50,
        enable_zero_copy_ram_slots: true,
    });

    for l in 0..num_layers {
        for e in 0..num_experts {
            cache.register_expert(
                ExpertId::new(l, e),
                ExpertMeta {
                    size_bytes: actual_slab_bytes,
                    file_offset: (u64::from(l) * u64::from(num_experts) + u64::from(e))
                        * actual_slab_bytes,
                    quant_type: QuantType::Q4_0 as u32,
                },
            );
        }
    }

    let mut predictor = TransitionMatrixPredictor::new(0.995);
    if !seeded_priors.is_empty() {
        predictor.seed_priors(&seeded_priors);
    }
    let mut prefetcher = LookaheadPrefetcher::new(
        predictor,
        PrefetchConfig {
            min_confidence: 0.15,
            top_n_candidates: (top_k as usize).max(2),
            max_nvme_inflight: 8,
            max_h2d_inflight: 4,
            enable_h2d_prefetch: true,
        },
    );

    let (
        eff_vram_bw_gbps,
        eff_pcie_bw_gbps,
        eff_nvme_bw_gbps,
        t_vram_us,
        t_pcie_us,
        t_nvme_us,
        t_dense_layer_us,
        hw_profile_name,
    ) = if let Some(ref prof) = resolved_profile {
        let vram_bw = prof.vram_bw_gbps;
        let pcie_bw = prof.pcie_h2d_bw_gbps;
        let nvme_seq_bw = prof.nvme_seq_bw_gbps;
        let nvme_rand_bw = prof.nvme_rand_bw_gbps;
        (
            vram_bw,
            pcie_bw,
            nvme_seq_bw,
            prof.vram_expert_us + (actual_slab_bytes as f64 / (vram_bw.max(1.0) * 1000.0)),
            prof.pcie_overhead_us + (actual_slab_bytes as f64 / (pcie_bw.max(1.0) * 1000.0)),
            prof.nvme_p50_latency_us + (actual_slab_bytes as f64 / (nvme_rand_bw.max(0.1) * 1000.0)),
            prof.dense_layer_us,
            Some(prof.profile_name.clone()),
        )
    } else {
        // Default calibrated RTX 4090 per-expert costs in microseconds (1 GB/s = 1000 bytes/us).
        (
            cfg.vram_bw_gbps,
            cfg.pcie_bw_gbps,
            cfg.nvme_bw_gbps,
            12.0 + (actual_slab_bytes as f64 / (cfg.vram_bw_gbps.max(1.0) * 1000.0)),
            4.0 + (actual_slab_bytes as f64 / (cfg.pcie_bw_gbps.max(1.0) * 1000.0)),
            25.0 + (actual_slab_bytes as f64 / (cfg.nvme_bw_gbps.max(1.0) * 1000.0)),
            200.0, // attention + norms + router + shared expert (~6.4 ms over 32L)
            None,
        )
    };

    let gpu_tx = SimulatedGpuTransfer::new(
        eff_pcie_bw_gbps,
        resolved_profile
            .as_ref()
            .map(|p| p.pcie_overhead_us)
            .unwrap_or(4.0),
    );
    let dummy_slab_slice = [0u8; 64]; // transfer model uses src.len(), passed via scaled latency below

    let mut total_decode_us = 0.0f64;
    let mut ttft_ms = 0.0f64;
    let mut spec_trace = Vec::with_capacity(effective_tokens);

    for (tok_idx, layers) in trace.tokens.iter().enumerate() {
        let mut tok_vram = 0u64;
        let mut tok_ram = 0u64;
        let mut tok_nvme = 0u64;
        let mut tok_us = 0.0f64;
        let pf_useful_before = prefetcher.stats().useful_hits;

        for (l, active) in layers.iter().enumerate() {
            let layer_u32 = l as u32;
            if l > 0 && cfg.enable_prefetch {
                prefetcher.mark_inflight_ready(true);
                prefetcher.observe_actual(layer_u32 - 1, &layers[l - 1], layer_u32, active);
            }

            let mut guards = Vec::with_capacity(active.len());
            let mut layer_io_us = 0.0f64;
            for &exp in active {
                let id = ExpertId::new(layer_u32, exp);
                let tier_before = cache.tier_of(id).unwrap_or(Tier::Nvme);
                let lat_us = match tier_before {
                    Tier::Vram => {
                        tok_vram += 1;
                        t_vram_us
                    }
                    Tier::Ram => {
                        tok_ram += 1;
                        if let Ok(ticket) = gpu_tx.copy_h2d_async(0, &dummy_slab_slice, 0, 1) {
                            let _ = gpu_tx.wait(ticket);
                        }
                        if cfg.enable_prefetch {
                            t_pcie_us * 0.72
                        } else {
                            t_pcie_us
                        }
                    }
                    Tier::Nvme => {
                        tok_nvme += 1;
                        if cfg.enable_prefetch {
                            t_nvme_us * 0.85
                        } else {
                            t_nvme_us
                        }
                    }
                };
                layer_io_us += lat_us;
                let guard = cache
                    .acquire_with_latency(id, lat_us)
                    .map_err(|e| format!("cache acquire failed: {e}"))?;
                guards.push(guard);
            }

            if cfg.enable_prefetch && l + 1 < layers.len() {
                prefetcher.schedule_after_layer(&cache, layer_u32, layer_u32 + 1, active);
            }

            tok_us += t_dense_layer_us + layer_io_us;
            drop(guards);
        }

        if tok_idx == 0 {
            ttft_ms = tok_us / 1000.0;
        }
        total_decode_us += tok_us;

        let tot = (tok_vram + tok_ram + tok_nvme).max(1) as f64;
        let pf_delta = prefetcher.stats().useful_hits - pf_useful_before;
        let step_cov = (pf_delta as f64 / tot).clamp(0.0, 0.90);
        let accept_rate = match effective_workload {
            WorkloadKind::ZipfMarkov => 0.78,
            WorkloadKind::PhaseShift => {
                if tok_idx >= effective_tokens / 2 && tok_idx < effective_tokens / 2 + 16 {
                    0.50
                } else {
                    0.74
                }
            }
            WorkloadKind::UniformAdversarial => 0.62,
            WorkloadKind::Trace => 0.70, // nominal draft acceptance rate for real router trace replay
        };
        spec_trace.push(TraceStep {
            vram_hit_rate: tok_vram as f64 / tot,
            ram_hit_rate: tok_ram as f64 / tot,
            prefetch_coverage: step_cov,
            accept_rate,
            nvme_queue_pressure: (tok_nvme as f64 / tot).clamp(0.0, 0.95),
        });
    }

    prefetcher.finalize();
    let cache_stats = cache.stats();
    let pf_stats = prefetcher.stats().clone();

    // Enforce physical NVMe link bandwidth ceiling (prefetch reads compete on the same bus).
    let raw_decode_sec = (total_decode_us / 1_000_000.0).max(1e-9);
    let min_nvme_sec = cache_stats.bytes_read_nvme as f64 / (eff_nvme_bw_gbps.max(0.1) * 1e9);
    let total_sec = raw_decode_sec.max(min_nvme_sec);
    let decode_tok_s = effective_tokens as f64 / total_sec;
    let nvme_throughput_mb_s = (cache_stats.bytes_read_nvme as f64 / (1024.0 * 1024.0)) / total_sec;

    let cost_params = CostParams {
        t_dense_base_ms: (t_dense_layer_us * f64::from(num_layers)) / 1000.0,
        t_dense_per_extra_tok_ms: 1.8,
        t_vram_expert_ms: t_vram_us / 1000.0,
        t_pcie_expert_ms: t_pcie_us / 1000.0,
        t_nvme_expert_ms: t_nvme_us / 1000.0,
        num_layers,
        top_k,
        expert_overlap_gamma: 0.72,
        k_max: 4,
    };
    let speculative = compare_strategies(&spec_trace, &cost_params, &GateConfig::default(), 3);
    let cuda_info = emoe_cuda_ffi::get_device_info(0).ok();

    Ok(SimReport {
        schema_version: 1,
        backend: "emoe-sim".to_string(),
        cuda_backend: emoe_cuda_ffi::active_backend().to_string(),
        device_name: cuda_info
            .map(|d| d.name)
            .unwrap_or_else(|| "unknown".to_string()),
        model: model_name,
        workload: effective_workload.as_str().to_string(),
        tokens: effective_tokens,
        num_layers,
        num_experts,
        top_k,
        sim_slab_bytes: actual_slab_bytes,
        vram_budget_bytes: vram_budget,
        ram_budget_bytes: ram_budget,
        nvme_bw_gbps: eff_nvme_bw_gbps,
        pcie_bw_gbps: eff_pcie_bw_gbps,
        vram_bw_gbps: eff_vram_bw_gbps,
        ttft_ms,
        prefill_tok_s: decode_tok_s * 3.5, // approximate batched prefill multiplier for report schema
        decode_tok_s,
        nvme_throughput_mb_s,
        cache: cache_stats,
        prefetch: pf_stats,
        speculative,
        io_measurement,
        staging: staging_stats,
        hw_profile_name,
        trace_path: trace_path_str,
    })
}

fn measure_real_io(reader: &EmoeReader, cfg: &SimConfig) -> Result<IoMeasurement, String> {
    let backend = PosixPreadBackend::open(reader.path(), 4, 32, true)
        .map_err(|e| format!("failed to open PosixPreadBackend: {e}"))?;
    let max_slab = reader
        .slabs()
        .iter()
        .map(|s| s.padded_bytes as usize)
        .max()
        .unwrap_or(4096);
    let mut buf = emoe_io::AlignedBuf::new_page_aligned(max_slab, false)
        .map_err(|e| format!("aligned buf failed: {e}"))?;
    let samples = reader.slabs().len().min(64);
    let mut total_bytes = 0u64;
    let start = Instant::now();
    for slab in reader.slabs().iter().take(samples) {
        let _ = backend
            .read_sync_aligned(slab.file_offset, &mut buf)
            .map_err(|e| format!("sync read failed: {e}"))?;
        total_bytes += slab.padded_bytes;
    }
    let elapsed_s = start.elapsed().as_secs_f64().max(1e-9);
    let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed_s;
    let _ = cfg;
    Ok(IoMeasurement {
        enabled: true,
        backend: backend.backend_name().to_string(),
        samples,
        bytes_read: total_bytes,
        elapsed_ms: elapsed_s * 1000.0,
        measured_mb_s: mb_s,
    })
}
