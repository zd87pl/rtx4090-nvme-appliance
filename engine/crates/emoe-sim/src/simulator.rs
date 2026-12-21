//! End-to-end simulation driver combining all engine crates + real `.emoe` I/O probes.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use emoe_cache::{CacheConfig, CachePolicyTuning, ExpertId, ExpertMeta, Tier, TieredCache};
use emoe_format::{EmoeReader, QuantType};
use emoe_io::{
    GpuTransferBackend, IoBackend, IoError, PosixPreadBackend, StagingRing, TransferStats,
    TransferTicket,
};
use emoe_kv::{
    KvDtype, KvPageId, KvPageLayout, KvTier, KvTierCache, SharedPoolBudget,
    EKV_DEFAULT_TOKENS_PER_PAGE, EKV_HEADER_BYTES,
};
use emoe_prefetch::{
    LookaheadPrefetcher, PrefetchConfig, RouterPredictor, TransitionMatrixPredictor,
};
use emoe_speculative::{compare_strategies, CostParams, GateConfig, TraceStep};

use crate::config::{SimConfig, WorkloadKind};
use crate::hw_profile::HardwareProfile;
use crate::report::{IoMeasurement, KvReport, SimReport};
use crate::trace::load_router_trace;
use crate::workload::{generate_trace, RoutingTrace};

/// Hard PCIe Gen4 x16 unidirectional payload ceiling (~31.5 GB/s decimal).
pub const PCIE_GEN4_X16_CEILING_GBPS: f64 = 31.5;
/// Hard PCIe Gen3 x16 unidirectional payload ceiling (~15.75 GB/s decimal).
pub const PCIE_GEN3_X16_CEILING_GBPS: f64 = 15.75;

#[derive(Default)]
struct SerializedPcieInner {
    next_id: u64,
    pcie_busy_until_us: f64,
    total_bytes: u64,
    tickets: std::collections::HashMap<u64, TransferStats>,
}

/// Strictly serialized single-link PCIe H2D transfer model enforcing a hard bandwidth ceiling.
pub struct SerializedGpuTransfer {
    pcie_gbps: f64,
    launch_overhead_us: f64,
    inner: Mutex<SerializedPcieInner>,
}

impl SerializedGpuTransfer {
    pub fn new(pcie_gbps: f64, launch_overhead_us: f64, ceiling_gbps: f64) -> Self {
        let cap = ceiling_gbps.max(0.1);
        Self {
            pcie_gbps: pcie_gbps.clamp(0.1, cap),
            launch_overhead_us: launch_overhead_us.max(0.0),
            inner: Mutex::new(SerializedPcieInner::default()),
        }
    }

    pub fn pcie_gbps(&self) -> f64 {
        self.pcie_gbps
    }

    pub fn schedule_transfer_at(
        &self,
        bytes: usize,
        earliest_start_us: f64,
        stream: u32,
    ) -> TransferStats {
        if bytes == 0 {
            return TransferStats {
                bytes: 0,
                stream,
                start_us: earliest_start_us,
                end_us: earliest_start_us,
                elapsed_us: 0.0,
            };
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        // Decimal SI: 1 GB/s = 1e9 bytes/s = 1000 bytes/us.
        let transfer_us = self.launch_overhead_us + (bytes as f64 / (self.pcie_gbps * 1000.0));
        let start_us = earliest_start_us.max(inner.pcie_busy_until_us);
        let end_us = start_us + transfer_us;
        inner.pcie_busy_until_us = end_us;
        inner.total_bytes += bytes as u64;
        TransferStats {
            bytes,
            stream,
            start_us,
            end_us,
            elapsed_us: end_us - earliest_start_us,
        }
    }

    pub fn makespan_us(&self) -> f64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pcie_busy_until_us
    }

    pub fn total_bytes_transferred(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_bytes
    }
}

impl GpuTransferBackend for SerializedGpuTransfer {
    fn name(&self) -> &'static str {
        "serialized-pcie4-x16"
    }

    fn copy_h2d_async(
        &self,
        _slot_id: usize,
        src: &[u8],
        _dst_vram_offset: u64,
        stream: u32,
    ) -> Result<TransferTicket, IoError> {
        let stats = self.schedule_transfer_at(src.len(), 0.0, stream);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.next_id += 1;
        let id = inner.next_id;
        inner.tickets.insert(id, stats);
        Ok(TransferTicket { id, stream })
    }

    fn is_complete(&self, ticket: TransferTicket) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tickets.contains_key(&ticket.id)
    }

    fn wait(&self, ticket: TransferTicket) -> Result<TransferStats, IoError> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .tickets
            .remove(&ticket.id)
            .ok_or_else(|| IoError::InvalidArgument(format!("unknown ticket {}", ticket.id)))
    }
}

struct SerializedNvmeLink {
    seq_bw_gbps: f64,
    rand_bw_gbps: f64,
    p50_latency_us: f64,
    p95_latency_us: f64,
    p99_latency_us: f64,
    busy_until_us: f64,
}

impl SerializedNvmeLink {
    fn schedule_read(&mut self, bytes: u64, earliest_start_us: f64, is_demand: bool) -> (f64, f64) {
        if bytes == 0 {
            return (earliest_start_us, earliest_start_us);
        }
        let bw = if is_demand {
            self.rand_bw_gbps.min(self.seq_bw_gbps)
        } else {
            self.seq_bw_gbps
        }
        .max(0.1);
        let service_us = bytes as f64 / (bw * 1000.0);
        let (start_us, lat_us) = if earliest_start_us >= self.busy_until_us {
            (earliest_start_us, self.p50_latency_us)
        } else {
            (self.busy_until_us, 0.0)
        };
        let end_us = start_us + lat_us + service_us;
        self.busy_until_us = end_us;
        (start_us, end_us)
    }

    fn burst_tail_penalty_us(&self, layer_nvme_misses: u64) -> f64 {
        if layer_nvme_misses >= 3 {
            (self.p99_latency_us - self.p50_latency_us).max(0.0)
        } else if layer_nvme_misses == 2 {
            (self.p95_latency_us - self.p50_latency_us).max(0.0)
        } else {
            0.0
        }
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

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
    let moe_floor = actual_slab_bytes * u64::from(top_k) * 2;

    let (shared_pool, kv_cache_opt, kv_prefill_pages): (
        SharedPoolBudget,
        Option<KvTierCache>,
        u32,
    ) = if cfg.enable_kv_tier {
        let kv_layout = KvPageLayout::new(
            num_layers,
            cfg.kv_heads,
            cfg.kv_head_dim,
            EKV_DEFAULT_TOKENS_PER_PAGE,
            KvDtype::Fp8E4M3,
        )
        .map_err(|e| format!("invalid KV layout: {e}"))?;
        let page_bytes = kv_layout.page_bytes;
        let total_vram_pool = vram_budget.max(moe_floor.saturating_add(page_bytes));
        let total_ram_pool = ram_budget.max(moe_floor.saturating_add(page_bytes));
        let min_moe_vram = ((total_vram_pool as f64 * 0.50).max(moe_floor as f64) as u64)
            .min(total_vram_pool.saturating_sub(page_bytes));
        let min_moe_ram = ((total_ram_pool as f64 * 0.50).max(moe_floor as f64) as u64)
            .min(total_ram_pool.saturating_sub(page_bytes));
        let min_kv_vram = page_bytes.min(total_vram_pool.saturating_sub(min_moe_vram));
        let min_kv_ram = page_bytes.min(total_ram_pool.saturating_sub(min_moe_ram));
        let init_kv_vram = (total_vram_pool as f64 * cfg.kv_vram_ratio.clamp(0.0, 0.45)) as u64;
        let init_kv_ram = (total_ram_pool as f64 * cfg.kv_ram_ratio.clamp(0.0, 0.45)) as u64;
        let pool = SharedPoolBudget::new(
            total_vram_pool,
            total_ram_pool,
            min_moe_vram,
            min_kv_vram,
            min_moe_ram,
            min_kv_ram,
            init_kv_vram,
            init_kv_ram,
        )
        .map_err(|e| format!("shared pool budget init failed: {e}"))?;
        let snap = pool.snapshot();
        let kv_cache = KvTierCache::new(kv_layout, snap.kv_vram_bytes, snap.kv_ram_bytes);
        let total_ctx_tokens = cfg
            .kv_context_tokens
            .saturating_add(effective_tokens as u64)
            .max(1);
        kv_cache
            .register_session_tokens(1, total_ctx_tokens, EKV_HEADER_BYTES as u64)
            .map_err(|e| format!("KV session registration failed: {e}"))?;
        let prefill_toks = cfg.kv_prefill_tokens.min(total_ctx_tokens);
        let prefill_pages = if prefill_toks == 0 {
            0
        } else {
            kv_layout.pages_for_tokens(prefill_toks)
        };
        (pool, Some(kv_cache), prefill_pages)
    } else {
        let pool = SharedPoolBudget::new(
            vram_budget,
            ram_budget,
            vram_budget,
            0,
            ram_budget,
            0,
            0,
            0,
        )
        .map_err(|e| format!("shared pool budget init failed: {e}"))?;
        (pool, None, 0)
    };
    let initial_pool_snap = shared_pool.snapshot();

    // Per-token decay scale (32 tokens) with pin/unpin hysteresis (pin at 3.0, unpin below 1.5)
    // to eliminate thrashing while still adapting across phase shifts.
    let cache = TieredCache::new_with_tuning(
        CacheConfig {
            vram_budget_bytes: initial_pool_snap.moe_vram_bytes.max(moe_floor),
            ram_budget_bytes: initial_pool_snap.moe_ram_bytes.max(moe_floor),
            pin_ratio: 0.40,
            pin_min_hits: 3,
            decay_interval: (u64::from(num_layers) * u64::from(top_k) * 32).max(256),
            decay_factor: 0.5,
            ram_protected_ratio: 0.50,
            enable_zero_copy_ram_slots: true,
        },
        CachePolicyTuning {
            unpin_threshold: Some(1.5),
            ..CachePolicyTuning::default()
        },
    );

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
    let lookahead_w = cfg.lookahead_window.clamp(1, emoe_prefetch::MAX_LOOKAHEAD_WINDOW);
    let mut prefetcher = LookaheadPrefetcher::new(
        predictor,
        PrefetchConfig {
            min_confidence: 0.45,
            top_n_candidates: (top_k as usize).max(2),
            max_nvme_inflight: 8,
            max_h2d_inflight: 4,
            enable_h2d_prefetch: true,
            lookahead_window: lookahead_w,
            inflight_max_age_steps: 0,
        },
    );

    let (
        eff_vram_bw_gbps,
        eff_pcie_bw_gbps,
        eff_nvme_bw_gbps,
        eff_nvme_rand_bw_gbps,
        nvme_p50_us,
        nvme_p95_us,
        nvme_p99_us,
        pcie_overhead_us,
        t_vram_us,
        t_pcie_us,
        t_nvme_us,
        t_dense_layer_us,
        hw_profile_name,
    ) = if let Some(ref prof) = resolved_profile {
        let pcie_ceiling = match prof.calibration_metadata.pcie_link_gen {
            Some(3) => PCIE_GEN3_X16_CEILING_GBPS,
            _ => PCIE_GEN4_X16_CEILING_GBPS,
        };
        let vram_bw = prof.vram_bw_gbps.max(1.0);
        let pcie_bw = prof.pcie_h2d_bw_gbps.clamp(0.1, pcie_ceiling);
        let nvme_seq_bw = prof.nvme_seq_bw_gbps.max(0.1);
        let nvme_rand_bw = prof.nvme_rand_bw_gbps.min(nvme_seq_bw).max(0.1);
        (
            vram_bw,
            pcie_bw,
            nvme_seq_bw,
            nvme_rand_bw,
            prof.nvme_p50_latency_us,
            prof.nvme_p95_latency_us,
            prof.nvme_p99_latency_us,
            prof.pcie_overhead_us,
            prof.vram_expert_us + (actual_slab_bytes as f64 / (vram_bw * 1000.0)),
            prof.pcie_overhead_us + (actual_slab_bytes as f64 / (pcie_bw * 1000.0)),
            prof.nvme_p50_latency_us + (actual_slab_bytes as f64 / (nvme_rand_bw * 1000.0)),
            prof.dense_layer_us,
            Some(prof.profile_name.clone()),
        )
    } else {
        // Default calibrated RTX 4090 per-expert costs in microseconds (1 GB/s = 1000 bytes/us).
        let vram_bw = cfg.vram_bw_gbps.max(1.0);
        let pcie_bw = cfg.pcie_bw_gbps.clamp(0.1, PCIE_GEN4_X16_CEILING_GBPS);
        let nvme_bw = cfg.nvme_bw_gbps.max(0.1);
        (
            vram_bw,
            pcie_bw,
            nvme_bw,
            nvme_bw,
            25.0,
            45.0,
            90.0,
            4.0,
            12.0 + (actual_slab_bytes as f64 / (vram_bw * 1000.0)),
            4.0 + (actual_slab_bytes as f64 / (pcie_bw * 1000.0)),
            25.0 + (actual_slab_bytes as f64 / (nvme_bw * 1000.0)),
            200.0, // attention + norms + router + shared expert (~6.4 ms over 32L)
            None,
        )
    };

    let pcie_tx = SerializedGpuTransfer::new(
        eff_pcie_bw_gbps,
        pcie_overhead_us,
        PCIE_GEN4_X16_CEILING_GBPS,
    );
    let mut nvme_link = SerializedNvmeLink {
        seq_bw_gbps: eff_nvme_bw_gbps,
        rand_bw_gbps: eff_nvme_rand_bw_gbps,
        p50_latency_us: nvme_p50_us,
        p95_latency_us: nvme_p95_us,
        p99_latency_us: nvme_p99_us,
        busy_until_us: 0.0,
    };

    let mut sim_clock_us = 0.0f64;
    if let Some(ref kv_cache) = kv_cache_opt {
        if kv_prefill_pages > 0 {
            let mut prefix_ids =
                Vec::with_capacity((num_layers as usize).saturating_mul(kv_prefill_pages as usize));
            for l in 0..num_layers {
                for p in 0..kv_prefill_pages {
                    prefix_ids.push(KvPageId::new(1, l, p));
                }
            }
            let warm = kv_cache.prefill_warm(&prefix_ids, true);
            if warm.bytes_read_nvme > 0 {
                let (_s, nvme_end) = nvme_link.schedule_read(warm.bytes_read_nvme, 0.0, false);
                let tx = pcie_tx.schedule_transfer_at(
                    warm.bytes_read_nvme.min(usize::MAX as u64) as usize,
                    nvme_end,
                    1,
                );
                let _ = tx;
            }
        }
        kv_cache.sync_with_shared_budget(&shared_pool);
    }
    let mut ttft_ms = 0.0f64;
    let mut spec_trace = Vec::with_capacity(effective_tokens);
    let mut inflight_nvme_done: HashMap<ExpertId, f64> = HashMap::new();
    let mut inflight_h2d_done: HashMap<ExpertId, f64> = HashMap::new();
    let mut layer_stalls_us = Vec::with_capacity(effective_tokens * num_layers as usize);
    let mut max_token_layer_misses = 0u64;
    let mut sum_queue_pressure = 0.0f64;
    let mut max_queue_pressure = 0.0f64;

    for (tok_idx, layers) in trace.tokens.iter().enumerate() {
        let mut tok_vram = 0u64;
        let mut tok_ram = 0u64;
        let mut tok_nvme = 0u64;
        let mut tok_max_layer_misses = 0u64;
        let stats_before_tok = cache.stats();
        let pf_useful_before = prefetcher.stats().useful_hits;

        for (l, active) in layers.iter().enumerate() {
            let layer_u32 = l as u32;
            let layer_start_us = sim_clock_us;

            if cfg.enable_prefetch {
                // Mark only those inflight prefetches targeting this layer whose actual
                // serialized bus transfer completed on or before `layer_start_us`.
                for (&id, &done_us) in &inflight_nvme_done {
                    if id.layer == layer_u32 && done_us <= layer_start_us {
                        prefetcher.mark_expert_ready(id);
                    }
                }
                for (&id, &done_us) in &inflight_h2d_done {
                    if id.layer == layer_u32 && done_us <= layer_start_us {
                        prefetcher.mark_expert_ready(id);
                    }
                }
                if l > 0 {
                    prefetcher.observe_actual(layer_u32 - 1, &layers[l - 1], layer_u32, active);
                } else if tok_idx > 0 && num_layers > 0 {
                    let last_l = (num_layers - 1) as usize;
                    prefetcher.observe_actual(
                        last_l as u32,
                        &trace.tokens[tok_idx - 1][last_l],
                        0,
                        active,
                    );
                }
            }

            let mut guards = Vec::with_capacity(active.len());
            let mut layer_io_done_us = layer_start_us;
            let mut layer_nvme_misses = 0u64;

            for &exp in active {
                let id = ExpertId::new(layer_u32, exp);
                let tier_before = cache.tier_of(id).unwrap_or(Tier::Nvme);
                let (expert_done_us, recorded_lat_us) = match tier_before {
                    Tier::Vram => {
                        tok_vram += 1;
                        // Wait only if THIS expert was H2D-prefetched and is still in flight.
                        let ready_us = inflight_h2d_done
                            .get(&id)
                            .copied()
                            .unwrap_or(layer_start_us)
                            .max(layer_start_us);
                        (ready_us, t_vram_us + (ready_us - layer_start_us))
                    }
                    Tier::Ram => {
                        tok_ram += 1;
                        // Wait only if THIS expert's NVMe->RAM prefetch is still in flight.
                        let h2d_earliest = inflight_nvme_done
                            .get(&id)
                            .copied()
                            .unwrap_or(layer_start_us)
                            .max(layer_start_us);
                        let tx = pcie_tx.schedule_transfer_at(
                            actual_slab_bytes as usize,
                            h2d_earliest,
                            0,
                        );
                        (tx.end_us, (tx.end_us - layer_start_us).max(0.0))
                    }
                    Tier::Nvme => {
                        tok_nvme += 1;
                        layer_nvme_misses += 1;
                        let (_nvme_start, nvme_end) =
                            nvme_link.schedule_read(actual_slab_bytes, layer_start_us, true);
                        let tx = pcie_tx.schedule_transfer_at(
                            actual_slab_bytes as usize,
                            nvme_end,
                            0,
                        );
                        (tx.end_us, (tx.end_us - layer_start_us).max(0.0))
                    }
                };
                if expert_done_us > layer_io_done_us {
                    layer_io_done_us = expert_done_us;
                }
                let guard = cache
                    .acquire_with_latency(id, recorded_lat_us)
                    .map_err(|e| format!("cache acquire failed: {e}"))?;
                guards.push(guard);
            }

            inflight_nvme_done.retain(|id, _| id.layer != layer_u32);
            inflight_h2d_done.retain(|id, _| id.layer != layer_u32);

            tok_max_layer_misses = tok_max_layer_misses.max(layer_nvme_misses);
            let layer_burst_tail_us = nvme_link.burst_tail_penalty_us(layer_nvme_misses);
            if layer_nvme_misses > 0 {
                layer_io_done_us += layer_burst_tail_us;
            }

            // Issue multi-layer lookahead prefetch (W=1..=3) once layer routing is known,
            // wrapping across token boundaries without issuing past the final token.
            if cfg.enable_prefetch && num_layers > 0 {
                let remaining_layers =
                    (effective_tokens.saturating_sub(tok_idx + 1) * num_layers as usize)
                        + (num_layers as usize).saturating_sub(l + 1);
                let target_count = lookahead_w.min(remaining_layers);
                if target_count > 0 {
                    let mut targets = Vec::with_capacity(target_count);
                    for h in 1..=target_count {
                        targets.push(((l + h) % num_layers as usize) as u32);
                    }
                    let batch = prefetcher.schedule_window_after_layer(
                        &cache,
                        layer_u32,
                        &targets,
                        active,
                    );
                    let pf_earliest_us = layer_start_us + t_dense_layer_us;
                    for id in batch.issued_nvme {
                        let (_s, nvme_end) =
                            nvme_link.schedule_read(actual_slab_bytes, pf_earliest_us, false);
                        inflight_nvme_done.insert(id, nvme_end);
                    }
                    for id in batch.issued_h2d {
                        let tx = pcie_tx.schedule_transfer_at(
                            actual_slab_bytes as usize,
                            pf_earliest_us,
                            1,
                        );
                        inflight_h2d_done.insert(id, tx.end_us);
                    }
                }
            }

            if let Some(ref kv_cache) = kv_cache_opt {
                let kv_page_bytes = kv_cache.layout().page_bytes;
                let mut touch_kv = |pid: KvPageId| -> Result<(), String> {
                    let out = kv_cache
                        .touch_page(pid)
                        .map_err(|e| format!("KV touch failed: {e}"))?;
                    let done_us = match out.source_tier {
                        KvTier::Vram => layer_start_us,
                        KvTier::Ram => {
                            pcie_tx
                                .schedule_transfer_at(kv_page_bytes as usize, layer_start_us, 0)
                                .end_us
                        }
                        KvTier::Nvme => {
                            let (_s, nvme_end) =
                                nvme_link.schedule_read(kv_page_bytes, layer_start_us, true);
                            pcie_tx
                                .schedule_transfer_at(kv_page_bytes as usize, nvme_end, 0)
                                .end_us
                        }
                    };
                    if done_us > layer_io_done_us {
                        layer_io_done_us = done_us;
                    }
                    Ok(())
                };
                if kv_prefill_pages > 0 {
                    let p = (tok_idx as u32 + layer_u32) % kv_prefill_pages;
                    touch_kv(KvPageId::new(1, layer_u32, p))?;
                }
                let tail_id = KvPageId::from_token_offset(
                    1,
                    layer_u32,
                    cfg.kv_context_tokens.saturating_add(tok_idx as u64),
                    EKV_DEFAULT_TOKENS_PER_PAGE,
                );
                touch_kv(tail_id)?;
            }

            let layer_compute_us = t_dense_layer_us + (active.len() as f64 * t_vram_us);
            let layer_compute_done_us = layer_start_us + layer_compute_us;
            let layer_end_us = layer_compute_done_us.max(layer_io_done_us);
            let layer_stall_us = (layer_end_us - layer_compute_done_us).max(0.0);
            layer_stalls_us.push(layer_stall_us);
            sim_clock_us = layer_end_us;
            drop(guards);
        }

        if tok_idx == 0 {
            ttft_ms = sim_clock_us / 1000.0;
        }
        max_token_layer_misses = max_token_layer_misses.max(tok_max_layer_misses);

        let stats_after_tok = cache.stats();
        let pf_nvme_reads_delta = stats_after_tok
            .nvme_prefetch_reads
            .saturating_sub(stats_before_tok.nvme_prefetch_reads);
        let tot = (tok_vram + tok_ram + tok_nvme).max(1) as f64;
        // Include speculative prefetch NVMe reads in queue pressure so circuit breakers
        // observe real bus contention caused by wasted prefetches.
        let nvme_queue_pressure = ((tok_nvme + pf_nvme_reads_delta) as f64 / tot).clamp(0.0, 1.0);
        sum_queue_pressure += nvme_queue_pressure;
        max_queue_pressure = max_queue_pressure.max(nvme_queue_pressure);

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
            nvme_queue_pressure,
        });
    }

    prefetcher.finalize();
    let cache_stats = cache.stats();
    let pf_stats = prefetcher.stats().clone();
    let kv_report = match kv_cache_opt {
        Some(ref kv_cache) => {
            kv_cache.sync_with_shared_budget(&shared_pool);
            KvReport {
                enabled: true,
                stats: kv_cache.stats(),
            }
        }
        None => KvReport::default(),
    };
    let final_pool_snap = shared_pool.snapshot();

    // Enforce physical NVMe and PCIe Gen4 H2D link ceilings (prefetch, demand, and KV share buses).
    let total_nvme_bytes = cache_stats
        .bytes_read_nvme
        .saturating_add(kv_report.stats.bytes_read_nvme);
    let total_h2d_bytes = cache_stats
        .bytes_uploaded_h2d
        .saturating_add(kv_report.stats.bytes_uploaded_h2d);
    let raw_decode_sec = (sim_clock_us / 1_000_000.0).max(1e-9);
    let nvme_bus_sec = nvme_link.busy_until_us / 1_000_000.0;
    let pcie_bus_sec = pcie_tx.makespan_us() / 1_000_000.0;
    let min_nvme_sec = total_nvme_bytes as f64 / (eff_nvme_bw_gbps.max(0.1) * 1e9);
    let min_pcie_sec = total_h2d_bytes as f64 / (eff_pcie_bw_gbps.max(0.1) * 1e9);
    let total_sec = raw_decode_sec
        .max(nvme_bus_sec)
        .max(pcie_bus_sec)
        .max(min_nvme_sec)
        .max(min_pcie_sec);

    let decode_tok_s = effective_tokens as f64 / total_sec;
    let nvme_bytes_per_s = total_nvme_bytes as f64 / total_sec;
    let nvme_throughput_mb_s_decimal = nvme_bytes_per_s / 1_000_000.0;
    let nvme_throughput_mib_s = nvme_bytes_per_s / (1024.0 * 1024.0);
    let pcie_h2d_bytes_per_s = total_h2d_bytes as f64 / total_sec;
    let pcie_h2d_throughput_mb_s_decimal = pcie_h2d_bytes_per_s / 1_000_000.0;
    let pcie_h2d_throughput_mib_s = pcie_h2d_bytes_per_s / (1024.0 * 1024.0);

    let nvme_queue_pressure_mean = if effective_tokens == 0 {
        0.0
    } else {
        sum_queue_pressure / effective_tokens as f64
    };
    let mean_layer_stall_us = if layer_stalls_us.is_empty() {
        0.0
    } else {
        layer_stalls_us.iter().sum::<f64>() / layer_stalls_us.len() as f64
    };
    layer_stalls_us.sort_by(f64::total_cmp);
    let p99_layer_stall_us = percentile_sorted(&layer_stalls_us, 0.99);
    let max_layer_stall_us = layer_stalls_us.last().copied().unwrap_or(0.0);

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
        schema_version: 2,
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
        total_elapsed_s: total_sec,
        ttft_ms,
        prefill_tok_s: decode_tok_s * 3.5, // approximate batched prefill multiplier for report schema
        decode_tok_s,
        nvme_bytes_per_s,
        nvme_throughput_mb_s_decimal,
        nvme_throughput_mib_s,
        nvme_throughput_mb_s: nvme_throughput_mb_s_decimal,
        pcie_h2d_bytes_per_s,
        pcie_h2d_throughput_mb_s_decimal,
        pcie_h2d_throughput_mib_s,
        nvme_queue_pressure_mean,
        nvme_queue_pressure_max: max_queue_pressure,
        nvme_bus_busy_ms: nvme_link.busy_until_us / 1000.0,
        pcie_bus_busy_ms: pcie_tx.makespan_us() / 1000.0,
        p99_layer_stall_us,
        max_layer_stall_us,
        mean_layer_stall_us,
        max_token_layer_misses,
        lookahead_window: lookahead_w,
        shared_pool: final_pool_snap,
        kv: kv_report,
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
    let measured_bytes_per_s = total_bytes as f64 / elapsed_s;
    let measured_mb_s_decimal = measured_bytes_per_s / 1_000_000.0;
    let measured_mib_s = measured_bytes_per_s / (1024.0 * 1024.0);
    let _ = cfg;
    Ok(IoMeasurement {
        enabled: true,
        backend: backend.backend_name().to_string(),
        samples,
        bytes_read: total_bytes,
        elapsed_ms: elapsed_s * 1000.0,
        measured_bytes_per_s,
        measured_mb_s_decimal,
        measured_mib_s,
        measured_mb_s: measured_mb_s_decimal,
    })
}
