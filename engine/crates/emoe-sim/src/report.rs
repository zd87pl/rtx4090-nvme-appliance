//! Simulation report data model and human-readable / JSON formatters.

use emoe_cache::CacheStats;
use emoe_io::StagingStats;
use emoe_kv::{KvCacheStats, PoolBudgetSnapshot};
use emoe_prefetch::PrefetchStats;
use emoe_speculative::ComparisonReport;

use crate::json::JsonWriter;

#[derive(Debug, Clone, Default)]
pub struct KvReport {
    pub enabled: bool,
    pub stats: KvCacheStats,
}

#[derive(Debug, Clone)]
pub struct IoMeasurement {
    pub enabled: bool,
    pub backend: String,
    pub samples: usize,
    pub bytes_read: u64,
    pub elapsed_ms: f64,
    pub measured_bytes_per_s: f64,
    /// Decimal SI MB/s (`bytes / 1e6 / s`).
    pub measured_mb_s_decimal: f64,
    /// Binary MiB/s (`bytes / 2^20 / s`).
    pub measured_mib_s: f64,
    /// Alias matching `measured_mb_s_decimal` (decimal SI MB/s).
    pub measured_mb_s: f64,
}

impl IoMeasurement {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            backend: "none".to_string(),
            samples: 0,
            bytes_read: 0,
            elapsed_ms: 0.0,
            measured_bytes_per_s: 0.0,
            measured_mb_s_decimal: 0.0,
            measured_mib_s: 0.0,
            measured_mb_s: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SimReport {
    pub schema_version: u32,
    pub backend: String,
    pub cuda_backend: String,
    pub device_name: String,
    pub model: String,
    pub workload: String,
    pub tokens: usize,
    pub num_layers: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub sim_slab_bytes: u64,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub nvme_bw_gbps: f64,
    pub pcie_bw_gbps: f64,
    pub vram_bw_gbps: f64,
    pub total_elapsed_s: f64,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    /// Byte-exact NVMe throughput in bytes/sec across demand + prefetch reads.
    pub nvme_bytes_per_s: f64,
    /// Decimal SI NVMe throughput (`nvme_bytes_per_s / 1e6`).
    pub nvme_throughput_mb_s_decimal: f64,
    /// Binary NVMe throughput (`nvme_bytes_per_s / 2^20`).
    pub nvme_throughput_mib_s: f64,
    /// Standardized decimal SI MB/s (`== nvme_throughput_mb_s_decimal`).
    pub nvme_throughput_mb_s: f64,
    /// Byte-exact PCIe H2D upload throughput in bytes/sec.
    pub pcie_h2d_bytes_per_s: f64,
    pub pcie_h2d_throughput_mb_s_decimal: f64,
    pub pcie_h2d_throughput_mib_s: f64,
    pub nvme_queue_pressure_mean: f64,
    pub nvme_queue_pressure_max: f64,
    pub nvme_bus_busy_ms: f64,
    pub pcie_bus_busy_ms: f64,
    pub p99_layer_stall_us: f64,
    pub max_layer_stall_us: f64,
    pub mean_layer_stall_us: f64,
    pub max_token_layer_misses: u64,
    pub lookahead_window: usize,
    pub shared_pool: PoolBudgetSnapshot,
    pub kv: KvReport,
    pub cache: CacheStats,
    pub prefetch: PrefetchStats,
    pub speculative: ComparisonReport,
    pub io_measurement: IoMeasurement,
    pub staging: Option<StagingStats>,
    pub hw_profile_name: Option<String>,
    pub trace_path: Option<String>,
}

impl SimReport {
    pub fn to_table(&self) -> String {
        let mut s = String::new();
        s.push_str("=== emoe-sim Telemetry Report ===\n");
        s.push_str(&format!(
            "Model: {}  ({}L x {}E, top_k={}, slab={:.1} MiB)\n",
            self.model,
            self.num_layers,
            self.num_experts,
            self.top_k,
            self.sim_slab_bytes as f64 / (1024.0 * 1024.0)
        ));
        s.push_str(&format!(
            "Workload: {}  |  Tokens: {}  |  CUDA FFI: {} ({})\n",
            self.workload, self.tokens, self.cuda_backend, self.device_name
        ));
        s.push_str(&format!(
            "Hardware model: VRAM {:.0} GB/s ({:.2} GiB budget) | PCIe {:.1} GB/s | NVMe {:.1} GB/s ({:.2} GiB RAM)\n",
            self.vram_bw_gbps,
            self.vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.pcie_bw_gbps,
            self.nvme_bw_gbps,
            self.ram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ));
        s.push_str("\nThroughput:\n");
        s.push_str(&format!(
            "  Decode tok/s:       {:.2}\n  TTFT (ms):          {:.2}\n  NVMe throughput:    {:.1} MB/s ({:.1} MiB/s)\n  PCIe H2D:           {:.1} MB/s ({:.1} MiB/s)\n  NVMe queue press.:  mean {:.2} | max {:.2}\n",
            self.decode_tok_s,
            self.ttft_ms,
            self.nvme_throughput_mb_s_decimal,
            self.nvme_throughput_mib_s,
            self.pcie_h2d_throughput_mb_s_decimal,
            self.pcie_h2d_throughput_mib_s,
            self.nvme_queue_pressure_mean,
            self.nvme_queue_pressure_max
        ));
        s.push_str("\n3-Tier Expert Cache:\n");
        s.push_str(&format!(
            "  VRAM hits:          {} ({:.1}%)\n",
            self.cache.vram_hits,
            self.cache.vram_hit_rate() * 100.0
        ));
        s.push_str(&format!(
            "  RAM hits:           {} ({:.1}%)\n",
            self.cache.ram_hits,
            self.cache.ram_hit_rate() * 100.0
        ));
        s.push_str(&format!(
            "  NVMe misses:        {} ({:.1}%)\n",
            self.cache.nvme_misses,
            self.cache.nvme_miss_rate() * 100.0
        ));
        s.push_str(&format!(
            "  NVMe bytes:         demand {} | prefetch {} ({:.1}% prefetch)\n",
            self.cache.bytes_read_nvme_demand,
            self.cache.bytes_read_nvme_prefetch,
            self.cache.nvme_prefetch_byte_fraction() * 100.0
        ));
        s.push_str(&format!(
            "  Worst layer:        {:?} (miss {:.1}%, max_misses={}) | stall p99={:.1}us max={:.1}us\n",
            self.cache.worst_layer_id,
            self.cache.worst_layer_miss_rate * 100.0,
            self.cache.max_layer_misses,
            self.p99_layer_stall_us,
            self.max_layer_stall_us
        ));
        s.push_str(&format!(
            "  Promotions:         NVMe->RAM {} | RAM->VRAM {} | NVMe->VRAM {}\n",
            self.cache.promotions_nvme_to_ram,
            self.cache.promotions_ram_to_vram,
            self.cache.promotions_nvme_to_vram
        ));
        s.push_str(&format!(
            "  Evictions / Pins:   VRAM {} | RAM {} | pin_promo {} | pin_evict {} | pinned_now {}\n",
            self.cache.evictions_vram,
            self.cache.evictions_ram,
            self.cache.pin_promotions,
            self.cache.pin_evictions,
            self.cache.pinned_experts_count
        ));
        s.push_str("\nShared Pool & KV Tier:\n");
        s.push_str(&format!(
            "  Pool VRAM (MoE/KV): {:.2} / {:.2} GiB  |  RAM (MoE/KV): {:.2} / {:.2} GiB\n",
            self.shared_pool.moe_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.shared_pool.kv_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.shared_pool.moe_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            self.shared_pool.kv_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ));
        if self.kv.enabled {
            s.push_str(&format!(
                "  KV cache:           VRAM {} ({:.1}%) | RAM {} ({:.1}%) | NVMe {} ({:.1}%) | warmed {} | evict {}\n",
                self.kv.stats.vram_hits,
                self.kv.stats.vram_hit_rate() * 100.0,
                self.kv.stats.ram_hits,
                self.kv.stats.ram_hit_rate() * 100.0,
                self.kv.stats.nvme_misses,
                self.kv.stats.nvme_miss_rate() * 100.0,
                self.kv.stats.prefill_warm_hits,
                self.kv.stats.evictions_total()
            ));
        } else {
            s.push_str("  KV cache:           disabled (opt-in via --kv-tier)\n");
        }
        s.push_str("\nLookahead Prefetcher:\n");
        s.push_str(&format!(
            "  Issued (W={}):       NVMe {} | H2D {}\n",
            self.lookahead_window, self.prefetch.issued_nvme, self.prefetch.issued_h2d
        ));
        s.push_str(&format!(
            "  Outcomes:           useful {} | late {} | wasted {} | expired {} | accuracy {:.1}% | coverage {:.1}%\n",
            self.prefetch.useful_hits,
            self.prefetch.late_hits,
            self.prefetch.wasted_prefetches,
            self.prefetch.expired_inflight,
            self.prefetch.accuracy() * 100.0,
            self.prefetch.coverage() * 100.0
        ));
        s.push_str("\nSpeculative Decoding Comparison (same routing trace):\n");
        s.push_str(&format!(
            "  {:<22} {:>7} {:>10} {:>10} {:>10}\n",
            "Strategy", "Avg K", "tok/s", "vs K=0", "NVMe ratio"
        ));
        for m in [
            &self.speculative.standard,
            &self.speculative.naive_mtp,
            &self.speculative.adaptive,
        ] {
            s.push_str(&format!(
                "  {:<22} {:>7.2} {:>10.2} {:>9.1}% {:>9.2}x\n",
                m.name,
                m.avg_k,
                m.tok_s,
                (m.speedup_vs_standard - 1.0) * 100.0,
                m.relative_nvme_reads
            ));
        }
        s.push_str(&format!(
            "  Adaptive K=0 gate:  {:.1}% of steps  |  vs naive MTP: {:+.1}%\n",
            self.speculative.adaptive_gated_to_zero_frac * 100.0,
            (self.speculative.adaptive.speedup_vs_naive_mtp - 1.0) * 100.0
        ));
        if self.io_measurement.enabled {
            s.push_str(&format!(
                "\nMeasured Local .emoe I/O ({}): {} slabs, {:.2} MiB in {:.2} ms ({:.1} MB/s, {:.1} MiB/s)\n",
                self.io_measurement.backend,
                self.io_measurement.samples,
                self.io_measurement.bytes_read as f64 / (1024.0 * 1024.0),
                self.io_measurement.elapsed_ms,
                self.io_measurement.measured_mb_s_decimal,
                self.io_measurement.measured_mib_s
            ));
        }
        if let Some(ref st) = self.staging {
            s.push_str(&format!(
                "StagingRing:        {} slots, {:.1} MiB total, peak_in_use={}, stalls={}\n",
                st.slot_count,
                st.total_bytes as f64 / (1024.0 * 1024.0),
                st.peak_in_use,
                st.backpressure_stalls
            ));
        }
        if let Some(ref prof) = self.hw_profile_name {
            s.push_str(&format!("Hardware profile:   {prof}\n"));
        }
        if let Some(ref tp) = self.trace_path {
            s.push_str(&format!("Router trace:       {tp}\n"));
        }
        s
    }

    pub fn to_json(&self) -> String {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_u64("schema_version", u64::from(self.schema_version));
        j.kv_str("backend", &self.backend);
        j.kv_str("cuda_backend", &self.cuda_backend);
        j.kv_str("device_name", &self.device_name);
        j.kv_str("model", &self.model);
        j.kv_str("workload", &self.workload);
        j.kv_u64("tokens", self.tokens as u64);
        j.kv_u64("num_layers", u64::from(self.num_layers));
        j.kv_u64("num_experts", u64::from(self.num_experts));
        j.kv_u64("top_k", u64::from(self.top_k));
        j.kv_u64("sim_slab_bytes", self.sim_slab_bytes);
        j.kv_f64("total_elapsed_s", self.total_elapsed_s);
        j.kv_f64("ttft_ms", self.ttft_ms);
        j.kv_f64("prefill_tok_s", self.prefill_tok_s);
        j.kv_f64("decode_tok_s", self.decode_tok_s);
        j.kv_f64("nvme_bytes_per_s", self.nvme_bytes_per_s);
        j.kv_f64(
            "nvme_throughput_mb_s_decimal",
            self.nvme_throughput_mb_s_decimal,
        );
        j.kv_f64("nvme_throughput_mib_s", self.nvme_throughput_mib_s);
        j.kv_f64("nvme_throughput_mb_s", self.nvme_throughput_mb_s);
        j.kv_f64("pcie_h2d_bytes_per_s", self.pcie_h2d_bytes_per_s);
        j.kv_f64(
            "pcie_h2d_throughput_mb_s_decimal",
            self.pcie_h2d_throughput_mb_s_decimal,
        );
        j.kv_f64(
            "pcie_h2d_throughput_mib_s",
            self.pcie_h2d_throughput_mib_s,
        );
        j.kv_f64("vram_hit_rate", self.cache.vram_hit_rate());
        j.kv_f64("ram_hit_rate", self.cache.ram_hit_rate());
        j.kv_f64("nvme_miss_rate", self.cache.nvme_miss_rate());
        j.kv_u64_opt("worst_layer_id", self.cache.worst_layer_id.map(u64::from));
        j.kv_f64("worst_layer_miss_rate", self.cache.worst_layer_miss_rate);
        j.kv_f64("p99_layer_stall_us", self.p99_layer_stall_us);
        j.kv_f64("max_layer_stall_us", self.max_layer_stall_us);
        j.kv_f64("mean_layer_stall_us", self.mean_layer_stall_us);

        j.key("io");
        j.begin_obj();
        j.kv_f64("nvme_bytes_per_s", self.nvme_bytes_per_s);
        j.kv_f64(
            "nvme_throughput_mb_s_decimal",
            self.nvme_throughput_mb_s_decimal,
        );
        j.kv_f64("nvme_throughput_mib_s", self.nvme_throughput_mib_s);
        j.kv_f64("nvme_throughput_mb_s", self.nvme_throughput_mb_s);
        j.kv_f64("pcie_h2d_bytes_per_s", self.pcie_h2d_bytes_per_s);
        j.kv_f64(
            "pcie_h2d_throughput_mb_s_decimal",
            self.pcie_h2d_throughput_mb_s_decimal,
        );
        j.kv_f64(
            "pcie_h2d_throughput_mib_s",
            self.pcie_h2d_throughput_mib_s,
        );
        j.kv_f64("nvme_queue_pressure_mean", self.nvme_queue_pressure_mean);
        j.kv_f64("nvme_queue_pressure_max", self.nvme_queue_pressure_max);
        j.kv_f64("nvme_bus_busy_ms", self.nvme_bus_busy_ms);
        j.kv_f64("pcie_bus_busy_ms", self.pcie_bus_busy_ms);
        j.kv_f64("nvme_bw_gbps", self.nvme_bw_gbps);
        j.kv_f64("pcie_bw_gbps", self.pcie_bw_gbps);
        j.kv_f64("vram_bw_gbps", self.vram_bw_gbps);
        j.end_obj();

        j.key("cache");
        j.begin_obj();
        j.kv_u64("total_requests", self.cache.total_requests);
        j.kv_u64("vram_hits", self.cache.vram_hits);
        j.kv_u64("ram_hits", self.cache.ram_hits);
        j.kv_u64("nvme_misses", self.cache.nvme_misses);
        j.kv_f64("vram_hit_rate", self.cache.vram_hit_rate());
        j.kv_f64("ram_hit_rate", self.cache.ram_hit_rate());
        j.kv_f64("nvme_miss_rate", self.cache.nvme_miss_rate());
        j.kv_u64("promotions_nvme_to_ram", self.cache.promotions_nvme_to_ram);
        j.kv_u64("promotions_ram_to_vram", self.cache.promotions_ram_to_vram);
        j.kv_u64(
            "promotions_nvme_to_vram",
            self.cache.promotions_nvme_to_vram,
        );
        j.kv_u64("evictions_vram", self.cache.evictions_vram);
        j.kv_u64("evictions_ram", self.cache.evictions_ram);
        j.kv_u64("pin_promotions", self.cache.pin_promotions);
        j.kv_u64("pin_evictions", self.cache.pin_evictions);
        j.kv_u64(
            "pinned_experts_count",
            self.cache.pinned_experts_count as u64,
        );
        j.kv_u64("bytes_read_nvme", self.cache.bytes_read_nvme);
        j.kv_u64("bytes_read_nvme_demand", self.cache.bytes_read_nvme_demand);
        j.kv_u64(
            "bytes_read_nvme_prefetch",
            self.cache.bytes_read_nvme_prefetch,
        );
        j.kv_u64("nvme_prefetch_reads", self.cache.nvme_prefetch_reads);
        j.kv_f64(
            "nvme_prefetch_byte_fraction",
            self.cache.nvme_prefetch_byte_fraction(),
        );
        j.kv_u64("bytes_uploaded_h2d", self.cache.bytes_uploaded_h2d);
        j.kv_u64("zero_copy_hits", self.cache.zero_copy_hits);
        j.kv_u64("vram_used_bytes", self.cache.vram_used_bytes);
        j.kv_u64("vram_pinned_bytes", self.cache.vram_pinned_bytes);
        j.kv_u64("ram_used_bytes", self.cache.ram_used_bytes);
        j.kv_u64("ram_protected_bytes", self.cache.ram_protected_bytes);
        j.kv_u64("decay_epochs", self.cache.decay_epochs);
        j.kv_u64(
            "tail_stall_evictions_avoided",
            self.cache.tail_stall_evictions_avoided,
        );
        j.kv_f64("avg_fetch_latency_us", self.cache.avg_fetch_latency_us());
        j.kv_u64("total_layer_count", self.cache.total_layer_count as u64);
        j.kv_u64("max_layer_misses", self.cache.max_layer_misses);
        j.kv_u64("max_token_layer_misses", self.max_token_layer_misses);
        j.kv_u64_opt("worst_layer_id", self.cache.worst_layer_id.map(u64::from));
        j.kv_f64("worst_layer_miss_rate", self.cache.worst_layer_miss_rate);
        j.kv_f64("p99_layer_stall_us", self.p99_layer_stall_us);
        j.kv_f64("max_layer_stall_us", self.max_layer_stall_us);
        j.kv_f64("mean_layer_stall_us", self.mean_layer_stall_us);
        j.key("layer_hits");
        j.begin_arr();
        for &v in &self.cache.layer_hits {
            j.push_u64(v);
        }
        j.end_arr();
        j.key("layer_vram_hits");
        j.begin_arr();
        for &v in &self.cache.layer_vram_hits {
            j.push_u64(v);
        }
        j.end_arr();
        j.key("layer_ram_hits");
        j.begin_arr();
        for &v in &self.cache.layer_ram_hits {
            j.push_u64(v);
        }
        j.end_arr();
        j.key("layer_misses");
        j.begin_arr();
        for &v in &self.cache.layer_misses {
            j.push_u64(v);
        }
        j.end_arr();
        j.key("layer_miss_rates");
        j.begin_arr();
        for l in 0..self.cache.layer_hits.len() {
            j.push_f64(self.cache.layer_miss_rate(l as u32));
        }
        j.end_arr();
        j.end_obj();

        j.key("shared_pool");
        j.begin_obj();
        j.kv_u64("total_vram_bytes", self.shared_pool.total_vram_bytes);
        j.kv_u64("total_ram_bytes", self.shared_pool.total_ram_bytes);
        j.kv_u64("moe_vram_bytes", self.shared_pool.moe_vram_bytes);
        j.kv_u64("kv_vram_bytes", self.shared_pool.kv_vram_bytes);
        j.kv_u64("moe_ram_bytes", self.shared_pool.moe_ram_bytes);
        j.kv_u64("kv_ram_bytes", self.shared_pool.kv_ram_bytes);
        j.end_obj();

        j.key("kv");
        j.begin_obj();
        j.kv_bool("enabled", self.kv.enabled);
        j.kv_u64("total_requests", self.kv.stats.total_requests());
        j.kv_u64("vram_hits", self.kv.stats.vram_hits);
        j.kv_u64("ram_hits", self.kv.stats.ram_hits);
        j.kv_u64("nvme_misses", self.kv.stats.nvme_misses);
        j.kv_f64("vram_hit_rate", self.kv.stats.vram_hit_rate());
        j.kv_f64("ram_hit_rate", self.kv.stats.ram_hit_rate());
        j.kv_f64("nvme_miss_rate", self.kv.stats.nvme_miss_rate());
        j.kv_u64("evictions_vram", self.kv.stats.evictions_vram);
        j.kv_u64("evictions_ram", self.kv.stats.evictions_ram);
        j.kv_u64("evictions_total", self.kv.stats.evictions_total());
        j.kv_u64("sessions_evicted", self.kv.stats.sessions_evicted);
        j.kv_u64("prefill_warmed_pages", self.kv.stats.prefill_warmed_pages);
        j.kv_u64("prefill_warm_hits", self.kv.stats.prefill_warm_hits);
        j.kv_u64("bytes_read_nvme", self.kv.stats.bytes_read_nvme);
        j.kv_u64(
            "bytes_read_nvme_demand",
            self.kv.stats.bytes_read_nvme_demand,
        );
        j.kv_u64(
            "bytes_read_nvme_prefill",
            self.kv.stats.bytes_read_nvme_prefill,
        );
        j.kv_f64(
            "nvme_prefill_byte_fraction",
            self.kv.stats.nvme_prefill_byte_fraction(),
        );
        j.kv_u64("bytes_uploaded_h2d", self.kv.stats.bytes_uploaded_h2d);
        j.kv_u64(
            "sub_page_amplification_bytes",
            self.kv.stats.sub_page_amplification_bytes,
        );
        j.kv_u64("vram_used_bytes", self.kv.stats.vram_used_bytes);
        j.kv_u64("ram_used_bytes", self.kv.stats.ram_used_bytes);
        j.kv_u64("vram_budget_bytes", self.kv.stats.vram_budget_bytes);
        j.kv_u64("ram_budget_bytes", self.kv.stats.ram_budget_bytes);
        j.kv_u64(
            "resident_vram_pages",
            self.kv.stats.resident_vram_pages as u64,
        );
        j.kv_u64(
            "resident_ram_pages",
            self.kv.stats.resident_ram_pages as u64,
        );
        j.kv_u64("registered_pages", self.kv.stats.registered_pages as u64);
        j.kv_u64("max_layer_misses", self.kv.stats.max_layer_misses);
        j.kv_u64_opt("worst_layer_id", self.kv.stats.worst_layer_id.map(u64::from));
        j.kv_f64("worst_layer_miss_rate", self.kv.stats.worst_layer_miss_rate);
        j.key("layer_hits");
        j.begin_arr();
        for &v in &self.kv.stats.layer_hits {
            j.push_u64(v);
        }
        j.end_arr();
        j.key("layer_misses");
        j.begin_arr();
        for &v in &self.kv.stats.layer_misses {
            j.push_u64(v);
        }
        j.end_arr();
        j.end_obj();

        j.key("prefetch");
        j.begin_obj();
        j.kv_u64("lookahead_window", self.lookahead_window as u64);
        j.kv_u64("issued_nvme", self.prefetch.issued_nvme);
        j.kv_u64("issued_h2d", self.prefetch.issued_h2d);
        j.kv_u64("useful_hits", self.prefetch.useful_hits);
        j.kv_u64("late_hits", self.prefetch.late_hits);
        j.kv_u64("wasted_prefetches", self.prefetch.wasted_prefetches);
        j.kv_u64("expired_inflight", self.prefetch.expired_inflight);
        j.kv_u64("skipped_resident", self.prefetch.skipped_resident);
        j.kv_u64("skipped_low_conf", self.prefetch.skipped_low_conf);
        j.kv_u64("skipped_queue_full", self.prefetch.skipped_queue_full);
        j.kv_f64("accuracy", self.prefetch.accuracy());
        j.kv_f64("coverage", self.prefetch.coverage());
        j.end_obj();

        j.key("speculative");
        j.begin_obj();
        j.kv_f64("standard_tok_s", self.speculative.standard.tok_s);
        j.kv_f64("naive_mtp_tok_s", self.speculative.naive_mtp.tok_s);
        j.kv_f64("adaptive_tok_s", self.speculative.adaptive.tok_s);
        j.kv_f64("avg_k_adaptive", self.speculative.adaptive.avg_k);
        j.kv_f64(
            "naive_mtp_vs_standard",
            self.speculative.naive_mtp.speedup_vs_standard,
        );
        j.kv_f64(
            "speedup_vs_standard",
            self.speculative.adaptive.speedup_vs_standard,
        );
        j.kv_f64(
            "speedup_vs_naive_mtp",
            self.speculative.adaptive.speedup_vs_naive_mtp,
        );
        j.kv_f64(
            "adaptive_gated_to_zero_frac",
            self.speculative.adaptive_gated_to_zero_frac,
        );
        j.end_obj();

        j.key("io_measurement");
        j.begin_obj();
        j.kv_bool("enabled", self.io_measurement.enabled);
        j.kv_str("backend", &self.io_measurement.backend);
        j.kv_u64("samples", self.io_measurement.samples as u64);
        j.kv_u64("bytes_read", self.io_measurement.bytes_read);
        j.kv_f64("elapsed_ms", self.io_measurement.elapsed_ms);
        j.kv_f64("measured_bytes_per_s", self.io_measurement.measured_bytes_per_s);
        j.kv_f64(
            "measured_mb_s_decimal",
            self.io_measurement.measured_mb_s_decimal,
        );
        j.kv_f64("measured_mib_s", self.io_measurement.measured_mib_s);
        j.kv_f64("measured_mb_s", self.io_measurement.measured_mb_s);
        j.end_obj();

        if let Some(ref st) = self.staging {
            j.key("staging");
            j.begin_obj();
            j.kv_u64("slot_count", st.slot_count as u64);
            j.kv_u64("slot_bytes", st.slot_bytes as u64);
            j.kv_u64("total_bytes", st.total_bytes as u64);
            j.kv_u64("peak_in_use", st.peak_in_use as u64);
            j.kv_u64("backpressure_stalls", st.backpressure_stalls);
            j.end_obj();
        }
        if let Some(ref prof) = self.hw_profile_name {
            j.kv_str("hw_profile", prof);
        }
        if let Some(ref tp) = self.trace_path {
            j.kv_str("trace_path", tp);
        }

        j.end_obj();
        j.finish()
    }
}
