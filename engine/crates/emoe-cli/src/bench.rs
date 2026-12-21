//! Shared helpers for `emoe bench-io` and `emoe bench-pcie`.

use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use emoe_format::{SlabEntry, SplitMix64};
use emoe_io::{AlignedBuf, PAGE_ALIGN};
use emoe_sim::json::JsonWriter;

pub const DEFAULT_PCIE_SIZES: &[usize] = &[
    64 * 1024,
    256 * 1024,
    1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
    64 * 1024 * 1024,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoAccessMode {
    Seq,
    Rand,
    Zipf,
    Random4k,
}

impl IoAccessMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Seq => "seq",
            Self::Rand => "rand",
            Self::Zipf => "zipf",
            Self::Random4k => "4k",
        }
    }
}

impl fmt::Display for IoAccessMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for IoAccessMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "seq" | "sequential" => Ok(Self::Seq),
            "rand" | "random" => Ok(Self::Rand),
            "zipf" => Ok(Self::Zipf),
            "4k" | "rand4k" | "random-4k" => Ok(Self::Random4k),
            other => Err(format!(
                "unknown access mode '{other}' (expected seq, rand, zipf, or 4k)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThroughputUnits {
    pub bytes_per_s: f64,
    /// Decimal MB/s (`10^6` bytes/s).
    pub mb_s: f64,
    /// Binary MiB/s (`2^20` bytes/s).
    pub mib_s: f64,
    /// Decimal GB/s (`10^9` bytes/s).
    pub gb_s: f64,
}

impl ThroughputUnits {
    pub fn from_bytes_and_secs(bytes: u64, elapsed_s: f64) -> Self {
        let secs = elapsed_s.max(1e-9);
        let bps = bytes as f64 / secs;
        Self {
            bytes_per_s: bps,
            mb_s: bps / 1_000_000.0,
            mib_s: bps / (1024.0 * 1024.0),
            gb_s: bps / 1_000_000_000.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatencyHistogram {
    pub samples: usize,
    pub min_us: f64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub max_us: f64,
}

impl LatencyHistogram {
    pub fn from_nanos(samples_ns: &[u64]) -> Self {
        if samples_ns.is_empty() {
            return Self {
                samples: 0,
                min_us: 0.0,
                mean_us: 0.0,
                p50_us: 0.0,
                p95_us: 0.0,
                p99_us: 0.0,
                p999_us: 0.0,
                max_us: 0.0,
            };
        }
        let mut sorted = samples_ns.to_vec();
        sorted.sort_unstable();
        let sum_ns: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
        let mean_us = (sum_ns as f64 / sorted.len() as f64) / 1000.0;
        Self {
            samples: sorted.len(),
            min_us: sorted[0] as f64 / 1000.0,
            mean_us,
            p50_us: percentile_us(&sorted, 50.0),
            p95_us: percentile_us(&sorted, 95.0),
            p99_us: percentile_us(&sorted, 99.0),
            p999_us: percentile_us(&sorted, 99.9),
            max_us: sorted[sorted.len() - 1] as f64 / 1000.0,
        }
    }

    pub fn write_json_fields(&self, j: &mut JsonWriter) {
        j.kv_u64("samples", self.samples as u64);
        j.kv_f64("min_us", self.min_us);
        j.kv_f64("mean_us", self.mean_us);
        j.kv_f64("p50_us", self.p50_us);
        j.kv_f64("p95_us", self.p95_us);
        j.kv_f64("p99_us", self.p99_us);
        j.kv_f64("p999_us", self.p999_us);
        j.kv_f64("max_us", self.max_us);
    }
}

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.len() == 1 {
        return sorted_ns[0] as f64 / 1000.0;
    }
    let rank = (pct.clamp(0.0, 100.0) / 100.0) * (sorted_ns.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    let lo_v = sorted_ns[lo] as f64;
    let hi_v = sorted_ns[hi] as f64;
    (lo_v + (hi_v - lo_v) * frac) / 1000.0
}

pub fn parse_positive_usize_csv(raw: &str, flag: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("empty entry in {flag} list '{raw}'"));
        }
        let val = trimmed
            .parse::<usize>()
            .map_err(|e| format!("invalid integer '{trimmed}' in {flag}: {e}"))?;
        if val == 0 {
            return Err(format!("{flag} entries must be >= 1 (got 0)"));
        }
        out.push(val);
    }
    if out.is_empty() {
        return Err(format!("{flag} requires at least one value"));
    }
    Ok(out)
}

/// Compute staging ring slot count without the old `.clamp(2, 16)` ceiling.
///
/// - When `--staging-mb` is explicitly provided, derive slots from that byte budget
///   (minimum 2, capped only by `iterations.max(queue_depth).max(2)` so tiny tests do
///   not lock thousands of unused slots).
/// - Otherwise size the ring to cover the requested `queue_depth` directly (minimum 2).
pub fn compute_slot_count(
    staging_mb_explicit: Option<usize>,
    queue_depth: usize,
    unit_bytes: usize,
    iterations: usize,
) -> usize {
    let unit = unit_bytes.max(PAGE_ALIGN);
    let qd = queue_depth.max(2);
    if let Some(mb) = staging_mb_explicit {
        let budget_bytes = mb.max(1).saturating_mul(1024 * 1024);
        let budget_slots = (budget_bytes / unit).max(2);
        budget_slots.min(iterations.max(qd).max(2)).max(2)
    } else {
        qd
    }
}

pub fn build_zipf_cdf(n: usize, alpha: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(n);
    let mut sum = 0.0;
    for i in 1..=n {
        sum += 1.0 / (i as f64).powf(alpha);
        cdf.push(sum);
    }
    if sum > 0.0 {
        for v in &mut cdf {
            *v /= sum;
        }
    }
    cdf
}

pub fn sample_cdf(cdf: &[f64], u: f64) -> usize {
    for (i, &p) in cdf.iter().enumerate() {
        if u <= p {
            return i;
        }
    }
    cdf.len().saturating_sub(1)
}

pub struct PlannedRead {
    pub file_offset: u64,
    pub read_len: usize,
    pub crc: Option<(u32, usize)>,
}

pub fn select_read_op(
    mode: IoAccessMode,
    step: usize,
    slabs: &[SlabEntry],
    rng: &mut SplitMix64,
    zipf_cdf: &[f64],
    verify_crc_enabled: bool,
) -> PlannedRead {
    let slab_idx = match mode {
        IoAccessMode::Seq => step % slabs.len(),
        IoAccessMode::Rand | IoAccessMode::Random4k => (rng.next_u64() as usize) % slabs.len(),
        IoAccessMode::Zipf => sample_cdf(zipf_cdf, rng.next_f64()),
    };
    let slab = &slabs[slab_idx];
    if mode == IoAccessMode::Random4k {
        let pages = (slab.padded_bytes / PAGE_ALIGN as u64).max(1);
        let page_idx = rng.next_u64() % pages;
        PlannedRead {
            file_offset: slab.file_offset + page_idx * PAGE_ALIGN as u64,
            read_len: PAGE_ALIGN.min(slab.padded_bytes as usize).max(PAGE_ALIGN),
            crc: None,
        }
    } else {
        let crc = if verify_crc_enabled {
            Some((slab.crc32c, slab.payload_bytes as usize))
        } else {
            None
        };
        PlannedRead {
            file_offset: slab.file_offset,
            read_len: slab.padded_bytes as usize,
            crc,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PcieBenchEntry {
    pub size_bytes: usize,
    pub memory_kind: String,
    pub iterations: usize,
    pub pinned: bool,
    pub elapsed_ms: f64,
    pub units: ThroughputUnits,
    pub latency: LatencyHistogram,
}

#[derive(Debug, Clone)]
pub struct PcieBenchReport {
    pub probe_kind: String,
    pub cuda_runtime_found: bool,
    pub cuda_runtime_path: Option<String>,
    pub cuda_h2d_available: bool,
    pub cuda_note: String,
    pub pin_succeeded: bool,
    pub pin_error: Option<String>,
    pub entries: Vec<PcieBenchEntry>,
}

impl PcieBenchReport {
    pub fn to_json(&self) -> String {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_u64("schema_version", 1);
        j.kv_str("probe_kind", &self.probe_kind);
        j.kv_bool("cuda_runtime_found", self.cuda_runtime_found);
        j.kv_str_opt("cuda_runtime_path", self.cuda_runtime_path.as_deref());
        j.kv_bool("cuda_h2d_available", self.cuda_h2d_available);
        j.kv_str("cuda_note", &self.cuda_note);
        j.kv_bool("pin_succeeded", self.pin_succeeded);
        j.kv_str_opt("pin_error", self.pin_error.as_deref());
        j.key("results");
        j.begin_arr();
        for e in &self.entries {
            j.begin_obj();
            j.kv_u64("size_bytes", e.size_bytes as u64);
            j.kv_str("memory_kind", &e.memory_kind);
            j.kv_bool("pinned", e.pinned);
            j.kv_u64("iterations", e.iterations as u64);
            j.kv_f64("elapsed_ms", e.elapsed_ms);
            j.kv_f64("bytes_per_s", e.units.bytes_per_s);
            j.kv_f64("throughput_mb_s", e.units.mb_s);
            j.kv_f64("throughput_mib_s", e.units.mib_s);
            j.kv_f64("throughput_gb_s", e.units.gb_s);
            j.key("latency_us");
            j.begin_obj();
            e.latency.write_json_fields(&mut j);
            j.end_obj();
            j.end_obj();
        }
        j.end_arr();
        j.end_obj();
        j.finish()
    }

    pub fn to_table(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "bench-pcie [{} | cuda_runtime_found={} | cuda_h2d_available={}]\n",
            self.probe_kind, self.cuda_runtime_found, self.cuda_h2d_available
        ));
        s.push_str(&format!("note: {}\n", self.cuda_note));
        if let Some(ref err) = self.pin_error {
            s.push_str(&format!("pin_warning: {err}\n"));
        }
        s.push_str(&format!(
            "{:<12} {:>10} {:>12} {:>12} {:>10} {:>10} {:>10}\n",
            "Kind", "Size", "MB/s", "MiB/s", "p50_us", "p95_us", "p99_us"
        ));
        for e in &self.entries {
            s.push_str(&format!(
                "{:<12} {:>8}K {:>12.1} {:>12.1} {:>10.2} {:>10.2} {:>10.2}\n",
                e.memory_kind,
                e.size_bytes / 1024,
                e.units.mb_s,
                e.units.mib_s,
                e.latency.p50_us,
                e.latency.p95_us,
                e.latency.p99_us
            ));
        }
        s
    }
}

pub fn detect_cuda_runtime_path() -> Option<String> {
    let candidates = [
        "/opt/cuda/lib64/libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/lib/libcudart.so",
        "/usr/lib/x86_64-linux-gnu/libcudart.so",
    ];
    for c in candidates {
        if Path::new(c).exists() {
            return Some(c.to_string());
        }
    }
    None
}

/// Pure-Rust host staging benchmark comparing pageable vs `mlock`-pinned `AlignedBuf` copies.
/// Does not link `libcudart.so` directly (avoids changing `emoe-cli/Cargo.toml`); full CUDA
/// H2D DMA measurement is performed on RTX 4090 Linux hosts by `tools/calibrate_silicon.py`.
pub fn run_host_pcie_bench(sizes: &[usize], iterations: usize) -> Result<PcieBenchReport, String> {
    let iters = iterations.max(1);
    let cuda_runtime_path = detect_cuda_runtime_path();
    let cuda_runtime_found = cuda_runtime_path.is_some();
    let cuda_note = if cuda_runtime_found {
        "libcudart.so detected; pure-Rust emoe bench-pcie measures host pageable vs mlock staging only (use tools/calibrate_silicon.py for CUDA H2D DMA probe)".to_string()
    } else {
        "CUDA runtime not found; reporting pure-Rust host pageable vs mlock staging bandwidth (non-DMA fallback)".to_string()
    };

    let mut entries = Vec::with_capacity(sizes.len() * 2);
    let mut pin_succeeded = true;
    let mut pin_error: Option<String> = None;

    for &size in sizes {
        let aligned_size = (size + PAGE_ALIGN - 1) & !(PAGE_ALIGN - 1);
        let mut src_pageable =
            AlignedBuf::new_page_aligned(aligned_size, false).map_err(|e| e.to_string())?;
        let mut dst_pageable =
            AlignedBuf::new_page_aligned(aligned_size, false).map_err(|e| e.to_string())?;
        init_pattern(src_pageable.as_mut_slice());
        entries.push(time_copy_loop(
            "pageable",
            aligned_size,
            false,
            iters,
            src_pageable.as_slice(),
            dst_pageable.as_mut_slice(),
        ));

        match (
            AlignedBuf::new_page_aligned(aligned_size, true),
            AlignedBuf::new_page_aligned(aligned_size, true),
        ) {
            (Ok(mut src_pin), Ok(mut dst_pin)) => {
                let pinned = src_pin.is_pinned() && dst_pin.is_pinned();
                if !pinned {
                    pin_succeeded = false;
                }
                init_pattern(src_pin.as_mut_slice());
                entries.push(time_copy_loop(
                    "mlock_pinned",
                    aligned_size,
                    pinned,
                    iters,
                    src_pin.as_slice(),
                    dst_pin.as_mut_slice(),
                ));
            }
            (Err(e), _) | (_, Err(e)) => {
                pin_succeeded = false;
                if pin_error.is_none() {
                    pin_error = Some(format!(
                        "mlock staging unavailable for {aligned_size} bytes: {e}"
                    ));
                }
            }
        }
    }

    Ok(PcieBenchReport {
        probe_kind: "host_staging_cpu_only".to_string(),
        cuda_runtime_found,
        cuda_runtime_path,
        cuda_h2d_available: false,
        cuda_note,
        pin_succeeded,
        pin_error,
        entries,
    })
}

fn init_pattern(buf: &mut [u8]) {
    for (i, b) in buf.iter_mut().step_by(64).enumerate() {
        *b = (i as u8).wrapping_mul(31).wrapping_add(7);
    }
}

fn time_copy_loop(
    kind: &str,
    size_bytes: usize,
    pinned: bool,
    iterations: usize,
    src: &[u8],
    dst: &mut [u8],
) -> PcieBenchEntry {
    // One warmup pass
    dst.copy_from_slice(src);
    std::hint::black_box(dst[0]);

    let mut samples_ns = Vec::with_capacity(iterations);
    let wall_start = Instant::now();
    for _ in 0..iterations {
        let t0 = Instant::now();
        dst.copy_from_slice(src);
        std::hint::black_box(dst[dst.len().saturating_sub(1)]);
        samples_ns.push(t0.elapsed().as_nanos() as u64);
    }
    let elapsed_s = wall_start.elapsed().as_secs_f64().max(1e-9);
    let total_bytes = (size_bytes as u64).saturating_mul(iterations as u64);
    PcieBenchEntry {
        size_bytes,
        memory_kind: kind.to_string(),
        iterations,
        pinned,
        elapsed_ms: elapsed_s * 1000.0,
        units: ThroughputUnits::from_bytes_and_secs(total_bytes, elapsed_s),
        latency: LatencyHistogram::from_nanos(&samples_ns),
    }
}
