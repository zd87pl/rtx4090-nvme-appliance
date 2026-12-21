//! Shared command dispatcher for `emoe`, `emoe-pack`, and `emoe-sim`.

pub mod args;
pub mod bench;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use emoe_format::{
    generate_synthetic_emoe, hex_digest, repack_gguf_to_emoe, EmoeReader, QuantType, RepackOptions,
    SplitMix64, SyntheticModelConfig,
};
use emoe_io::{
    IoBackend, IoError, LinuxDirectIoBackend, LinuxIoUringBackend, PosixPreadBackend, StagingRing,
    UringOpenOptions, PAGE_ALIGN,
};
use emoe_sim::json::JsonWriter;
use emoe_sim::{run_simulation, SimConfig, WorkloadKind};

use crate::args::ArgCursor;
use crate::bench::{
    build_zipf_cdf, compute_slot_count, parse_positive_usize_csv, run_host_pcie_bench,
    select_read_op, IoAccessMode, LatencyHistogram, ThroughputUnits, DEFAULT_PCIE_SIZES,
};

pub fn run_cli(raw_args: Vec<String>, forced_subcmd: Option<&str>) -> i32 {
    let mut iter = raw_args.into_iter();
    let bin = iter.next().unwrap_or_else(|| "emoe".to_string());
    let mut rest: Vec<String> = iter.collect();

    if rest.iter().any(|a| a == "-h" || a == "--help") && forced_subcmd.is_none() && rest.len() == 1
    {
        print_help(&bin);
        return 0;
    }

    let subcmd = if let Some(forced) = forced_subcmd {
        if rest.first().map(String::as_str) == Some(forced) {
            rest.remove(0);
        }
        forced.to_string()
    } else if let Some(first) = rest.first().cloned() {
        if first == "-h" || first == "--help" || first == "help" {
            print_help(&bin);
            return 0;
        }
        rest.remove(0);
        first
    } else {
        print_help(&bin);
        return 2;
    };

    let res = match subcmd.as_str() {
        "pack" => cmd_pack(rest),
        "verify" => cmd_verify(rest),
        "inspect" => cmd_inspect(rest),
        "sim" => cmd_sim(rest),
        "bench-io" => cmd_bench_io(rest),
        "bench-pcie" => cmd_bench_pcie(rest),
        other => Err(format!(
            "unknown subcommand '{other}'. Run '{bin} --help' for usage."
        )),
    };

    match res {
        Ok(()) => 0,
        Err(msg) => {
            if msg == "__HELP__" {
                0
            } else {
                eprintln!("error: {msg}");
                1
            }
        }
    }
}

fn print_help(bin: &str) {
    println!(
        "{bin} - Custom 3-tier NVMe/RAM/VRAM MoE engine CLI

USAGE:
  {bin} <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  pack       Generate synthetic .emoe or repack GGUF v2/v3 into 4096B-aligned .emoe
  verify     Verify .emoe header CRC32C, slab alignment/CRC32C, and optional SHA-256
  inspect    Print .emoe header metadata, slab summary, and router prior count
  sim        Run end-to-end 3-tier cache + prefetcher + speculative decode simulation
  bench-io   Benchmark aligned async reads against an .emoe archive using StagingRing
  bench-pcie Benchmark host pageable vs mlock-pinned staging bandwidth (CUDA probe hook)"
    );
}

fn cmd_pack(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut output: Option<PathBuf> = None;
    let mut input_gguf: Option<PathBuf> = None;
    let mut name = "synthetic-moe".to_string();
    let mut layers = 8u32;
    let mut experts = 16u32;
    let mut top_k = 2u32;
    let mut hidden_dim = 256u32;
    let mut intermediate_dim = 512u32;
    let mut quant = QuantType::Q4_0;
    let mut slab_bytes: Option<usize> = Some(16 * 1024);
    let mut mixed_quant = false;
    let mut include_priors = true;
    let mut enable_sha256 = true;
    let mut seed = 42u64;
    let mut json_out = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: emoe pack --output <file.emoe> [--input-gguf <in.gguf>] \
[--name N] [--layers L] [--experts E] [--top-k K] [--hidden-dim H] [--intermediate-dim I] \
[--quant Q4_0|Q8_0|...] [--slab-bytes N|0] [--mixed-quant] [--no-router-priors] \
[--no-sha256] [--seed S] [--json]"
                );
                return Err("__HELP__".into());
            }
            "-o" | "--output" => output = Some(PathBuf::from(c.next_value("--output")?)),
            "--input-gguf" => input_gguf = Some(PathBuf::from(c.next_value("--input-gguf")?)),
            "--name" => name = c.next_value("--name")?,
            "--layers" => layers = c.parse_value("--layers")?,
            "--experts" => experts = c.parse_value("--experts")?,
            "--top-k" => top_k = c.parse_value("--top-k")?,
            "--hidden-dim" => hidden_dim = c.parse_value("--hidden-dim")?,
            "--intermediate-dim" => intermediate_dim = c.parse_value("--intermediate-dim")?,
            "--quant" => {
                let q = c.next_value("--quant")?;
                quant = q.parse::<QuantType>().map_err(|e| e.to_string())?;
            }
            "--slab-bytes" => {
                let v: usize = c.parse_value("--slab-bytes")?;
                slab_bytes = if v == 0 { None } else { Some(v) };
            }
            "--mixed-quant" => mixed_quant = true,
            "--no-router-priors" => include_priors = false,
            "--no-sha256" => enable_sha256 = false,
            "--seed" => seed = c.parse_value("--seed")?,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag for pack: {other}")),
        }
    }

    let out_path = output.ok_or_else(|| "pack requires --output <file.emoe>".to_string())?;
    let header = if let Some(gguf_path) = input_gguf {
        repack_gguf_to_emoe(
            &gguf_path,
            &out_path,
            &RepackOptions {
                alignment: 4096,
                enable_slab_crc32c: true,
                enable_file_sha256: enable_sha256,
                sidecar_output: None,
            },
        )
        .map_err(|e| format!("repack failed: {e}"))?
    } else {
        let cfg = SyntheticModelConfig {
            model_name: name,
            num_layers: layers,
            num_experts_per_layer: experts,
            top_k: top_k.min(experts).max(1),
            hidden_dim,
            intermediate_dim,
            quant_type: quant,
            slab_bytes_override: slab_bytes,
            mixed_quant,
            include_router_priors: include_priors,
            seed,
            enable_slab_crc32c: true,
            enable_file_sha256: enable_sha256,
            ..SyntheticModelConfig::default()
        };
        generate_synthetic_emoe(&out_path, &cfg).map_err(|e| format!("pack failed: {e}"))?
    };

    if json_out {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_str("path", &out_path.display().to_string());
        j.kv_str("model", &header.model_name);
        j.kv_str("source", &header.source_desc);
        j.kv_u64("alignment", header.alignment);
        j.kv_u64("num_layers", u64::from(header.num_layers));
        j.kv_u64(
            "num_experts_per_layer",
            u64::from(header.num_experts_per_layer),
        );
        j.kv_u64("slab_count", header.slab_count);
        j.kv_u64("total_file_bytes", header.total_file_bytes);
        j.kv_str("quant", header.quant_type.as_str());
        j.kv_bool("has_router_stats", header.has_router_stats());
        j.end_obj();
        println!("{}", j.finish());
    } else {
        println!(
            "Packed {} -> {} ({} slabs, {} bytes, align={}B, quant={}, source={})",
            header.model_name,
            out_path.display(),
            header.slab_count,
            header.total_file_bytes,
            header.alignment,
            header.quant_type,
            header.source_desc
        );
    }
    Ok(())
}

fn cmd_verify(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut input: Option<PathBuf> = None;
    let mut verify_sha = true;
    let mut json_out = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("USAGE: emoe verify <file.emoe> [--skip-sha256] [--json]");
                return Err("__HELP__".into());
            }
            "-i" | "--input" => input = Some(PathBuf::from(c.next_value("--input")?)),
            "--skip-sha256" => verify_sha = false,
            "--json" => json_out = true,
            pos if !pos.starts_with('-') && input.is_none() => input = Some(PathBuf::from(pos)),
            other => return Err(format!("unknown flag for verify: {other}")),
        }
    }

    let path = input.ok_or_else(|| "verify requires <file.emoe>".to_string())?;
    let reader = EmoeReader::open(&path).map_err(|e| format!("open failed: {e}"))?;
    let rep = reader
        .verify_all(verify_sha)
        .map_err(|e| format!("verification failed: {e}"))?;

    if json_out {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_str("status", "ok");
        j.kv_str("path", &rep.path.display().to_string());
        j.kv_u64("total_file_bytes", rep.total_file_bytes);
        j.kv_u64("alignment", rep.alignment);
        j.kv_u64("slab_count", rep.slab_count as u64);
        j.kv_u64("aligned_slabs", rep.aligned_slabs as u64);
        j.kv_u64("crc_checked_slabs", rep.crc_checked_slabs as u64);
        j.kv_u64("router_priors_count", rep.router_priors_count as u64);
        j.kv_bool("sha256_verified", rep.sha256_verified);
        if let Some(ref h) = rep.sha256_hex {
            j.kv_str("sha256", h);
        }
        j.end_obj();
        println!("{}", j.finish());
    } else {
        println!(
            "VERIFY OK: {} | {} bytes | align={}B | slabs={}/{} aligned | crc32c={} | sha256={} | priors={}",
            rep.path.display(),
            rep.total_file_bytes,
            rep.alignment,
            rep.aligned_slabs,
            rep.slab_count,
            rep.crc_checked_slabs,
            if rep.sha256_verified { "ok" } else { "skipped" },
            rep.router_priors_count
        );
    }
    Ok(())
}

fn cmd_inspect(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut input: Option<PathBuf> = None;
    let mut show_slabs = 8usize;
    let mut json_out = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("USAGE: emoe inspect <file.emoe> [--show-slabs N] [--json]");
                return Err("__HELP__".into());
            }
            "-i" | "--input" => input = Some(PathBuf::from(c.next_value("--input")?)),
            "--show-slabs" => show_slabs = c.parse_value("--show-slabs")?,
            "--json" => json_out = true,
            pos if !pos.starts_with('-') && input.is_none() => input = Some(PathBuf::from(pos)),
            other => return Err(format!("unknown flag for inspect: {other}")),
        }
    }

    let path = input.ok_or_else(|| "inspect requires <file.emoe>".to_string())?;
    let reader = EmoeReader::open(&path).map_err(|e| format!("open failed: {e}"))?;
    let h = reader.header();

    if json_out {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_str("path", &path.display().to_string());
        j.kv_str("model", &h.model_name);
        j.kv_str("source", &h.source_desc);
        j.kv_u64("version", u64::from(h.format_version));
        j.kv_u64("alignment", h.alignment);
        j.kv_u64("num_layers", u64::from(h.num_layers));
        j.kv_u64("num_experts_per_layer", u64::from(h.num_experts_per_layer));
        j.kv_u64("top_k", u64::from(h.top_k));
        j.kv_u64("hidden_dim", u64::from(h.hidden_dim));
        j.kv_u64("intermediate_dim", u64::from(h.intermediate_dim));
        j.kv_str("quant", h.quant_type.as_str());
        j.kv_u64("slab_count", h.slab_count);
        j.kv_u64("router_priors_count", reader.router_priors().len() as u64);
        j.kv_u64("data_section_offset", h.data_section_offset);
        j.kv_u64("total_file_bytes", h.total_file_bytes);
        j.kv_str("header_crc32c", &format!("0x{:08x}", h.header_crc32c));
        if h.has_file_sha256() {
            j.kv_str("file_sha256", &hex_digest(&h.file_sha256));
        }
        j.end_obj();
        println!("{}", j.finish());
    } else {
        println!("=== .emoe Inspect: {} ===", path.display());
        println!(
            "Model: {}  |  Source: {}  |  Version: {}  |  Align: {}B",
            h.model_name, h.source_desc, h.format_version, h.alignment
        );
        println!(
            "Shape: {}L x {}E (top_k={}, hidden={}, inter={}, quant={})",
            h.num_layers,
            h.num_experts_per_layer,
            h.top_k,
            h.hidden_dim,
            h.intermediate_dim,
            h.quant_type
        );
        println!(
            "Layout: table@{} ({}B, {} slabs) | data@{} | total={}B | router_priors={}",
            h.slab_table_offset,
            h.slab_table_bytes,
            h.slab_count,
            h.data_section_offset,
            h.total_file_bytes,
            reader.router_priors().len()
        );
        println!(
            "Checksums: header_crc32c=0x{:08x} | slab_crc32c={} | sha256={}",
            h.header_crc32c,
            h.has_slab_crc32c(),
            if h.has_file_sha256() {
                hex_digest(&h.file_sha256)
            } else {
                "none".to_string()
            }
        );
        if show_slabs > 0 {
            println!("First {} slabs:", show_slabs.min(reader.slabs().len()));
            for s in reader.slabs().iter().take(show_slabs) {
                let qt = QuantType::from_u32(s.quant_type)
                    .map(|q| q.as_str())
                    .unwrap_or("?");
                println!(
                    "  L{:02} E{:02}  off={}  payload={}B  padded={}B  quant={}  crc=0x{:08x}",
                    s.layer_id,
                    s.expert_id,
                    s.file_offset,
                    s.payload_bytes,
                    s.padded_bytes,
                    qt,
                    s.crc32c
                );
            }
        }
    }
    Ok(())
}

fn cmd_sim(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut cfg = SimConfig::default();
    let mut json_out = false;
    let mut tokens_explicit = false;
    let mut workload_explicit = false;
    let mut layers_explicit = false;
    let mut experts_explicit = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: emoe sim [--model <file.emoe>] \
[--workload zipf-markov|phase-shift|uniform-adversarial|trace] [--tokens N] \
[--layers L] [--experts E] [--top-k K] [--vram-ratio R] [--ram-ratio R] \
[--nvme-gbps G] [--pcie-gbps G] [--vram-gbps G] [--sim-slab-mb M] \
[--staging-mb M] [--seed S] [--hw-profile <profile.json>] [--trace <trace.jsonl>] \
[--kv-tier] [--kv-vram-ratio R] [--kv-ram-ratio R] [--kv-prefill-tokens N] \
[--kv-context-tokens N] [--no-prefetch] [--no-real-io] [--json]"
                );
                return Err("__HELP__".into());
            }
            "--model" => cfg.model_path = Some(PathBuf::from(c.next_value("--model")?)),
            "--workload" => {
                let w = c.next_value("--workload")?;
                cfg.workload = w.parse::<WorkloadKind>()?;
                workload_explicit = true;
            }
            "--tokens" => {
                cfg.tokens = c.parse_value("--tokens")?;
                tokens_explicit = true;
            }
            "--layers" => {
                cfg.num_layers = c.parse_value("--layers")?;
                layers_explicit = true;
            }
            "--experts" => {
                cfg.num_experts = c.parse_value("--experts")?;
                experts_explicit = true;
            }
            "--top-k" => cfg.top_k = c.parse_value("--top-k")?,
            "--vram-ratio" => cfg.vram_ratio = c.parse_value("--vram-ratio")?,
            "--ram-ratio" => cfg.ram_ratio = c.parse_value("--ram-ratio")?,
            "--nvme-gbps" => cfg.nvme_bw_gbps = c.parse_value("--nvme-gbps")?,
            "--pcie-gbps" => cfg.pcie_bw_gbps = c.parse_value("--pcie-gbps")?,
            "--vram-gbps" => cfg.vram_bw_gbps = c.parse_value("--vram-gbps")?,
            "--sim-slab-mb" => {
                let mb: f64 = c.parse_value("--sim-slab-mb")?;
                cfg.sim_slab_bytes = (mb.max(0.01) * 1024.0 * 1024.0) as u64;
            }
            "--staging-mb" => {
                let mb: usize = c.parse_value("--staging-mb")?;
                cfg.staging_bytes = mb.max(1) * 1024 * 1024;
            }
            "--seed" => cfg.seed = c.parse_value("--seed")?,
            "--hw-profile" => {
                cfg.hw_profile_path = Some(PathBuf::from(c.next_value("--hw-profile")?));
            }
            "--trace" => {
                cfg.trace_path = Some(PathBuf::from(c.next_value("--trace")?));
            }
            "--kv-tier" => cfg.enable_kv_tier = true,
            "--kv-vram-ratio" => cfg.kv_vram_ratio = c.parse_value("--kv-vram-ratio")?,
            "--kv-ram-ratio" => cfg.kv_ram_ratio = c.parse_value("--kv-ram-ratio")?,
            "--kv-prefill-tokens" => cfg.kv_prefill_tokens = c.parse_value("--kv-prefill-tokens")?,
            "--kv-context-tokens" => cfg.kv_context_tokens = c.parse_value("--kv-context-tokens")?,
            "--no-prefetch" => cfg.enable_prefetch = false,
            "--no-real-io" => cfg.enable_real_io = false,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag for sim: {other}")),
        }
    }

    if cfg.trace_path.is_some() {
        if workload_explicit && cfg.workload != WorkloadKind::Trace {
            return Err(format!(
                "--trace conflicts with --workload {} (omit --workload or pass --workload trace)",
                cfg.workload
            ));
        }
        cfg.workload = WorkloadKind::Trace;
        if tokens_explicit {
            cfg.trace_limit_tokens = Some(cfg.tokens);
        }
        if cfg.model_path.is_none() && (layers_explicit || experts_explicit) {
            cfg.trace_bounds = Some((cfg.num_layers, cfg.num_experts));
        }
    }

    let report = run_simulation(&cfg)?;
    if json_out {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_table());
    }
    Ok(())
}

struct BenchIoRun {
    backend_name: String,
    direct_io: bool,
    sqpoll_requested: bool,
    sqpoll_active: bool,
    sqpoll_fallback_reason: Option<String>,
    fixed_files: bool,
    registered_buffers: usize,
    pinned: bool,
    pinned_slots: usize,
    mode: IoAccessMode,
    queue_depth: usize,
    iterations: usize,
    bytes_read: u64,
    elapsed_ms: f64,
    units: ThroughputUnits,
    iops: f64,
    latency: LatencyHistogram,
    staging_slots: usize,
    staging_slot_bytes: usize,
    staging_peak_in_use: usize,
    staging_stalls: u64,
}

impl BenchIoRun {
    fn write_json_obj(&self, j: &mut JsonWriter) {
        j.begin_obj();
        j.kv_str("backend", &self.backend_name);
        j.kv_str("mode", self.mode.as_str());
        j.kv_u64("queue_depth", self.queue_depth as u64);
        j.kv_bool("direct_io", self.direct_io);
        j.kv_bool("sqpoll_requested", self.sqpoll_requested);
        j.kv_bool("sqpoll_active", self.sqpoll_active);
        j.kv_str_opt(
            "sqpoll_fallback_reason",
            self.sqpoll_fallback_reason.as_deref(),
        );
        j.kv_bool("fixed_files", self.fixed_files);
        j.kv_u64("registered_buffers", self.registered_buffers as u64);
        j.kv_bool("pinned", self.pinned);
        j.kv_u64("pinned_slots", self.pinned_slots as u64);
        j.kv_u64("iterations", self.iterations as u64);
        j.kv_u64("bytes_read", self.bytes_read);
        j.kv_f64("elapsed_ms", self.elapsed_ms);
        j.kv_f64("bytes_per_s", self.units.bytes_per_s);
        j.kv_f64("throughput_mb_s", self.units.mb_s);
        j.kv_f64("throughput_mib_s", self.units.mib_s);
        j.kv_f64("throughput_gb_s", self.units.gb_s);
        j.kv_f64("iops", self.iops);
        j.key("latency_us");
        j.begin_obj();
        self.latency.write_json_fields(j);
        j.end_obj();
        j.kv_u64("staging_slots", self.staging_slots as u64);
        j.kv_u64("staging_slot_bytes", self.staging_slot_bytes as u64);
        j.kv_u64("staging_peak_in_use", self.staging_peak_in_use as u64);
        j.kv_u64("staging_stalls", self.staging_stalls);
        j.end_obj();
    }

    fn format_line(&self) -> String {
        let mut line = format!(
            "bench-io [{} | mode={} | qd={} | direct_io={} | pin={} | sqpoll={} | reg_bufs={} | fixed_files={}]: {} reads, {:.2} MiB in {:.2} ms ({:.1} MB/s, {:.1} MiB/s, {:.0} IOPS) | p50={:.1}us p95={:.1}us p99={:.1}us p999={:.1}us | staging peak={}/{}",
            self.backend_name,
            self.mode,
            self.queue_depth,
            self.direct_io,
            self.pinned,
            self.sqpoll_active,
            self.registered_buffers,
            self.fixed_files,
            self.iterations,
            self.bytes_read as f64 / (1024.0 * 1024.0),
            self.elapsed_ms,
            self.units.mb_s,
            self.units.mib_s,
            self.iops,
            self.latency.p50_us,
            self.latency.p95_us,
            self.latency.p99_us,
            self.latency.p999_us,
            self.staging_peak_in_use,
            self.staging_slots
        );
        if self.sqpoll_requested && !self.sqpoll_active {
            if let Some(ref reason) = self.sqpoll_fallback_reason {
                line.push_str(&format!(" | sqpoll_fallback={reason}"));
            }
        }
        line
    }
}

struct BenchIoOpts<'a> {
    path: &'a PathBuf,
    reader: &'a EmoeReader,
    backend_kind: &'a str,
    mode: IoAccessMode,
    iterations: usize,
    workers: usize,
    queue_depth: usize,
    staging_mb_explicit: Option<usize>,
    pin: bool,
    no_direct: bool,
    sqpoll: bool,
    verify_crc: bool,
    seed: u64,
}

struct OpenedBenchBackend {
    backend: Box<dyn IoBackend>,
    sqpoll_active: bool,
    sqpoll_fallback_reason: Option<String>,
    fixed_files: bool,
    registered_buffers: usize,
}

fn open_bench_io_backend(
    opts: &BenchIoOpts<'_>,
    ring: &Arc<StagingRing>,
) -> Result<OpenedBenchBackend, String> {
    match opts.backend_kind {
        "posix" => Ok(OpenedBenchBackend {
            backend: Box::new(
                PosixPreadBackend::open(opts.path, opts.workers, opts.queue_depth, false)
                    .map_err(|e| e.to_string())?,
            ),
            sqpoll_active: false,
            sqpoll_fallback_reason: opts
                .sqpoll
                .then(|| "SQPOLL requires Linux io_uring backend; running posix".to_string()),
            fixed_files: false,
            registered_buffers: 0,
        }),
        "posix-nocache" => Ok(OpenedBenchBackend {
            backend: Box::new(
                PosixPreadBackend::open(opts.path, opts.workers, opts.queue_depth, !opts.no_direct)
                    .map_err(|e| e.to_string())?,
            ),
            sqpoll_active: false,
            sqpoll_fallback_reason: opts.sqpoll.then(|| {
                "SQPOLL requires Linux io_uring backend; running posix-nocache".to_string()
            }),
            fixed_files: false,
            registered_buffers: 0,
        }),
        "o-direct" => {
            if opts.no_direct {
                return Err(
                    "--no-direct is incompatible with --backend o-direct (use posix or io-uring)"
                        .into(),
                );
            }
            Ok(OpenedBenchBackend {
                backend: Box::new(
                    LinuxDirectIoBackend::open(opts.path, opts.workers, opts.queue_depth)
                        .map_err(|e| e.to_string())?,
                ),
                sqpoll_active: false,
                sqpoll_fallback_reason: opts.sqpoll.then(|| {
                    "SQPOLL requires Linux io_uring backend; running o-direct".to_string()
                }),
                fixed_files: false,
                registered_buffers: 0,
            })
        }
        "io-uring" => {
            let uopts = UringOpenOptions {
                use_direct: !opts.no_direct,
                register_files: true,
                enable_sqpoll: opts.sqpoll,
                sq_thread_idle_ms: 2000,
            };
            match LinuxIoUringBackend::open_with_options(opts.path, opts.queue_depth, uopts) {
                Ok(uring) => {
                    let _ = uring.try_register_staging_ring(ring);
                    let sqpoll_active = uring.sqpoll_active();
                    let sqpoll_fallback_reason = if opts.sqpoll && !sqpoll_active {
                        uring.sqpoll_fallback_reason().map(str::to_string)
                    } else {
                        None
                    };
                    let fixed_files = uring.registered_files_active();
                    let registered_buffers = uring.registered_buffers_count();
                    Ok(OpenedBenchBackend {
                        backend: Box::new(uring),
                        sqpoll_active,
                        sqpoll_fallback_reason,
                        fixed_files,
                        registered_buffers,
                    })
                }
                Err(IoError::Unsupported(_)) if opts.sqpoll => Ok(OpenedBenchBackend {
                    backend: Box::new(
                        PosixPreadBackend::open(
                            opts.path,
                            opts.workers,
                            opts.queue_depth,
                            !opts.no_direct,
                        )
                        .map_err(|e| e.to_string())?,
                    ),
                    sqpoll_active: false,
                    sqpoll_fallback_reason: Some(
                        "SQPOLL/io_uring unsupported on non-Linux host; running posix-nocache fallback"
                            .to_string(),
                    ),
                    fixed_files: false,
                    registered_buffers: 0,
                }),
                Err(e) => Err(e.to_string()),
            }
        }
        other => Err(format!("unknown backend '{other}'")),
    }
}

fn run_single_bench_io(opts: &BenchIoOpts<'_>) -> Result<BenchIoRun, String> {
    let BenchIoOpts {
        reader,
        mode,
        iterations,
        queue_depth,
        staging_mb_explicit,
        pin,
        sqpoll,
        verify_crc,
        seed,
        ..
    } = *opts;

    let unit_bytes = if mode == IoAccessMode::Random4k {
        PAGE_ALIGN
    } else {
        reader
            .slabs()
            .iter()
            .map(|s| s.padded_bytes as usize)
            .max()
            .unwrap_or(PAGE_ALIGN)
            .max(PAGE_ALIGN)
    };
    let slot_count = compute_slot_count(staging_mb_explicit, queue_depth, unit_bytes, iterations);
    let ring = Arc::new(StagingRing::new(slot_count, unit_bytes, pin).map_err(|e| e.to_string())?);
    let opened = open_bench_io_backend(opts, &ring)?;
    let backend = opened.backend;
    let zipf_cdf = if mode == IoAccessMode::Zipf {
        build_zipf_cdf(reader.slabs().len(), 1.25)
    } else {
        Vec::new()
    };
    let mut rng = SplitMix64::new(seed);

    let mut total_bytes = 0u64;
    let mut completed = 0usize;
    let mut submitted = 0usize;
    let mut inflight = 0usize;
    let mut polled = Vec::with_capacity(queue_depth);
    let mut latencies_ns = Vec::with_capacity(iterations);
    let start = Instant::now();

    while completed < iterations {
        while submitted < iterations && inflight < queue_depth {
            let Some((slot_idx, req_id)) = ring.try_acquire_for_read() else {
                break;
            };
            let planned = select_read_op(
                mode,
                submitted,
                reader.slabs(),
                &mut rng,
                &zipf_cdf,
                verify_crc && reader.header().has_slab_crc32c(),
            );
            match ring.submit_read(
                backend.as_ref(),
                slot_idx,
                req_id,
                planned.file_offset,
                planned.read_len,
                planned.crc,
            ) {
                Ok(()) => {
                    submitted += 1;
                    inflight += 1;
                }
                Err(IoError::QueueFull) => {
                    if inflight == 0 {
                        return Err(format!(
                            "submit_read failed with QueueFull while zero requests are inflight (qd={queue_depth})"
                        ));
                    }
                    break;
                }
                Err(e) => {
                    return Err(format!(
                        "submit_read failed (step={submitted}, offset={}, len={}): {e}",
                        planned.file_offset, planned.read_len
                    ));
                }
            }
        }

        let got = backend.poll(queue_depth, &mut polled);
        if got == 0 {
            if let Some(c) = backend.wait_one(Duration::from_secs(2)) {
                polled.push(c);
            } else {
                return Err(format!(
                    "timed out waiting for async I/O completion (completed={completed}/{iterations}, inflight={inflight})"
                ));
            }
        }

        for comp in polled.drain(..) {
            inflight = inflight.saturating_sub(1);
            if let Err(e) = comp.result {
                ring.release_slot(comp.slot_idx);
                return Err(format!("async read failed (req_id={}): {e}", comp.req_id));
            }
            ring.mark_read_complete(comp.slot_idx, comp.bytes_read)
                .map_err(|e| e.to_string())?;
            ring.release_slot(comp.slot_idx);
            total_bytes += comp.bytes_read as u64;
            latencies_ns.push(comp.elapsed_ns);
            completed += 1;
        }
    }

    let elapsed_s = start.elapsed().as_secs_f64().max(1e-9);
    let units = ThroughputUnits::from_bytes_and_secs(total_bytes, elapsed_s);
    let iops = completed as f64 / elapsed_s;
    let latency = LatencyHistogram::from_nanos(&latencies_ns);
    let st = ring.stats();

    Ok(BenchIoRun {
        backend_name: backend.backend_name().to_string(),
        direct_io: backend.supports_direct_io(),
        sqpoll_requested: sqpoll,
        sqpoll_active: opened.sqpoll_active,
        sqpoll_fallback_reason: opened.sqpoll_fallback_reason,
        fixed_files: opened.fixed_files,
        registered_buffers: opened.registered_buffers,
        pinned: pin && st.pinned_slots == st.slot_count,
        pinned_slots: st.pinned_slots,
        mode,
        queue_depth,
        iterations: completed,
        bytes_read: total_bytes,
        elapsed_ms: elapsed_s * 1000.0,
        units,
        iops,
        latency,
        staging_slots: st.slot_count,
        staging_slot_bytes: st.slot_bytes,
        staging_peak_in_use: st.peak_in_use,
        staging_stalls: st.backpressure_stalls,
    })
}

fn cmd_bench_io(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut model: Option<PathBuf> = None;
    let mut backend_kind = if cfg!(target_os = "linux") {
        "io-uring".to_string()
    } else {
        "posix-nocache".to_string()
    };
    let mut mode = IoAccessMode::Seq;
    let mut iterations = 64usize;
    let mut workers = 4usize;
    let mut queue_depth = 32usize;
    let mut qd_sweep: Option<Vec<usize>> = None;
    let mut staging_mb_explicit: Option<usize> = None;
    let mut pin = false;
    let mut no_direct = false;
    let mut sqpoll = false;
    let mut verify_crc = false;
    let mut seed = 42u64;
    let mut json_out = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: emoe bench-io --model <file.emoe> \
[--backend posix|posix-nocache|o-direct|io-uring] [--mode seq|rand|zipf|4k] \
[--iterations N] [--workers W] [--queue-depth Q] [--qd-sweep Q1,Q2,...] \
[--staging-mb M] [--pin] [--no-direct] [--sqpoll] [--verify-crc] [--seed S] [--json]"
                );
                return Err("__HELP__".into());
            }
            "--model" => model = Some(PathBuf::from(c.next_value("--model")?)),
            "--backend" => backend_kind = c.next_value("--backend")?,
            "--mode" => {
                let raw = c.next_value("--mode")?;
                mode = raw.parse::<IoAccessMode>()?;
            }
            "--iterations" => iterations = c.parse_value("--iterations")?,
            "--workers" => workers = c.parse_value("--workers")?,
            "--queue-depth" => queue_depth = c.parse_value("--queue-depth")?,
            "--qd-sweep" => {
                let raw = c.next_value("--qd-sweep")?;
                qd_sweep = Some(parse_positive_usize_csv(&raw, "--qd-sweep")?);
            }
            "--staging-mb" => staging_mb_explicit = Some(c.parse_value("--staging-mb")?),
            "--pin" => pin = true,
            "--no-direct" => no_direct = true,
            "--sqpoll" => sqpoll = true,
            "--verify-crc" => verify_crc = true,
            "--seed" => seed = c.parse_value("--seed")?,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag for bench-io: {other}")),
        }
    }

    if iterations == 0 {
        return Err("--iterations must be >= 1".into());
    }
    if queue_depth == 0 {
        return Err("--queue-depth must be >= 1".into());
    }
    if verify_crc && mode == IoAccessMode::Random4k {
        return Err("--verify-crc is incompatible with --mode 4k partial-slab reads".into());
    }

    let path = model.ok_or_else(|| "bench-io requires --model <file.emoe>".to_string())?;
    let reader = EmoeReader::open(&path).map_err(|e| format!("open failed: {e}"))?;
    if reader.slabs().is_empty() {
        return Err("archive contains zero slabs".into());
    }

    if let Some(qds) = qd_sweep {
        let mut runs = Vec::with_capacity(qds.len());
        for qd in qds {
            runs.push(run_single_bench_io(&BenchIoOpts {
                path: &path,
                reader: &reader,
                backend_kind: &backend_kind,
                mode,
                iterations,
                workers,
                queue_depth: qd,
                staging_mb_explicit,
                pin,
                no_direct,
                sqpoll,
                verify_crc,
                seed,
            })?);
        }
        if json_out {
            let mut j = JsonWriter::new();
            j.begin_obj();
            j.kv_u64("schema_version", 1);
            j.kv_str("backend", &runs[0].backend_name);
            j.kv_str("mode", mode.as_str());
            j.kv_bool("direct_io", runs[0].direct_io);
            j.kv_bool("sqpoll_requested", sqpoll);
            j.kv_bool("sqpoll_active", runs.iter().all(|r| r.sqpoll_active));
            j.kv_str_opt(
                "sqpoll_fallback_reason",
                runs.iter()
                    .find_map(|r| r.sqpoll_fallback_reason.as_deref()),
            );
            j.kv_bool("fixed_files", runs.iter().all(|r| r.fixed_files));
            j.kv_bool("pinned", runs.iter().all(|r| r.pinned));
            j.key("results");
            j.begin_arr();
            for run in &runs {
                run.write_json_obj(&mut j);
            }
            j.end_arr();
            j.end_obj();
            println!("{}", j.finish());
        } else {
            for run in &runs {
                println!("{}", run.format_line());
            }
            if let Some(best) = runs
                .iter()
                .max_by(|a, b| a.units.bytes_per_s.total_cmp(&b.units.bytes_per_s))
            {
                println!(
                    "peak: qd={} ({:.1} MB/s, {:.1} MiB/s, p99={:.1}us)",
                    best.queue_depth, best.units.mb_s, best.units.mib_s, best.latency.p99_us
                );
            }
        }
    } else {
        let run = run_single_bench_io(&BenchIoOpts {
            path: &path,
            reader: &reader,
            backend_kind: &backend_kind,
            mode,
            iterations,
            workers,
            queue_depth,
            staging_mb_explicit,
            pin,
            no_direct,
            sqpoll,
            verify_crc,
            seed,
        })?;
        if json_out {
            let mut j = JsonWriter::new();
            run.write_json_obj(&mut j);
            println!("{}", j.finish());
        } else {
            println!("{}", run.format_line());
        }
    }
    Ok(())
}

fn cmd_bench_pcie(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut sizes: Vec<usize> = DEFAULT_PCIE_SIZES.to_vec();
    let mut iterations = 16usize;
    let mut json_out = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: emoe bench-pcie [--sizes B1,B2,...] [--iterations N] [--json]\n\
NOTE: Measures pure-Rust host pageable vs mlock-pinned staging bandwidth.\n\
      For full CUDA H2D DMA measurement on RTX 4090 Linux, run tools/calibrate_silicon.py."
                );
                return Err("__HELP__".into());
            }
            "--sizes" => {
                let raw = c.next_value("--sizes")?;
                sizes = parse_positive_usize_csv(&raw, "--sizes")?;
            }
            "--iterations" => iterations = c.parse_value("--iterations")?,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag for bench-pcie: {other}")),
        }
    }

    if iterations == 0 {
        return Err("--iterations must be >= 1".into());
    }

    let report = run_host_pcie_bench(&sizes, iterations)?;
    if json_out {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.to_table());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use emoe_sim::HardwareProfile;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_path(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("emoe-cli-test-{}-{id}-{name}", std::process::id()))
    }

    #[test]
    fn latency_histogram_percentiles_and_monotonicity() {
        let empty = LatencyHistogram::from_nanos(&[]);
        assert_eq!(empty.samples, 0);
        assert_eq!(empty.p99_us, 0.0);

        let samples: Vec<u64> = (1..=100).map(|v| v * 1000).collect(); // 1..=100 us
        let h = LatencyHistogram::from_nanos(&samples);
        assert_eq!(h.samples, 100);
        assert!((h.min_us - 1.0).abs() < 1e-6);
        assert!((h.max_us - 100.0).abs() < 1e-6);
        assert!((h.mean_us - 50.5).abs() < 1e-6);
        assert!(h.min_us <= h.p50_us);
        assert!(h.p50_us <= h.p95_us);
        assert!(h.p95_us <= h.p99_us);
        assert!(h.p99_us <= h.p999_us);
        assert!(h.p999_us <= h.max_us);
        assert!((h.p50_us - 50.5).abs() < 1e-6);
    }

    #[test]
    fn throughput_units_distinguish_decimal_and_binary() {
        let u = ThroughputUnits::from_bytes_and_secs(1024 * 1024, 1.0);
        assert!((u.mib_s - 1.0).abs() < 1e-9);
        assert!((u.mb_s - 1.048576).abs() < 1e-9);
        assert!((u.gb_s - 0.001048576).abs() < 1e-9);
        assert!((u.bytes_per_s - 1_048_576.0).abs() < 1e-6);
    }

    #[test]
    fn slot_count_has_no_16_clamp_and_csv_parser_validates() {
        // Previously clamped to 16; now honors 64/128/256 directly.
        assert_eq!(compute_slot_count(None, 64, 16384, 128), 64);
        assert_eq!(compute_slot_count(None, 128, 16384, 256), 128);
        assert_eq!(compute_slot_count(None, 256, 16384, 512), 256);
        assert_eq!(compute_slot_count(Some(64), 32, 1024 * 1024, 64), 64);

        assert_eq!(
            parse_positive_usize_csv("16, 32,64,128,256", "--qd-sweep").expect("valid"),
            vec![16, 32, 64, 128, 256]
        );
        assert!(parse_positive_usize_csv("", "--qd-sweep").is_err());
        assert!(parse_positive_usize_csv("16,0,32", "--qd-sweep").is_err());
        assert!(parse_positive_usize_csv("16,,32", "--qd-sweep").is_err());
    }

    #[test]
    fn access_mode_parsing_and_selection() {
        assert_eq!("seq".parse::<IoAccessMode>().unwrap(), IoAccessMode::Seq);
        assert_eq!("rand".parse::<IoAccessMode>().unwrap(), IoAccessMode::Rand);
        assert_eq!("zipf".parse::<IoAccessMode>().unwrap(), IoAccessMode::Zipf);
        assert_eq!("4k".parse::<IoAccessMode>().unwrap(), IoAccessMode::Random4k);
        assert!("bogus".parse::<IoAccessMode>().is_err());

        let p = tmp_path("modes.emoe");
        let cfg = SyntheticModelConfig {
            num_layers: 4,
            num_experts_per_layer: 4,
            slab_bytes_override: Some(16 * 1024),
            ..SyntheticModelConfig::default()
        };
        generate_synthetic_emoe(&p, &cfg).expect("gen");
        let reader = EmoeReader::open(&p).expect("open");
        let cdf = build_zipf_cdf(reader.slabs().len(), 1.25);
        let mut rng = SplitMix64::new(7);
        for step in 0..32 {
            let op4k = select_read_op(
                IoAccessMode::Random4k,
                step,
                reader.slabs(),
                &mut rng,
                &cdf,
                false,
            );
            assert_eq!(op4k.read_len, PAGE_ALIGN);
            assert_eq!(op4k.file_offset % PAGE_ALIGN as u64, 0);
            assert!(op4k.crc.is_none());

            let op_zipf = select_read_op(
                IoAccessMode::Zipf,
                step,
                reader.slabs(),
                &mut rng,
                &cdf,
                true,
            );
            assert_eq!(op_zipf.read_len, 16 * 1024);
            assert!(op_zipf.crc.is_some());
        }

        // End-to-end bench-io run with qd-sweep and 4k mode on POSIX backend
        let sweep = run_single_bench_io(&BenchIoOpts {
            path: &p,
            reader: &reader,
            backend_kind: "posix-nocache",
            mode: IoAccessMode::Random4k,
            iterations: 24,
            workers: 2,
            queue_depth: 24,
            staging_mb_explicit: None,
            pin: false,
            no_direct: true,
            sqpoll: false,
            verify_crc: false,
            seed: 42,
        })
        .expect("bench 4k");
        assert_eq!(sweep.iterations, 24);
        assert_eq!(sweep.bytes_read, 24 * PAGE_ALIGN as u64);
        assert_eq!(sweep.staging_slots, 24); // proves .clamp(2, 16) is gone!
        assert_eq!(sweep.latency.samples, 24);
        assert!(!sweep.sqpoll_requested);
        assert!(!sweep.sqpoll_active);

        // Verify --sqpoll cleanly falls back on non-Linux / non-io-uring backends.
        let sqpoll_posix = run_single_bench_io(&BenchIoOpts {
            path: &p,
            reader: &reader,
            backend_kind: "posix-nocache",
            mode: IoAccessMode::Seq,
            iterations: 8,
            workers: 2,
            queue_depth: 4,
            staging_mb_explicit: None,
            pin: false,
            no_direct: true,
            sqpoll: true,
            verify_crc: false,
            seed: 42,
        })
        .expect("sqpoll fallback on posix-nocache");
        assert!(sqpoll_posix.sqpoll_requested);
        assert!(!sqpoll_posix.sqpoll_active);
        assert!(sqpoll_posix.sqpoll_fallback_reason.is_some());
        assert!(!sqpoll_posix.fixed_files);
        assert_eq!(sqpoll_posix.registered_buffers, 0);

        let mut j = JsonWriter::new();
        sqpoll_posix.write_json_obj(&mut j);
        let json = j.finish();
        assert!(json.contains("\"sqpoll_requested\":true"));
        assert!(json.contains("\"sqpoll_active\":false"));
        assert!(json.contains("\"sqpoll_fallback_reason\":"));
        assert!(json.contains("\"fixed_files\":false"));
        assert!(json.contains("\"registered_buffers\":0"));

        #[cfg(not(target_os = "linux"))]
        {
            let code = run_cli(
                vec![
                    "emoe".into(),
                    "bench-io".into(),
                    "--model".into(),
                    p.display().to_string(),
                    "--backend".into(),
                    "io-uring".into(),
                    "--sqpoll".into(),
                    "--iterations".into(),
                    "4".into(),
                    "--queue-depth".into(),
                    "4".into(),
                    "--no-direct".into(),
                    "--json".into(),
                ],
                None,
            );
            assert_eq!(code, 0);

            let strict_code = run_cli(
                vec![
                    "emoe".into(),
                    "bench-io".into(),
                    "--model".into(),
                    p.display().to_string(),
                    "--backend".into(),
                    "io-uring".into(),
                    "--iterations".into(),
                    "4".into(),
                ],
                None,
            );
            assert_eq!(strict_code, 1);
        }

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn bench_pcie_and_sim_cli_flags_work() {
        let rep = run_host_pcie_bench(&[64 * 1024, 256 * 1024], 4).expect("host pcie");
        assert_eq!(rep.probe_kind, "host_staging_cpu_only");
        assert!(!rep.entries.is_empty());
        let j = rep.to_json();
        assert!(j.contains("\"throughput_mb_s\":"));
        assert!(j.contains("\"throughput_mib_s\":"));
        assert!(j.contains("\"latency_us\":"));

        // Exercise sim CLI with --hw-profile and --trace
        let prof_path = tmp_path("cli-prof.json");
        let trace_path = tmp_path("cli-trace.jsonl");
        std::fs::write(&prof_path, HardwareProfile::default().to_json()).expect("write prof");
        std::fs::write(
            &trace_path,
            concat!(
                "{\"schema\":\"emoe-router-trace\",\"schema_version\":1,\"num_layers\":2,\"num_experts\":4,\"top_k\":2}\n",
                "{\"token\":0,\"layer\":0,\"expert_ids\":[0,1]}\n",
                "{\"token\":0,\"layer\":1,\"expert_ids\":[2,3]}\n",
                "{\"token\":1,\"layer\":0,\"expert_ids\":[0,2]}\n",
                "{\"token\":1,\"layer\":1,\"expert_ids\":[1,3]}\n"
            ),
        )
        .expect("write trace");

        let code = run_cli(
            vec![
                "emoe".into(),
                "sim".into(),
                "--hw-profile".into(),
                prof_path.display().to_string(),
                "--trace".into(),
                trace_path.display().to_string(),
                "--json".into(),
            ],
            None,
        );
        assert_eq!(code, 0);

        let kv_code = run_cli(
            vec![
                "emoe".into(),
                "sim".into(),
                "--workload".into(),
                "zipf-markov".into(),
                "--tokens".into(),
                "16".into(),
                "--layers".into(),
                "4".into(),
                "--experts".into(),
                "8".into(),
                "--top-k".into(),
                "2".into(),
                "--kv-tier".into(),
                "--kv-vram-ratio".into(),
                "0.20".into(),
                "--kv-ram-ratio".into(),
                "0.20".into(),
                "--kv-prefill-tokens".into(),
                "64".into(),
                "--kv-context-tokens".into(),
                "128".into(),
                "--json".into(),
            ],
            None,
        );
        assert_eq!(kv_code, 0);

        // Conflicting --workload and --trace must fail cleanly
        let bad_code = run_cli(
            vec![
                "emoe".into(),
                "sim".into(),
                "--workload".into(),
                "zipf-markov".into(),
                "--trace".into(),
                trace_path.display().to_string(),
            ],
            None,
        );
        assert_eq!(bad_code, 1);

        let _ = std::fs::remove_file(&prof_path);
        let _ = std::fs::remove_file(&trace_path);
    }
}
