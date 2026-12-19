//! Shared command dispatcher for `emoe`, `emoe-pack`, and `emoe-sim`.

pub mod args;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use emoe_format::{
    generate_synthetic_emoe, hex_digest, repack_gguf_to_emoe, EmoeReader, QuantType, RepackOptions,
    SyntheticModelConfig,
};
use emoe_io::{
    IoBackend, LinuxDirectIoBackend, LinuxIoUringBackend, PosixPreadBackend, StagingRing,
};
use emoe_sim::json::JsonWriter;
use emoe_sim::{run_simulation, SimConfig, WorkloadKind};

use crate::args::ArgCursor;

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
  bench-io   Benchmark aligned async reads against an .emoe archive using StagingRing"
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

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: emoe sim [--model <file.emoe>] \
[--workload zipf-markov|phase-shift|uniform-adversarial] [--tokens N] \
[--layers L] [--experts E] [--top-k K] [--vram-ratio R] [--ram-ratio R] \
[--nvme-gbps G] [--pcie-gbps G] [--vram-gbps G] [--sim-slab-mb M] \
[--staging-mb M] [--seed S] [--no-prefetch] [--no-real-io] [--json]"
                );
                return Err("__HELP__".into());
            }
            "--model" => cfg.model_path = Some(PathBuf::from(c.next_value("--model")?)),
            "--workload" => {
                let w = c.next_value("--workload")?;
                cfg.workload = w.parse::<WorkloadKind>()?;
            }
            "--tokens" => cfg.tokens = c.parse_value("--tokens")?,
            "--layers" => cfg.num_layers = c.parse_value("--layers")?,
            "--experts" => cfg.num_experts = c.parse_value("--experts")?,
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
            "--no-prefetch" => cfg.enable_prefetch = false,
            "--no-real-io" => cfg.enable_real_io = false,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag for sim: {other}")),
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

fn cmd_bench_io(rest: Vec<String>) -> Result<(), String> {
    let mut c = ArgCursor::new(rest);
    let mut model: Option<PathBuf> = None;
    let mut backend_kind = if cfg!(target_os = "linux") {
        "io-uring".to_string()
    } else {
        "posix-nocache".to_string()
    };
    let mut iterations = 64usize;
    let mut workers = 4usize;
    let mut queue_depth = 32usize;
    let mut staging_mb = 64usize;
    let mut verify_crc = false;
    let mut json_out = false;

    while let Some(arg) = c.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "USAGE: emoe bench-io --model <file.emoe> \
[--backend posix|posix-nocache|o-direct|io-uring] [--iterations N] \
[--workers W] [--queue-depth Q] [--staging-mb M] [--verify-crc] [--json]"
                );
                return Err("__HELP__".into());
            }
            "--model" => model = Some(PathBuf::from(c.next_value("--model")?)),
            "--backend" => backend_kind = c.next_value("--backend")?,
            "--iterations" => iterations = c.parse_value("--iterations")?,
            "--workers" => workers = c.parse_value("--workers")?,
            "--queue-depth" => queue_depth = c.parse_value("--queue-depth")?,
            "--staging-mb" => staging_mb = c.parse_value("--staging-mb")?,
            "--verify-crc" => verify_crc = true,
            "--json" => json_out = true,
            other => return Err(format!("unknown flag for bench-io: {other}")),
        }
    }

    let path = model.ok_or_else(|| "bench-io requires --model <file.emoe>".to_string())?;
    let reader = EmoeReader::open(&path).map_err(|e| format!("open failed: {e}"))?;
    if reader.slabs().is_empty() {
        return Err("archive contains zero slabs".into());
    }

    let backend: Box<dyn IoBackend> = match backend_kind.as_str() {
        "posix" => Box::new(
            PosixPreadBackend::open(&path, workers, queue_depth, false)
                .map_err(|e| e.to_string())?,
        ),
        "posix-nocache" => Box::new(
            PosixPreadBackend::open(&path, workers, queue_depth, true)
                .map_err(|e| e.to_string())?,
        ),
        "o-direct" => Box::new(
            LinuxDirectIoBackend::open(&path, workers, queue_depth).map_err(|e| e.to_string())?,
        ),
        "io-uring" => Box::new(
            LinuxIoUringBackend::open(&path, queue_depth, true).map_err(|e| e.to_string())?,
        ),
        other => return Err(format!("unknown backend '{other}'")),
    };

    let max_slab = reader
        .slabs()
        .iter()
        .map(|s| s.padded_bytes as usize)
        .max()
        .unwrap_or(4096)
        .max(4096);
    let slot_count = 4usize.max(((staging_mb * 1024 * 1024) / max_slab).clamp(2, 16));
    let ring = StagingRing::new(slot_count, max_slab, false).map_err(|e| e.to_string())?;

    let mut total_bytes = 0u64;
    let mut completed = 0usize;
    let mut submitted = 0usize;
    let mut polled = Vec::with_capacity(queue_depth);
    let start = Instant::now();

    while completed < iterations {
        while submitted < iterations {
            let Some((slot_idx, req_id)) = ring.try_acquire_for_read() else {
                break;
            };
            let slab = &reader.slabs()[submitted % reader.slabs().len()];
            let crc = if verify_crc && reader.header().has_slab_crc32c() {
                Some((slab.crc32c, slab.payload_bytes as usize))
            } else {
                None
            };
            match ring.submit_read(
                backend.as_ref(),
                slot_idx,
                req_id,
                slab.file_offset,
                slab.padded_bytes as usize,
                crc,
            ) {
                Ok(()) => submitted += 1,
                Err(_) => break,
            }
        }

        let got = backend.poll(queue_depth, &mut polled);
        if got == 0 {
            if let Some(c) = backend.wait_one(Duration::from_secs(2)) {
                polled.push(c);
            } else {
                return Err("timed out waiting for async I/O completion".into());
            }
        }

        for comp in polled.drain(..) {
            comp.result.map_err(|e| format!("async read failed: {e}"))?;
            ring.mark_read_complete(comp.slot_idx, comp.bytes_read)
                .map_err(|e| e.to_string())?;
            ring.release_slot(comp.slot_idx);
            total_bytes += comp.bytes_read as u64;
            completed += 1;
        }
    }

    let elapsed_s = start.elapsed().as_secs_f64().max(1e-9);
    let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed_s;
    let iops = completed as f64 / elapsed_s;
    let st = ring.stats();

    if json_out {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_str("backend", backend.backend_name());
        j.kv_bool("direct_io", backend.supports_direct_io());
        j.kv_u64("iterations", completed as u64);
        j.kv_u64("bytes_read", total_bytes);
        j.kv_f64("elapsed_ms", elapsed_s * 1000.0);
        j.kv_f64("throughput_mb_s", mb_s);
        j.kv_f64("iops", iops);
        j.kv_u64("staging_slots", st.slot_count as u64);
        j.kv_u64("staging_peak_in_use", st.peak_in_use as u64);
        j.kv_u64("staging_stalls", st.backpressure_stalls);
        j.end_obj();
        println!("{}", j.finish());
    } else {
        println!(
            "bench-io [{} | direct_io={}]: {} reads, {:.2} MiB in {:.2} ms ({:.1} MB/s, {:.0} IOPS) | staging peak={}/{}",
            backend.backend_name(),
            backend.supports_direct_io(),
            completed,
            total_bytes as f64 / (1024.0 * 1024.0),
            elapsed_s * 1000.0,
            mb_s,
            iops,
            st.peak_in_use,
            st.slot_count
        );
    }
    Ok(())
}
