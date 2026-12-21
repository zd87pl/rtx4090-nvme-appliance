//! `.emoe` 4096-byte aligned expert-major binary format, checksums, GGUF v2/v3 repacker,
//! and deterministic synthetic MoE generator.

use std::fmt;

pub mod checksum;
pub mod gguf;
pub mod header;
pub mod reader;
pub mod sidecar;
pub mod slab;
pub mod synthetic;
pub mod writer;

pub use checksum::{
    crc32c, crc32c_backend_name, crc32c_update_slicing8, hex_digest, sha256, Crc32cHasher,
    Sha256Hasher,
};
pub use gguf::{
    discover_gguf_shards, export_sidecar_from_gguf, ggml_type_to_quant, quant_to_ggml_type,
    repack_gguf_to_emoe, write_synthetic_gguf, GgufFile, GgufShard, GgufShardSet, GgufTensorInfo,
    RepackOptions, ShardedTensorInfo, SyntheticGgufSpec,
};
pub use header::{
    EmoeHeader, EmoeHeaderConfig, QuantType, DEFAULT_ALIGNMENT, EMOE_HEADER_SIZE, EMOE_MAGIC,
    EMOE_VERSION, FLAG_HAS_FILE_SHA256, FLAG_HAS_ROUTER_STATS, FLAG_SLAB_CRC32C,
};
pub use reader::{EmoeReader, VerifyReport};
pub use sidecar::{
    classify_sidecar_tensor, sidecar_data_path_for_manifest, SidecarManifest, SidecarReader,
    SidecarTensorEntry, SidecarTensorKind, SidecarWriter, SIDECAR_SCHEMA, SIDECAR_SCHEMA_VERSION,
};
pub use slab::{
    align_up, decode_slab_role_quants, encode_slab_role_quants, is_aligned, SlabEntry,
    TransitionPrior, SLAB_ENTRY_BYTES, SLAB_FLAG_DOWN, SLAB_FLAG_GATE, SLAB_FLAG_MIXED_QUANT,
    SLAB_FLAG_UP,
};
pub use synthetic::{
    estimate_slab_bytes, generate_synthetic_emoe, SplitMix64, SyntheticModelConfig,
};
pub use writer::EmoeWriter;

/// Errors produced while encoding, reading, or verifying `.emoe` / GGUF archives.
#[derive(Debug)]
pub enum FormatError {
    Io(std::io::Error),
    InvalidHeader(String),
    InvalidSlabTable(String),
    AlignmentError(String),
    ChecksumMismatch {
        context: String,
        expected: u32,
        actual: u32,
    },
    Sha256Mismatch {
        expected: String,
        actual: String,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::InvalidSlabTable(msg) => write!(f, "invalid slab table: {msg}"),
            Self::AlignmentError(msg) => write!(f, "alignment error: {msg}"),
            Self::ChecksumMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "CRC32C mismatch in {context}: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::Sha256Mismatch { expected, actual } => {
                write!(f, "SHA-256 mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_path(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "emoe-format-test-{}-{id}-{name}",
            std::process::id()
        ))
    }

    #[test]
    fn roundtrip_mixed_quant_and_router_stats() {
        let p = tmp_path("mixed.emoe");
        let cfg = SyntheticModelConfig {
            model_name: "test-mixed-moe".into(),
            num_layers: 4,
            num_experts_per_layer: 8,
            top_k: 2,
            slab_bytes_override: Some(5000), // intentionally non-multiple of 4096
            mixed_quant: true,
            include_router_priors: true,
            seed: 99,
            ..SyntheticModelConfig::default()
        };
        let header = generate_synthetic_emoe(&p, &cfg).expect("generate");
        assert_eq!(header.slab_count, 32);
        assert!(is_aligned(header.total_file_bytes, 4096));
        assert!(header.has_router_stats());

        let reader = EmoeReader::open(&p).expect("open");
        let report = reader.verify_all(true).expect("verify");
        assert_eq!(report.slab_count, 32);
        assert_eq!(report.aligned_slabs, 32);
        assert_eq!(report.crc_checked_slabs, 32);
        assert!(report.sha256_verified);
        assert!(report.router_priors_count > 0);

        let hot = reader.slab(0, 0).expect("hot slab");
        let cold = reader.slab(0, 7).expect("cold slab");
        assert_eq!(hot.quant_type, QuantType::Q8_0 as u32);
        assert_eq!(cold.quant_type, QuantType::Q4_0 as u32);
        assert_eq!(hot.padded_bytes, 8192);
        assert!(is_aligned(hot.file_offset, 4096));
        assert!(is_aligned(cold.file_offset, 4096));

        let mut buf = vec![0u8; hot.padded_bytes as usize];
        let n = reader.read_slab_into(0, 0, &mut buf).expect("read slab");
        assert_eq!(n, 8192);
        assert_eq!(&buf[0..4], &0u32.to_le_bytes());

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn detects_header_slab_and_sha_corruption() {
        let p = tmp_path("corrupt.emoe");
        let cfg = SyntheticModelConfig {
            num_layers: 2,
            num_experts_per_layer: 4,
            slab_bytes_override: Some(4096),
            ..SyntheticModelConfig::default()
        };
        generate_synthetic_emoe(&p, &cfg).expect("generate");
        let orig = std::fs::read(&p).expect("read");

        // 1. Corrupt header byte inside CRC-covered range.
        let p_hdr = tmp_path("corrupt-hdr.emoe");
        let mut bad_hdr = orig.clone();
        bad_hdr[30] ^= 0x55;
        std::fs::write(&p_hdr, &bad_hdr).expect("write");
        assert!(matches!(
            EmoeReader::open(&p_hdr),
            Err(FormatError::ChecksumMismatch { .. })
        ));
        let _ = std::fs::remove_file(&p_hdr);

        // 2. Corrupt slab payload byte.
        let reader = EmoeReader::open(&p).expect("open");
        let slab_off = reader.slab(0, 0).expect("slab").file_offset as usize;
        drop(reader);
        let p_slab = tmp_path("corrupt-slab.emoe");
        let mut bad_slab = orig.clone();
        bad_slab[slab_off + 12] ^= 0xFF;
        std::fs::write(&p_slab, &bad_slab).expect("write");
        let r_slab = EmoeReader::open(&p_slab).expect("header still valid");
        assert!(matches!(
            r_slab.verify_all(false),
            Err(FormatError::ChecksumMismatch { .. })
        ));
        let _ = std::fs::remove_file(&p_slab);

        // 3. Corrupt reserved header byte outside CRC32C range -> caught by SHA-256.
        let p_sha = tmp_path("corrupt-sha.emoe");
        let mut bad_sha = orig.clone();
        bad_sha[500] ^= 0x01;
        std::fs::write(&p_sha, &bad_sha).expect("write");
        let r_sha = EmoeReader::open(&p_sha).expect("header crc ok");
        assert!(r_sha.verify_all(false).is_ok());
        assert!(matches!(
            r_sha.verify_all(true),
            Err(FormatError::Sha256Mismatch { .. })
        ));
        let _ = std::fs::remove_file(&p_sha);

        // 4. Corrupt alignment inside slab entry (re-signed not needed since table isn't in header CRC).
        let p_align = tmp_path("corrupt-align.emoe");
        std::fs::write(&p_align, &orig).expect("write");
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&p_align)
            .expect("open");
        f.seek(SeekFrom::Start(4096 + 8)).expect("seek");
        let mut off_bytes = [0u8; 8];
        f.read_exact(&mut off_bytes).expect("read");
        let bad_off = u64::from_le_bytes(off_bytes) + 128;
        f.seek(SeekFrom::Start(4096 + 8)).expect("seek");
        f.write_all(&bad_off.to_le_bytes()).expect("write");
        drop(f);
        let r_align = EmoeReader::open(&p_align).expect("open");
        assert!(matches!(
            r_align.verify_all(false),
            Err(FormatError::AlignmentError(_))
        ));
        let _ = std::fs::remove_file(&p_align);

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn writer_shifts_data_when_router_stats_unreserved() {
        let p = tmp_path("shift.emoe");
        let mut cfg = EmoeHeaderConfig::new("shift-test", 2, 2, 1, 64, 128, QuantType::Q4_0);
        cfg.reserved_router_priors = 0; // force shift in finish()
        let mut w = EmoeWriter::create(&p, cfg).expect("create");
        w.write_slab(0, 0, QuantType::Q4_0 as u32, 0x7, &[1u8; 1024])
            .expect("s0");
        w.write_slab(0, 1, QuantType::Q4_0 as u32, 0x7, &[2u8; 1024])
            .expect("s1");
        w.write_slab(1, 0, QuantType::Q4_0 as u32, 0x7, &[3u8; 1024])
            .expect("s2");
        w.write_slab(1, 1, QuantType::Q4_0 as u32, 0x7, &[4u8; 1024])
            .expect("s3");
        w.write_router_stats(&[TransitionPrior::from_prob(0, 0, 1, 0.8)])
            .expect("priors");
        let hdr = w.finish().expect("finish");
        assert!(hdr.has_router_stats());
        let r = EmoeReader::open(&p).expect("open");
        let rep = r.verify_all(true).expect("verify");
        assert_eq!(rep.router_priors_count, 1);
        assert!(rep.sha256_verified);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn gguf_v3_repack_roundtrip() {
        let gguf = tmp_path("sample.gguf");
        let emoe = tmp_path("repacked.emoe");
        write_synthetic_gguf(
            &gguf,
            &SyntheticGgufSpec {
                model_name: "mini-gguf-moe",
                num_layers: 2,
                num_experts: 4,
                top_k: 2,
                hidden_dim: 64,
                intermediate_dim: 64,
                quant: QuantType::Q4_0,
            },
        )
        .expect("write gguf");
        let hdr = repack_gguf_to_emoe(&gguf, &emoe, &RepackOptions::default()).expect("repack");
        assert_eq!(hdr.model_name, "mini-gguf-moe");
        assert_eq!(hdr.slab_count, 8);
        assert_eq!(hdr.source_desc, "gguf-v3");

        let reader = EmoeReader::open(&emoe).expect("open");
        let report = reader.verify_all(true).expect("verify");
        assert_eq!(report.aligned_slabs, 8);
        assert!(report.sha256_verified);

        let _ = std::fs::remove_file(&gguf);
        let _ = std::fs::remove_file(&emoe);
    }

    #[test]
    fn enforces_4kib_alignment_across_writer_and_reader() {
        let bad_p = tmp_path("unaligned-writer.emoe");
        let mut cfg = EmoeHeaderConfig::new("align-test", 1, 2, 1, 64, 64, QuantType::Q4_0);
        cfg.alignment = 2048;
        assert!(matches!(
            EmoeWriter::create(&bad_p, cfg.clone()),
            Err(FormatError::AlignmentError(_))
        ));
        cfg.alignment = 6144; // non-power-of-two
        assert!(matches!(
            EmoeWriter::create(&bad_p, cfg),
            Err(FormatError::AlignmentError(_))
        ));

        // Valid 4096 B archive: test validate_direct_io_slab and unaligned buffer rejection.
        let p = tmp_path("aligned-direct.emoe");
        let mut ok_cfg = EmoeHeaderConfig::new("align-ok", 1, 2, 1, 64, 64, QuantType::Q4_0);
        ok_cfg.alignment = DEFAULT_ALIGNMENT;
        let mut w = EmoeWriter::create(&p, ok_cfg).expect("create");
        // Write two non-4KiB payloads exercising the reusable zero pad buffer.
        w.write_slab(0, 0, QuantType::Q4_0 as u32, 0x7, &[0xAAu8; 5000])
            .expect("s0");
        w.write_slab(0, 1, QuantType::Q4_0 as u32, 0x7, &[0xBBu8; 17])
            .expect("s1");
        let _ = w.finish().expect("finish");

        let reader = EmoeReader::open(&p).expect("open");
        let s0 = *reader.slab(0, 0).expect("s0");
        let s1 = *reader.slab(0, 1).expect("s1");
        assert!(is_aligned(s0.file_offset, 4096));
        assert!(is_aligned(s0.padded_bytes, 4096));
        assert_eq!(s0.padded_bytes, 8192);
        assert!(is_aligned(s1.file_offset, 4096));
        assert_eq!(s1.padded_bytes, 4096);
        assert!(reader.validate_direct_io_slab(&s0).is_ok());

        // Reject unaligned offset and length on synthetic SlabEntry.
        let mut bad_off = s0;
        bad_off.file_offset += 512;
        assert!(matches!(
            reader.validate_direct_io_slab(&bad_off),
            Err(FormatError::AlignmentError(_))
        ));
        let mut bad_len = s0;
        bad_len.padded_bytes = 5000;
        assert!(matches!(
            reader.validate_direct_io_slab(&bad_len),
            Err(FormatError::AlignmentError(_))
        ));

        // Verify read_slab_direct_aligned rejects an unaligned slice pointer or too-small buffer.
        let mut backing = vec![0u8; 16384];
        let base_off = (4096 - (backing.as_ptr() as usize % 4096)) % 4096;
        let unaligned_slice = &mut backing[base_off + 1..base_off + 1 + 8192];
        assert!(matches!(
            reader.read_slab_direct_aligned(0, 0, unaligned_slice),
            Err(FormatError::AlignmentError(_))
        ));
        let aligned_small = &mut backing[base_off..base_off + 4096];
        assert!(matches!(
            reader.read_slab_direct_aligned(0, 0, aligned_small),
            Err(FormatError::AlignmentError(_))
        ));
        let aligned_ok = &mut backing[base_off..base_off + 8192];
        assert_eq!(
            reader
                .read_slab_direct_aligned(0, 0, aligned_ok)
                .expect("aligned read"),
            8192
        );
        assert_eq!(&aligned_ok[..5000], &[0xAAu8; 5000]);
        assert_eq!(&aligned_ok[5000..8192], &[0u8; 3192]);

        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&bad_p);
    }

    struct RawGgufTensor<'a> {
        name: &'a str,
        dims: &'a [u64],
        quant: QuantType,
        payload: Vec<u8>,
    }

    fn write_custom_gguf_shard(
        path: &std::path::Path,
        split_no: Option<u16>,
        split_count: Option<u16>,
        meta_u32: &[(&str, u32)],
        tensors: &[RawGgufTensor<'_>],
    ) {
        let mut f = std::fs::File::create(path).expect("create shard");
        let mut kv_count = 2u64 + meta_u32.len() as u64;
        if split_no.is_some() {
            kv_count += 1;
        }
        if split_count.is_some() {
            kv_count += 1;
        }
        let write_str = |f: &mut std::fs::File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&(tensors.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&kv_count.to_le_bytes()).unwrap();

        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "moe_test");
        write_str(&mut f, "general.name");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "real-mixed-moe");
        for &(k, v) in meta_u32 {
            write_str(&mut f, k);
            f.write_all(&4u32.to_le_bytes()).unwrap();
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        if let Some(no) = split_no {
            write_str(&mut f, "split.no");
            f.write_all(&2u32.to_le_bytes()).unwrap(); // GGUF uint16
            f.write_all(&no.to_le_bytes()).unwrap();
        }
        if let Some(cnt) = split_count {
            write_str(&mut f, "split.count");
            f.write_all(&2u32.to_le_bytes()).unwrap(); // GGUF uint16
            f.write_all(&cnt.to_le_bytes()).unwrap();
        }

        let mut off = 0u64;
        for t in tensors {
            write_str(&mut f, t.name);
            f.write_all(&(t.dims.len() as u32).to_le_bytes()).unwrap();
            for &d in t.dims {
                f.write_all(&d.to_le_bytes()).unwrap();
            }
            f.write_all(&quant_to_ggml_type(t.quant).to_le_bytes())
                .unwrap();
            f.write_all(&off.to_le_bytes()).unwrap();
            off += t.payload.len() as u64;
        }
        let pos = f.stream_position().unwrap();
        let data_start = align_up(pos, 32);
        if data_start > pos {
            f.write_all(&vec![0u8; (data_start - pos) as usize]).unwrap();
        }
        for t in tensors {
            f.write_all(&t.payload).unwrap();
        }
        f.flush().unwrap();
    }

    fn tensor_bytes(dims: &[u64], quant: QuantType) -> usize {
        let elems: u64 = dims.iter().copied().product();
        ((elems / u64::from(quant.block_size())) * quant.bytes_per_block() as u64) as usize
    }

    fn pattern_vec(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i.wrapping_mul(13) & 0xFF) as u8))
            .collect()
    }

    #[test]
    fn ggml_quant_mappings_include_k_and_iq_types() {
        let cases = [
            (0u32, QuantType::F32, 1u32, 4usize),
            (1, QuantType::F16, 1, 2),
            (2, QuantType::Q4_0, 32, 18),
            (8, QuantType::Q8_0, 32, 34),
            (10, QuantType::Q2K, 256, 84),
            (12, QuantType::Q4K, 256, 144),
            (13, QuantType::Q5K, 256, 176),
            (14, QuantType::Q6K, 256, 210),
            (16, QuantType::Iq2Xxs, 256, 66),
            (17, QuantType::Iq2Xs, 256, 74),
            (18, QuantType::Iq3Xxs, 256, 98),
            (23, QuantType::Iq4Xs, 256, 136),
            (30, QuantType::Bf16, 1, 2),
        ];
        for (ggml_id, qt, bs, bpb) in cases {
            assert_eq!(ggml_type_to_quant(ggml_id).unwrap(), qt);
            assert_eq!(quant_to_ggml_type(qt), ggml_id);
            assert_eq!(QuantType::from_u32(qt as u32).unwrap(), qt);
            assert_eq!(qt.as_str().parse::<QuantType>().unwrap(), qt);
            assert_eq!(qt.block_size(), bs);
            assert_eq!(qt.bytes_per_block(), bpb);
        }
        assert!(ggml_type_to_quant(999).is_err());
    }

    #[test]
    fn multishard_gguf_discovery_mixed_quants_and_sidecar_roundtrip() {
        let dir = tmp_path("multishard-dir");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let s1 = dir.join("model-00001-of-00002.gguf");
        let s2 = dir.join("model-00002-of-00002.gguf");
        let emoe = dir.join("out.emoe");
        let sidecar = dir.join("out.sidecar.json");

        // Layer 0 uses mixed quants *within* the same expert slab across shards:
        //   gate = Q4_K (shard 1), up = IQ4_XS (shard 2), down = Q6_K (shard 2)
        // Layer 1 uses IQ2_XS (gate), IQ3_XXS (up), Q5_K (down) across shard 1 & 2.
        let n_exp = 2u64;
        let l0_gate = pattern_vec(tensor_bytes(&[256, 1, n_exp], QuantType::Q4K), 0x10);
        let l0_up = pattern_vec(tensor_bytes(&[256, 1, n_exp], QuantType::Iq4Xs), 0x20);
        let l0_down = pattern_vec(tensor_bytes(&[256, 1, n_exp], QuantType::Q6K), 0x30);
        let l1_gate = pattern_vec(tensor_bytes(&[256, 1, n_exp], QuantType::Iq2Xs), 0x40);
        let l1_up = pattern_vec(tensor_bytes(&[256, 1, n_exp], QuantType::Iq3Xxs), 0x50);
        let l1_down = pattern_vec(tensor_bytes(&[256, 1, n_exp], QuantType::Q5K), 0x60);

        let emb = pattern_vec(tensor_bytes(&[64, 8], QuantType::F16), 0x70);
        let attn_q = pattern_vec(tensor_bytes(&[256], QuantType::Q5K), 0x80);
        let shexp = pattern_vec(tensor_bytes(&[256], QuantType::Q6K), 0x90);
        let router = pattern_vec(tensor_bytes(&[32], QuantType::F32), 0xA0);
        let norm = pattern_vec(tensor_bytes(&[32], QuantType::F32), 0xB0);

        let meta = [
            ("moe_test.block_count", 2u32),
            ("moe_test.expert_count", 2),
            ("moe_test.expert_used_count", 1),
            ("moe_test.embedding_length", 256),
            ("moe_test.feed_forward_length", 256),
        ];

        write_custom_gguf_shard(
            &s1,
            Some(0),
            Some(2),
            &meta,
            &[
                RawGgufTensor {
                    name: "token_embd.weight",
                    dims: &[64, 8],
                    quant: QuantType::F16,
                    payload: emb.clone(),
                },
                RawGgufTensor {
                    name: "blk.0.attn_q.weight",
                    dims: &[256],
                    quant: QuantType::Q5K,
                    payload: attn_q.clone(),
                },
                RawGgufTensor {
                    name: "blk.0.ffn_gate_exps.weight",
                    dims: &[256, 1, n_exp],
                    quant: QuantType::Q4K,
                    payload: l0_gate.clone(),
                },
                RawGgufTensor {
                    name: "blk.1.ffn_gate_exps.weight",
                    dims: &[256, 1, n_exp],
                    quant: QuantType::Iq2Xs,
                    payload: l1_gate.clone(),
                },
                RawGgufTensor {
                    name: "blk.0.ffn_norm.weight",
                    dims: &[32],
                    quant: QuantType::F32,
                    payload: norm.clone(),
                },
            ],
        );
        write_custom_gguf_shard(
            &s2,
            Some(1),
            Some(2),
            &meta,
            &[
                // Intentionally emit down before up to verify canonical (gate, up, down) sort!
                RawGgufTensor {
                    name: "blk.0.ffn_down_exps.weight",
                    dims: &[256, 1, n_exp],
                    quant: QuantType::Q6K,
                    payload: l0_down.clone(),
                },
                RawGgufTensor {
                    name: "blk.0.ffn_up_exps.weight",
                    dims: &[256, 1, n_exp],
                    quant: QuantType::Iq4Xs,
                    payload: l0_up.clone(),
                },
                RawGgufTensor {
                    name: "blk.1.ffn_up_exps.weight",
                    dims: &[256, 1, n_exp],
                    quant: QuantType::Iq3Xxs,
                    payload: l1_up.clone(),
                },
                RawGgufTensor {
                    name: "blk.1.ffn_down_exps.weight",
                    dims: &[256, 1, n_exp],
                    quant: QuantType::Q5K,
                    payload: l1_down.clone(),
                },
                RawGgufTensor {
                    name: "blk.0.ffn_gate_shexp.weight",
                    dims: &[256],
                    quant: QuantType::Q6K,
                    payload: shexp.clone(),
                },
                RawGgufTensor {
                    name: "blk.0.ffn_gate_inp.weight",
                    dims: &[32],
                    quant: QuantType::F32,
                    payload: router.clone(),
                },
            ],
        );

        // Discovery works when passing shard 2 as well as shard 1.
        let discovered = discover_gguf_shards(&s2).expect("discover from shard 2");
        assert_eq!(discovered, vec![s1.clone(), s2.clone()]);

        let opts = RepackOptions {
            alignment: DEFAULT_ALIGNMENT,
            enable_slab_crc32c: true,
            enable_file_sha256: true,
            sidecar_output: Some(sidecar.clone()),
        };
        let hdr = repack_gguf_to_emoe(&s2, &emoe, &opts).expect("repack multishard");
        assert_eq!(hdr.slab_count, 4);
        assert_eq!(hdr.source_desc, "gguf-v3-2shards");

        let reader = EmoeReader::open(&emoe).expect("open emoe");
        let rep = reader.verify_all(true).expect("verify emoe");
        assert_eq!(rep.aligned_slabs, 4);
        assert!(rep.sha256_verified);

        // Verify L0 E1 payload matches exact canonical slice order: gate(Q4K) || up(IQ4XS) || down(Q6K).
        let l0e1 = reader.slab(0, 1).expect("L0 E1");
        assert_eq!(l0e1.tensor_flags & SLAB_FLAG_MIXED_QUANT, SLAB_FLAG_MIXED_QUANT);
        assert_eq!(
            l0e1.tensor_flags & (SLAB_FLAG_GATE | SLAB_FLAG_UP | SLAB_FLAG_DOWN),
            SLAB_FLAG_GATE | SLAB_FLAG_UP | SLAB_FLAG_DOWN
        );
        assert_eq!(
            decode_slab_role_quants(l0e1.reserved),
            Some([
                Some(QuantType::Q4K as u32),
                Some(QuantType::Iq4Xs as u32),
                Some(QuantType::Q6K as u32),
            ])
        );
        let mut expected_l0e1 = Vec::new();
        expected_l0e1.extend_from_slice(&l0_gate[144..288]);
        expected_l0e1.extend_from_slice(&l0_up[136..272]);
        expected_l0e1.extend_from_slice(&l0_down[210..420]);
        let mut got_l0e1 = vec![0u8; l0e1.payload_bytes as usize];
        reader.read_slab_into(0, 1, &mut got_l0e1).expect("read L0 E1");
        assert_eq!(got_l0e1, expected_l0e1);

        // Verify L1 E0 encoded IQ2_XS + IQ3_XXS + Q5_K verbatim.
        let l1e0 = reader.slab(1, 0).expect("L1 E0");
        assert_eq!(
            decode_slab_role_quants(l1e0.reserved),
            Some([
                Some(QuantType::Iq2Xs as u32),
                Some(QuantType::Iq3Xxs as u32),
                Some(QuantType::Q5K as u32),
            ])
        );
        let mut expected_l1e0 = Vec::new();
        expected_l1e0.extend_from_slice(&l1_gate[..74]);
        expected_l1e0.extend_from_slice(&l1_up[..98]);
        expected_l1e0.extend_from_slice(&l1_down[..176]);
        let mut got_l1e0 = vec![0u8; l1e0.payload_bytes as usize];
        reader.read_slab_into(1, 0, &mut got_l1e0).expect("read L1 E0");
        assert_eq!(got_l1e0, expected_l1e0);

        // Verify sidecar manifest + 4 KiB-aligned blob round-trip + categories.
        let sr = SidecarReader::open(&sidecar).expect("open sidecar");
        assert_eq!(sr.verify_all().expect("verify sidecar"), 5);
        assert_eq!(sr.manifest().shard_count, 2);
        assert_eq!(sr.tensors_by_kind(SidecarTensorKind::Embedding).len(), 1);
        assert_eq!(sr.tensors_by_kind(SidecarTensorKind::Attention).len(), 1);
        assert_eq!(sr.tensors_by_kind(SidecarTensorKind::SharedExpert).len(), 1);
        assert_eq!(sr.tensors_by_kind(SidecarTensorKind::Router).len(), 1);
        assert_eq!(sr.tensors_by_kind(SidecarTensorKind::Norm).len(), 1);

        for (name, expected, shard_idx) in [
            ("token_embd.weight", &emb, 0u32),
            ("blk.0.attn_q.weight", &attn_q, 0),
            ("blk.0.ffn_gate_shexp.weight", &shexp, 1),
            ("blk.0.ffn_gate_inp.weight", &router, 1),
            ("blk.0.ffn_norm.weight", &norm, 0),
        ] {
            let entry = sr.tensor(name).expect("entry");
            assert_eq!(entry.shard_index, shard_idx);
            assert!(is_aligned(entry.file_offset, DEFAULT_ALIGNMENT));
            assert!(is_aligned(entry.padded_bytes, DEFAULT_ALIGNMENT));
            let mut buf = vec![0u8; entry.payload_bytes as usize];
            let n = sr.read_tensor_into(name, &mut buf).expect("read tensor");
            assert_eq!(n, expected.len());
            assert_eq!(&buf, expected);
        }

        // Reject sidecar manifest path traversal and corrupted blob bytes.
        let bad_json = sr
            .manifest()
            .to_json()
            .replace("\"out.sidecar.bin\"", "\"../escape.bin\"");
        assert!(SidecarManifest::from_json(&bad_json).is_err());

        let data_path = sidecar_data_path_for_manifest(&sidecar);
        let mut blob = std::fs::read(&data_path).expect("read blob");
        blob[0] ^= 0xAA;
        std::fs::write(&data_path, &blob).expect("write corrupt blob");
        let sr_corrupt = SidecarReader::open(&sidecar).expect("manifest still ok");
        assert!(matches!(
            sr_corrupt.verify_all(),
            Err(FormatError::ChecksumMismatch { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_validation_rejects_bad_shards_sizes_and_bounds() {
        let dir = tmp_path("bad-gguf-dir");
        std::fs::create_dir_all(&dir).expect("mkdir");

        // 1. Missing shard, zero index, out-of-range index, width mismatch.
        let miss = dir.join("m-00001-of-00002.gguf");
        std::fs::write(&miss, b"GGUF").unwrap();
        assert!(discover_gguf_shards(&miss).is_err());
        assert!(discover_gguf_shards(dir.join("m-00000-of-00002.gguf")).is_err());
        assert!(discover_gguf_shards(dir.join("m-00003-of-00002.gguf")).is_err());
        assert!(discover_gguf_shards(dir.join("m-001-of-0002.gguf")).is_err());
        let _ = std::fs::remove_file(&miss);

        // 2. split.count mismatch inside GGUF metadata.
        let sc1 = dir.join("sc-00001-of-00002.gguf");
        let sc2 = dir.join("sc-00002-of-00002.gguf");
        write_custom_gguf_shard(&sc1, Some(0), Some(3), &[], &[]);
        write_custom_gguf_shard(&sc2, Some(1), Some(2), &[], &[]);
        assert!(GgufShardSet::open(&sc1).is_err());
        let _ = std::fs::remove_file(&sc1);
        let _ = std::fs::remove_file(&sc2);

        // 3. total_bytes % n_exp != 0 rejection (Q6_K: 256 elems = 210 B, n_exp = 4 -> 210 % 4 = 2).
        let bad_div = dir.join("bad-div.gguf");
        let bad_out = dir.join("bad-div.emoe");
        write_custom_gguf_shard(
            &bad_div,
            None,
            None,
            &[],
            &[RawGgufTensor {
                name: "blk.0.ffn_gate_exps.weight",
                dims: &[64, 1, 4],
                quant: QuantType::Q6K,
                payload: vec![0u8; 210],
            }],
        );
        let err = repack_gguf_to_emoe(&bad_div, &bad_out, &RepackOptions::default())
            .expect_err("must reject non-divisible total_bytes % n_exp");
        assert!(err.to_string().contains("not divisible by n_exp"), "got: {err}");

        // 4. Mismatched n_exp across tensors in the same stacked layer.
        let bad_nexp = dir.join("bad-nexp.gguf");
        write_custom_gguf_shard(
            &bad_nexp,
            None,
            None,
            &[],
            &[
                RawGgufTensor {
                    name: "blk.0.ffn_gate_exps.weight",
                    dims: &[256, 1, 2],
                    quant: QuantType::Q4K,
                    payload: vec![0u8; tensor_bytes(&[256, 1, 2], QuantType::Q4K)],
                },
                RawGgufTensor {
                    name: "blk.0.ffn_up_exps.weight",
                    dims: &[256, 1, 4],
                    quant: QuantType::Q4K,
                    payload: vec![0u8; tensor_bytes(&[256, 1, 4], QuantType::Q4K)],
                },
            ],
        );
        assert!(repack_gguf_to_emoe(&bad_nexp, &bad_out, &RepackOptions::default()).is_err());

        // 5. Duplicate tensor across shards.
        let d1 = dir.join("dup-00001-of-00002.gguf");
        let d2 = dir.join("dup-00002-of-00002.gguf");
        let t_dup = RawGgufTensor {
            name: "blk.0.ffn_gate_exps.weight",
            dims: &[256, 1, 2],
            quant: QuantType::Q4K,
            payload: vec![0u8; tensor_bytes(&[256, 1, 2], QuantType::Q4K)],
        };
        write_custom_gguf_shard(&d1, Some(0), Some(2), &[], std::slice::from_ref(&t_dup));
        write_custom_gguf_shard(&d2, Some(1), Some(2), &[], &[t_dup]);
        assert!(GgufShardSet::open(&d1).is_err());

        // 6. Truncated shard payload rejected by bounds check.
        let trunc = dir.join("trunc.gguf");
        write_custom_gguf_shard(
            &trunc,
            None,
            None,
            &[],
            &[RawGgufTensor {
                name: "blk.0.ffn_gate_exps.weight",
                dims: &[256, 1, 2],
                quant: QuantType::Q5K,
                payload: vec![0u8; tensor_bytes(&[256, 1, 2], QuantType::Q5K)],
            }],
        );
        let len = std::fs::metadata(&trunc).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&trunc)
            .unwrap()
            .set_len(len - 8)
            .unwrap();
        assert!(GgufShardSet::open(&trunc).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
