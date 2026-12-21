//! `.emoe` 4096-byte aligned expert-major binary format, checksums, GGUF v2/v3 repacker,
//! and deterministic synthetic MoE generator.

use std::fmt;

pub mod checksum;
pub mod gguf;
pub mod header;
pub mod reader;
pub mod slab;
pub mod synthetic;
pub mod writer;

pub use checksum::{
    crc32c, crc32c_backend_name, crc32c_update_slicing8, hex_digest, sha256, Crc32cHasher,
    Sha256Hasher,
};
pub use gguf::{
    repack_gguf_to_emoe, write_synthetic_gguf, GgufFile, GgufTensorInfo, RepackOptions,
    SyntheticGgufSpec,
};
pub use header::{
    EmoeHeader, EmoeHeaderConfig, QuantType, DEFAULT_ALIGNMENT, EMOE_HEADER_SIZE, EMOE_MAGIC,
    EMOE_VERSION, FLAG_HAS_FILE_SHA256, FLAG_HAS_ROUTER_STATS, FLAG_SLAB_CRC32C,
};
pub use reader::{EmoeReader, VerifyReport};
pub use slab::{align_up, is_aligned, SlabEntry, TransitionPrior, SLAB_ENTRY_BYTES};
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
}
