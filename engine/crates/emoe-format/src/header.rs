//! Fixed-size 4096-byte `.emoe` binary header definition and serialization.

use std::fmt;
use std::str::FromStr;

use crate::checksum::crc32c;
use crate::FormatError;

pub const EMOE_MAGIC: [u8; 8] = *b"EMOE\x00\x01\x00\x00";
pub const EMOE_VERSION: u32 = 1;
pub const EMOE_HEADER_SIZE: usize = 4096;
pub const DEFAULT_ALIGNMENT: u64 = 4096;

/// Header flag: optional router transition prior table is present.
pub const FLAG_HAS_ROUTER_STATS: u32 = 1 << 0;
/// Header flag: each SlabEntry carries a CRC32C checksum over its payload bytes.
pub const FLAG_SLAB_CRC32C: u32 = 1 << 1;
/// Header flag: `file_sha256` stores the SHA-256 of the entire file (with field zeroed).
pub const FLAG_HAS_FILE_SHA256: u32 = 1 << 2;

const HEADER_CRC_COVER_LEN: usize = 120;
const HEADER_CRC_OFFSET: usize = 120;
const MODEL_NAME_OFFSET: usize = 124;
const MODEL_NAME_LEN: usize = 64;
const SOURCE_DESC_OFFSET: usize = 188;
const SOURCE_DESC_LEN: usize = 64;
pub const FILE_SHA256_OFFSET: usize = 252;
pub const FILE_SHA256_LEN: usize = 32;

/// Quantization type identifier encoded per-header and per-slab (supports mixed quant).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantType {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    Q4K = 5,
    Q2K = 6,
    Iq2Xxs = 7,
    Q5K = 8,
    Q6K = 9,
    Iq2Xs = 10,
    Iq3Xxs = 11,
    Iq4Xs = 12,
}

impl QuantType {
    pub fn from_u32(val: u32) -> Result<Self, FormatError> {
        match val {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::Q8_0),
            4 => Ok(Self::Q4_0),
            5 => Ok(Self::Q4K),
            6 => Ok(Self::Q2K),
            7 => Ok(Self::Iq2Xxs),
            8 => Ok(Self::Q5K),
            9 => Ok(Self::Q6K),
            10 => Ok(Self::Iq2Xs),
            11 => Ok(Self::Iq3Xxs),
            12 => Ok(Self::Iq4Xs),
            other => Err(FormatError::InvalidHeader(format!(
                "unknown quant_type id: {other}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
            Self::Q4K => "Q4_K",
            Self::Q2K => "Q2_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq4Xs => "IQ4_XS",
        }
    }

    /// Block element count used by this quantization scheme.
    pub fn block_size(self) -> u32 {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Q4_0 => 32,
            Self::Q4K
            | Self::Q2K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq4Xs => 256,
        }
    }

    /// Encoded bytes per quantization block.
    pub fn bytes_per_block(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => 34,   // f16 scale (2) + 32 x i8 (32)
            Self::Q4_0 => 18,   // f16 scale (2) + 16 packed bytes (16)
            Self::Q4K => 144,   // ggml Q4_K block
            Self::Q2K => 84,    // ggml Q2_K block
            Self::Iq2Xxs => 66, // ggml IQ2_XXS block
            Self::Q5K => 176,   // ggml Q5_K block: 2*f16 + 12 + 32 + 128
            Self::Q6K => 210,   // ggml Q6_K block: 128 + 64 + 16 + f16
            Self::Iq2Xs => 74,  // ggml IQ2_XS block: f16 + 32*u16 + 8
            Self::Iq3Xxs => 98, // ggml IQ3_XXS block: f16 + 96
            Self::Iq4Xs => 136, // ggml IQ4_XS block: f16 + u16 + 4 + 128
        }
    }

    /// Approximate effective bits per weight including block scales.
    pub fn bits_per_weight(self) -> f64 {
        (self.bytes_per_block() as f64 * 8.0) / self.block_size() as f64
    }
}

impl fmt::Display for QuantType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuantType {
    type Err = FormatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "F32" | "FP32" => Ok(Self::F32),
            "F16" | "FP16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "Q8_0" | "Q8" => Ok(Self::Q8_0),
            "Q4_0" | "Q4" => Ok(Self::Q4_0),
            "Q4_K" | "Q4K" | "Q4_K_M" => Ok(Self::Q4K),
            "Q2_K" | "Q2K" => Ok(Self::Q2K),
            "Q5_K" | "Q5K" | "Q5_K_M" | "Q5_K_S" => Ok(Self::Q5K),
            "Q6_K" | "Q6K" | "Q6_K_L" => Ok(Self::Q6K),
            "IQ2_XXS" | "IQ2XXS" => Ok(Self::Iq2Xxs),
            "IQ2_XS" | "IQ2XS" => Ok(Self::Iq2Xs),
            "IQ3_XXS" | "IQ3XXS" => Ok(Self::Iq3Xxs),
            "IQ4_XS" | "IQ4XS" => Ok(Self::Iq4Xs),
            other => Err(FormatError::InvalidHeader(format!(
                "unsupported quant_type '{other}'"
            ))),
        }
    }
}

/// Decoded `.emoe` header page (4096 bytes on disk, little-endian).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmoeHeader {
    pub format_version: u32,
    pub header_size: u32,
    pub alignment: u64,
    pub flags: u32,
    pub num_layers: u32,
    pub num_experts_per_layer: u32,
    pub top_k: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub quant_type: QuantType,
    pub quant_block_size: u32,
    pub num_shared_experts: u32,
    pub vocab_size: u32,
    pub slab_table_offset: u64,
    pub slab_table_bytes: u64,
    pub slab_count: u64,
    pub data_section_offset: u64,
    pub total_file_bytes: u64,
    pub router_stats_offset: u64,
    pub router_stats_bytes: u64,
    pub header_crc32c: u32,
    pub model_name: String,
    pub source_desc: String,
    pub file_sha256: [u8; 32],
}

impl EmoeHeader {
    pub fn has_router_stats(&self) -> bool {
        self.flags & FLAG_HAS_ROUTER_STATS != 0 && self.router_stats_bytes > 0
    }

    pub fn has_slab_crc32c(&self) -> bool {
        self.flags & FLAG_SLAB_CRC32C != 0
    }

    pub fn has_file_sha256(&self) -> bool {
        self.flags & FLAG_HAS_FILE_SHA256 != 0
    }

    /// Serialize into a 4096-byte page, recomputing `header_crc32c` over bytes `0..120`.
    pub fn encode(&mut self) -> [u8; EMOE_HEADER_SIZE] {
        let mut buf = [0u8; EMOE_HEADER_SIZE];
        buf[0..8].copy_from_slice(&EMOE_MAGIC);
        put_u32(&mut buf, 8, self.format_version);
        put_u32(&mut buf, 12, self.header_size);
        put_u64(&mut buf, 16, self.alignment);
        put_u32(&mut buf, 24, self.flags);
        put_u32(&mut buf, 28, self.num_layers);
        put_u32(&mut buf, 32, self.num_experts_per_layer);
        put_u32(&mut buf, 36, self.top_k);
        put_u32(&mut buf, 40, self.hidden_dim);
        put_u32(&mut buf, 44, self.intermediate_dim);
        put_u32(&mut buf, 48, self.quant_type as u32);
        put_u32(&mut buf, 52, self.quant_block_size);
        put_u32(&mut buf, 56, self.num_shared_experts);
        put_u32(&mut buf, 60, self.vocab_size);
        put_u64(&mut buf, 64, self.slab_table_offset);
        put_u64(&mut buf, 72, self.slab_table_bytes);
        put_u64(&mut buf, 80, self.slab_count);
        put_u64(&mut buf, 88, self.data_section_offset);
        put_u64(&mut buf, 96, self.total_file_bytes);
        put_u64(&mut buf, 104, self.router_stats_offset);
        put_u64(&mut buf, 112, self.router_stats_bytes);

        let crc = crc32c(&buf[..HEADER_CRC_COVER_LEN]);
        self.header_crc32c = crc;
        put_u32(&mut buf, HEADER_CRC_OFFSET, crc);

        write_fixed_str(
            &mut buf[MODEL_NAME_OFFSET..MODEL_NAME_OFFSET + MODEL_NAME_LEN],
            &self.model_name,
        );
        write_fixed_str(
            &mut buf[SOURCE_DESC_OFFSET..SOURCE_DESC_OFFSET + SOURCE_DESC_LEN],
            &self.source_desc,
        );
        buf[FILE_SHA256_OFFSET..FILE_SHA256_OFFSET + FILE_SHA256_LEN]
            .copy_from_slice(&self.file_sha256);
        buf
    }

    /// Decode and validate a 4096-byte header page.
    pub fn decode(buf: &[u8; EMOE_HEADER_SIZE]) -> Result<Self, FormatError> {
        if buf[0..8] != EMOE_MAGIC {
            return Err(FormatError::InvalidHeader(format!(
                "bad magic bytes: {:02x?}",
                &buf[0..8]
            )));
        }
        let stored_crc = get_u32(buf, HEADER_CRC_OFFSET);
        let computed_crc = crc32c(&buf[..HEADER_CRC_COVER_LEN]);
        if stored_crc != computed_crc {
            return Err(FormatError::ChecksumMismatch {
                context: "header".to_string(),
                expected: stored_crc,
                actual: computed_crc,
            });
        }

        let format_version = get_u32(buf, 8);
        if format_version != EMOE_VERSION {
            return Err(FormatError::InvalidHeader(format!(
                "unsupported format_version {format_version} (expected {EMOE_VERSION})"
            )));
        }
        let header_size = get_u32(buf, 12);
        if header_size != EMOE_HEADER_SIZE as u32 {
            return Err(FormatError::InvalidHeader(format!(
                "unexpected header_size {header_size} (expected {EMOE_HEADER_SIZE})"
            )));
        }
        let alignment = get_u64(buf, 16);
        if alignment == 0 || !alignment.is_power_of_two() || alignment < DEFAULT_ALIGNMENT {
            return Err(FormatError::AlignmentError(format!(
                "invalid alignment {alignment} (must be power-of-two >= {DEFAULT_ALIGNMENT})"
            )));
        }

        let mut file_sha256 = [0u8; 32];
        file_sha256.copy_from_slice(&buf[FILE_SHA256_OFFSET..FILE_SHA256_OFFSET + FILE_SHA256_LEN]);

        Ok(Self {
            format_version,
            header_size,
            alignment,
            flags: get_u32(buf, 24),
            num_layers: get_u32(buf, 28),
            num_experts_per_layer: get_u32(buf, 32),
            top_k: get_u32(buf, 36),
            hidden_dim: get_u32(buf, 40),
            intermediate_dim: get_u32(buf, 44),
            quant_type: QuantType::from_u32(get_u32(buf, 48))?,
            quant_block_size: get_u32(buf, 52),
            num_shared_experts: get_u32(buf, 56),
            vocab_size: get_u32(buf, 60),
            slab_table_offset: get_u64(buf, 64),
            slab_table_bytes: get_u64(buf, 72),
            slab_count: get_u64(buf, 80),
            data_section_offset: get_u64(buf, 88),
            total_file_bytes: get_u64(buf, 96),
            router_stats_offset: get_u64(buf, 104),
            router_stats_bytes: get_u64(buf, 112),
            header_crc32c: stored_crc,
            model_name: read_fixed_str(&buf[MODEL_NAME_OFFSET..MODEL_NAME_OFFSET + MODEL_NAME_LEN]),
            source_desc: read_fixed_str(
                &buf[SOURCE_DESC_OFFSET..SOURCE_DESC_OFFSET + SOURCE_DESC_LEN],
            ),
            file_sha256,
        })
    }
}

/// Configuration passed to `EmoeWriter::create`.
#[derive(Debug, Clone)]
pub struct EmoeHeaderConfig {
    pub model_name: String,
    pub source_desc: String,
    pub alignment: u64,
    pub num_layers: u32,
    pub num_experts_per_layer: u32,
    pub top_k: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub quant_type: QuantType,
    pub num_shared_experts: u32,
    pub vocab_size: u32,
    pub enable_slab_crc32c: bool,
    pub enable_file_sha256: bool,
    /// Optional pre-reserved slab capacity (defaults to `num_layers * num_experts_per_layer`).
    pub max_slabs: Option<u64>,
    /// Optional pre-reserved number of `TransitionPrior` records to avoid shifting data on finish.
    pub reserved_router_priors: usize,
}

impl EmoeHeaderConfig {
    pub fn new(
        model_name: impl Into<String>,
        num_layers: u32,
        num_experts_per_layer: u32,
        top_k: u32,
        hidden_dim: u32,
        intermediate_dim: u32,
        quant_type: QuantType,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            source_desc: "synthetic".to_string(),
            alignment: DEFAULT_ALIGNMENT,
            num_layers,
            num_experts_per_layer,
            top_k,
            hidden_dim,
            intermediate_dim,
            quant_type,
            num_shared_experts: 1,
            vocab_size: 32_000,
            enable_slab_crc32c: true,
            enable_file_sha256: true,
            max_slabs: None,
            reserved_router_priors: 0,
        }
    }
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

fn write_fixed_str(dst: &mut [u8], s: &str) {
    dst.fill(0);
    let bytes = s.as_bytes();
    let take = bytes.len().min(dst.len());
    dst[..take].copy_from_slice(&bytes[..take]);
}

fn read_fixed_str(src: &[u8]) -> String {
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    String::from_utf8_lossy(&src[..end]).into_owned()
}
