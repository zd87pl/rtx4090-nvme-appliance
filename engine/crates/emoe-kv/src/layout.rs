//! 4 KiB page-aligned `.ekv` KV-page layout descriptors and validation (MFlashKV #4).

use std::fmt;

/// Strict NVMe `O_DIRECT` page alignment (4096 bytes) preventing sub-page read amplification.
pub const EKV_PAGE_SIZE: u64 = 4096;
/// Magic header identifying an `.ekv` paged KV store.
pub const EKV_MAGIC: [u8; 8] = *b"EKV\x00\x01\x00\x00\x00";
/// Current `.ekv` format version.
pub const EKV_VERSION: u32 = 1;
/// Default token block size matching MFlashKV (16-token chunks aligned to exact 4 KiB multiples).
pub const EKV_DEFAULT_TOKENS_PER_PAGE: u32 = 16;
/// Fixed encoded header size (4096 bytes so page 0 begins directly on a 4 KiB boundary).
pub const EKV_HEADER_BYTES: usize = 4096;
/// Fixed encoded descriptor size per KV page entry (32 bytes).
pub const EKV_DESCRIPTOR_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    AlignmentError(String),
    InvalidLayout(String),
    InvalidHeader(String),
    UnknownPage(KvPageId),
    InsufficientVram { required: u64, budget: u64 },
    BudgetViolation(String),
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlignmentError(m) => write!(f, "KV alignment error: {m}"),
            Self::InvalidLayout(m) => write!(f, "invalid KV layout: {m}"),
            Self::InvalidHeader(m) => write!(f, "invalid .ekv header: {m}"),
            Self::UnknownPage(p) => write!(f, "unknown KV page {p}"),
            Self::InsufficientVram { required, budget } => {
                write!(
                    f,
                    "insufficient KV VRAM ({required} B required, {budget} B budget)"
                )
            }
            Self::BudgetViolation(m) => write!(f, "shared pool budget violation: {m}"),
        }
    }
}

impl std::error::Error for KvError {}

/// Storage tier for a KV page.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvTier {
    Vram = 0,
    Ram = 1,
    Nvme = 2,
}

/// Unique virtual page address supporting 100K+ token multi-turn agent sessions.
/// With 16 tokens/page, `u32` `page_idx` addresses > 68 billion tokens per layer/session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KvPageId {
    pub session_id: u64,
    pub layer: u32,
    pub page_idx: u32,
}

impl KvPageId {
    pub const fn new(session_id: u64, layer: u32, page_idx: u32) -> Self {
        Self {
            session_id,
            layer,
            page_idx,
        }
    }

    pub const fn from_token_offset(
        session_id: u64,
        layer: u32,
        token_offset: u64,
        tokens_per_page: u32,
    ) -> Self {
        let page_idx = (token_offset / tokens_per_page as u64) as u32;
        Self::new(session_id, layer, page_idx)
    }

    pub const fn first_token(self, tokens_per_page: u32) -> u64 {
        (self.page_idx as u64) * (tokens_per_page as u64)
    }
}

impl fmt::Display for KvPageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "S{}L{}P{}", self.session_id, self.layer, self.page_idx)
    }
}

/// Quantization/dtype encoding for KV cache pages.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvDtype {
    Fp16 = 0,
    Bf16 = 1,
    Fp8E4M3 = 2,
    Q8_0 = 3,
}

impl KvDtype {
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 => 2,
            Self::Fp8E4M3 | Self::Q8_0 => 1,
        }
    }

    pub fn from_u32(v: u32) -> Result<Self, KvError> {
        match v {
            0 => Ok(Self::Fp16),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::Fp8E4M3),
            3 => Ok(Self::Q8_0),
            other => Err(KvError::InvalidHeader(format!("unknown KV dtype {other}"))),
        }
    }
}

/// Check strict 4 KiB page alignment.
pub const fn is_ekv_aligned(val: u64) -> bool {
    val % EKV_PAGE_SIZE == 0
}

/// Round `val` up to the next 4 KiB page boundary.
pub const fn align_up_ekv(val: u64) -> u64 {
    let rem = val % EKV_PAGE_SIZE;
    if rem == 0 {
        val
    } else {
        val + (EKV_PAGE_SIZE - rem)
    }
}

/// Geometry descriptor for one `.ekv` paged KV cache store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageLayout {
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub tokens_per_page: u32,
    pub dtype: KvDtype,
    /// Exact on-disk byte size of a single K+V page (must be a non-zero multiple of 4096 B).
    pub page_bytes: u64,
    /// Raw unpadded K+V payload bytes before optional 4 KiB alignment rounding.
    pub payload_bytes: u64,
}

impl KvPageLayout {
    /// Construct a validated `.ekv` layout where each `tokens_per_page` K+V chunk is stored
    /// as an exact multiple of 4096 B for zero sub-page `O_DIRECT` read amplification.
    pub fn new(
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        tokens_per_page: u32,
        dtype: KvDtype,
    ) -> Result<Self, KvError> {
        if num_layers == 0 || num_kv_heads == 0 || head_dim == 0 || tokens_per_page == 0 {
            return Err(KvError::InvalidLayout(
                "layers, kv_heads, head_dim, and tokens_per_page must be > 0".into(),
            ));
        }
        // K + V tensors for one page in one layer.
        let payload_bytes = 2u64
            .saturating_mul(tokens_per_page as u64)
            .saturating_mul(num_kv_heads as u64)
            .saturating_mul(head_dim as u64)
            .saturating_mul(dtype.bytes_per_elem() as u64);
        let page_bytes = align_up_ekv(payload_bytes);
        if page_bytes == 0 || !is_ekv_aligned(page_bytes) {
            return Err(KvError::AlignmentError(format!(
                "page_bytes {page_bytes} is not aligned to {EKV_PAGE_SIZE}"
            )));
        }
        Ok(Self {
            num_layers,
            num_kv_heads,
            head_dim,
            tokens_per_page,
            dtype,
            page_bytes,
            payload_bytes,
        })
    }

    /// Construct a layout requiring zero internal padding (exact 4 KiB multiple payload,
    /// matching MFlashKV's 16-token = N × 4 KiB read invariant).
    pub fn new_exact_4k(
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        tokens_per_page: u32,
        dtype: KvDtype,
    ) -> Result<Self, KvError> {
        let layout = Self::new(num_layers, num_kv_heads, head_dim, tokens_per_page, dtype)?;
        if !is_ekv_aligned(layout.payload_bytes) {
            return Err(KvError::AlignmentError(format!(
                "raw KV payload {} B is not an exact multiple of {EKV_PAGE_SIZE} B",
                layout.payload_bytes
            )));
        }
        Ok(layout)
    }

    /// Number of virtual pages required to represent `total_tokens` per layer.
    pub const fn pages_for_tokens(&self, total_tokens: u64) -> u32 {
        total_tokens.div_ceil(self.tokens_per_page as u64) as u32
    }

    /// Total aligned bytes for `total_tokens` across all layers in a session.
    pub fn total_bytes_for_tokens(&self, total_tokens: u64) -> u64 {
        u64::from(self.pages_for_tokens(total_tokens))
            .saturating_mul(u64::from(self.num_layers))
            .saturating_mul(self.page_bytes)
    }

    /// Sub-page read amplification in bytes per `O_DIRECT` page read.
    pub const fn read_amplification_bytes(&self) -> u64 {
        self.page_bytes.saturating_sub(self.payload_bytes)
    }

    /// Encode a 4096-byte `.ekv` header.
    pub fn encode_header(&self, page_table_bytes: u64) -> Result<[u8; EKV_HEADER_BYTES], KvError> {
        if !is_ekv_aligned(self.page_bytes) {
            return Err(KvError::AlignmentError(format!(
                "page_bytes {} not aligned to {EKV_PAGE_SIZE}",
                self.page_bytes
            )));
        }
        let mut h = [0u8; EKV_HEADER_BYTES];
        h[0..8].copy_from_slice(&EKV_MAGIC);
        h[8..12].copy_from_slice(&EKV_VERSION.to_le_bytes());
        h[12..16].copy_from_slice(&self.num_layers.to_le_bytes());
        h[16..20].copy_from_slice(&self.num_kv_heads.to_le_bytes());
        h[20..24].copy_from_slice(&self.head_dim.to_le_bytes());
        h[24..28].copy_from_slice(&self.tokens_per_page.to_le_bytes());
        h[28..32].copy_from_slice(&(self.dtype as u32).to_le_bytes());
        h[32..40].copy_from_slice(&EKV_PAGE_SIZE.to_le_bytes());
        h[40..48].copy_from_slice(&self.page_bytes.to_le_bytes());
        h[48..56].copy_from_slice(&self.payload_bytes.to_le_bytes());
        h[56..64].copy_from_slice(&page_table_bytes.to_le_bytes());
        Ok(h)
    }

    /// Decode and strictly validate a 4096-byte `.ekv` header.
    pub fn decode_header(buf: &[u8]) -> Result<(Self, u64), KvError> {
        if buf.len() < EKV_HEADER_BYTES {
            return Err(KvError::InvalidHeader(format!(
                "short .ekv header: {} bytes",
                buf.len()
            )));
        }
        if buf[0..8] != EKV_MAGIC {
            return Err(KvError::InvalidHeader("bad .ekv magic".into()));
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if version != EKV_VERSION {
            return Err(KvError::InvalidHeader(format!(
                "unsupported .ekv version {version}"
            )));
        }
        let num_layers = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let num_kv_heads = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let head_dim = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let tokens_per_page = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        let dtype = KvDtype::from_u32(u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]))?;
        let align = u64::from_le_bytes([
            buf[32], buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39],
        ]);
        let page_bytes = u64::from_le_bytes([
            buf[40], buf[41], buf[42], buf[43], buf[44], buf[45], buf[46], buf[47],
        ]);
        let payload_bytes = u64::from_le_bytes([
            buf[48], buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55],
        ]);
        let table_bytes = u64::from_le_bytes([
            buf[56], buf[57], buf[58], buf[59], buf[60], buf[61], buf[62], buf[63],
        ]);
        if align != EKV_PAGE_SIZE {
            return Err(KvError::AlignmentError(format!(
                "header alignment {align} != {EKV_PAGE_SIZE}"
            )));
        }
        if page_bytes == 0 || !is_ekv_aligned(page_bytes) {
            return Err(KvError::AlignmentError(format!(
                "header page_bytes {page_bytes} not aligned to {EKV_PAGE_SIZE}"
            )));
        }
        if payload_bytes > page_bytes {
            return Err(KvError::InvalidHeader(format!(
                "payload_bytes {payload_bytes} > page_bytes {page_bytes}"
            )));
        }
        Ok((
            Self {
                num_layers,
                num_kv_heads,
                head_dim,
                tokens_per_page,
                dtype,
                page_bytes,
                payload_bytes,
            },
            table_bytes,
        ))
    }
}

/// On-disk / NVMe backing descriptor for a single 4 KiB-aligned KV page (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageDescriptor {
    pub page_id: KvPageId,
    /// Absolute byte offset in the `.ekv` file (must be 4096 B aligned).
    pub file_offset: u64,
    /// Aligned byte length (must be a non-zero multiple of 4096 B).
    pub byte_len: u64,
}

impl KvPageDescriptor {
    pub fn new(page_id: KvPageId, file_offset: u64, byte_len: u64) -> Result<Self, KvError> {
        let desc = Self {
            page_id,
            file_offset,
            byte_len,
        };
        desc.validate()?;
        Ok(desc)
    }

    pub fn validate(&self) -> Result<(), KvError> {
        if !is_ekv_aligned(self.file_offset) {
            return Err(KvError::AlignmentError(format!(
                "KV page {} file_offset {} not aligned to {EKV_PAGE_SIZE}",
                self.page_id, self.file_offset
            )));
        }
        if self.byte_len == 0 || !is_ekv_aligned(self.byte_len) {
            return Err(KvError::AlignmentError(format!(
                "KV page {} byte_len {} must be non-zero multiple of {EKV_PAGE_SIZE}",
                self.page_id, self.byte_len
            )));
        }
        Ok(())
    }

    pub fn encode(&self) -> [u8; EKV_DESCRIPTOR_BYTES] {
        let mut b = [0u8; EKV_DESCRIPTOR_BYTES];
        b[0..8].copy_from_slice(&self.page_id.session_id.to_le_bytes());
        b[8..12].copy_from_slice(&self.page_id.layer.to_le_bytes());
        b[12..16].copy_from_slice(&self.page_id.page_idx.to_le_bytes());
        b[16..24].copy_from_slice(&self.file_offset.to_le_bytes());
        b[24..32].copy_from_slice(&self.byte_len.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, KvError> {
        if b.len() < EKV_DESCRIPTOR_BYTES {
            return Err(KvError::InvalidHeader(format!(
                "short KV page descriptor: {} bytes",
                b.len()
            )));
        }
        let session_id = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let layer = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let page_idx = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        let file_offset =
            u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
        let byte_len = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
        Self::new(KvPageId::new(session_id, layer, page_idx), file_offset, byte_len)
    }
}
