//! Slab index entry (48 bytes) and router transition prior record (16 bytes).

use crate::FormatError;

pub const SLAB_ENTRY_BYTES: usize = 48;
pub const TRANSITION_PRIOR_BYTES: usize = 16;

/// `SlabEntry.tensor_flags` bit: gate projection present in slab payload.
pub const SLAB_FLAG_GATE: u32 = 1 << 0;
/// `SlabEntry.tensor_flags` bit: up projection present in slab payload.
pub const SLAB_FLAG_UP: u32 = 1 << 1;
/// `SlabEntry.tensor_flags` bit: down projection present in slab payload.
pub const SLAB_FLAG_DOWN: u32 = 1 << 2;
/// `SlabEntry.tensor_flags` bit: tensors inside this slab use mixed quant types.
/// When set, `SlabEntry.reserved` encodes `[gate_qt, up_qt, down_qt, 0x01]` (`0xFF` = absent).
pub const SLAB_FLAG_MIXED_QUANT: u32 = 1 << 3;
const SLAB_ROLE_QUANT_TAG: u8 = 0x01;
const SLAB_ROLE_ABSENT: u8 = 0xFF;

/// Pack per-role (`gate`, `up`, `down`) `QuantType` IDs into `SlabEntry.reserved`.
pub fn encode_slab_role_quants(gate: Option<u32>, up: Option<u32>, down: Option<u32>) -> u32 {
    let b0 = gate.and_then(|q| u8::try_from(q).ok()).unwrap_or(SLAB_ROLE_ABSENT);
    let b1 = up.and_then(|q| u8::try_from(q).ok()).unwrap_or(SLAB_ROLE_ABSENT);
    let b2 = down.and_then(|q| u8::try_from(q).ok()).unwrap_or(SLAB_ROLE_ABSENT);
    u32::from_le_bytes([b0, b1, b2, SLAB_ROLE_QUANT_TAG])
}

/// Unpack per-role (`gate`, `up`, `down`) `QuantType` IDs from `SlabEntry.reserved`
/// when [`SLAB_FLAG_MIXED_QUANT`] is set. Returns `None` if tag is absent/legacy.
pub fn decode_slab_role_quants(reserved: u32) -> Option<[Option<u32>; 3]> {
    let bytes = reserved.to_le_bytes();
    if bytes[3] != SLAB_ROLE_QUANT_TAG {
        return None;
    }
    let map = |b: u8| {
        if b == SLAB_ROLE_ABSENT {
            None
        } else {
            Some(u32::from(b))
        }
    };
    Some([map(bytes[0]), map(bytes[1]), map(bytes[2])])
}

/// Alignment helper rounding `value` up to a multiple of power-of-two `align`.
pub const fn align_up(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

pub const fn is_aligned(value: u64, align: u64) -> bool {
    align != 0 && value % align == 0
}

/// 48-byte entry describing one contiguous 4096-aligned expert slab on NVMe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabEntry {
    pub layer_id: u32,
    pub expert_id: u32,
    pub file_offset: u64,
    pub payload_bytes: u64,
    pub padded_bytes: u64,
    pub crc32c: u32,
    pub quant_type: u32,
    pub tensor_flags: u32,
    pub reserved: u32,
}

impl SlabEntry {
    pub fn encode(&self) -> [u8; SLAB_ENTRY_BYTES] {
        let mut b = [0u8; SLAB_ENTRY_BYTES];
        b[0..4].copy_from_slice(&self.layer_id.to_le_bytes());
        b[4..8].copy_from_slice(&self.expert_id.to_le_bytes());
        b[8..16].copy_from_slice(&self.file_offset.to_le_bytes());
        b[16..24].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[24..32].copy_from_slice(&self.padded_bytes.to_le_bytes());
        b[32..36].copy_from_slice(&self.crc32c.to_le_bytes());
        b[36..40].copy_from_slice(&self.quant_type.to_le_bytes());
        b[40..44].copy_from_slice(&self.tensor_flags.to_le_bytes());
        b[44..48].copy_from_slice(&self.reserved.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, FormatError> {
        if b.len() < SLAB_ENTRY_BYTES {
            return Err(FormatError::InvalidSlabTable(format!(
                "short slab entry: {} bytes",
                b.len()
            )));
        }
        Ok(Self {
            layer_id: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            expert_id: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            file_offset: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            payload_bytes: u64::from_le_bytes([
                b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
            ]),
            padded_bytes: u64::from_le_bytes([
                b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
            ]),
            crc32c: u32::from_le_bytes([b[32], b[33], b[34], b[35]]),
            quant_type: u32::from_le_bytes([b[36], b[37], b[38], b[39]]),
            tensor_flags: u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            reserved: u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
        })
    }
}

/// Optional 16-byte sparse `L -> L+1` router transition prior stored in `.emoe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransitionPrior {
    pub src_layer: u32,
    pub src_expert: u32,
    pub dst_expert: u32,
    /// Transition probability quantized to `[0, 65535]`.
    pub prob_q16: u16,
    pub reserved: u16,
}

impl TransitionPrior {
    pub fn from_prob(src_layer: u32, src_expert: u32, dst_expert: u32, prob: f32) -> Self {
        let clamped = prob.clamp(0.0, 1.0);
        Self {
            src_layer,
            src_expert,
            dst_expert,
            prob_q16: (clamped * 65535.0).round() as u16,
            reserved: 0,
        }
    }

    pub fn prob(self) -> f32 {
        f32::from(self.prob_q16) / 65535.0
    }

    pub fn encode(&self) -> [u8; TRANSITION_PRIOR_BYTES] {
        let mut b = [0u8; TRANSITION_PRIOR_BYTES];
        b[0..4].copy_from_slice(&self.src_layer.to_le_bytes());
        b[4..8].copy_from_slice(&self.src_expert.to_le_bytes());
        b[8..12].copy_from_slice(&self.dst_expert.to_le_bytes());
        b[12..14].copy_from_slice(&self.prob_q16.to_le_bytes());
        b[14..16].copy_from_slice(&self.reserved.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, FormatError> {
        if b.len() < TRANSITION_PRIOR_BYTES {
            return Err(FormatError::InvalidSlabTable(format!(
                "short transition prior: {} bytes",
                b.len()
            )));
        }
        Ok(Self {
            src_layer: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            src_expert: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            dst_expert: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            prob_q16: u16::from_le_bytes([b[12], b[13]]),
            reserved: u16::from_le_bytes([b[14], b[15]]),
        })
    }
}
