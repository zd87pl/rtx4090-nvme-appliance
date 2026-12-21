//! Streaming `.emoe` file writer with strict 4096-byte slab alignment and integrity hashing.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::checksum::{crc32c, Sha256Hasher};
use crate::header::{
    EmoeHeader, EmoeHeaderConfig, DEFAULT_ALIGNMENT, EMOE_HEADER_SIZE, EMOE_VERSION,
    FILE_SHA256_OFFSET, FLAG_HAS_FILE_SHA256, FLAG_HAS_ROUTER_STATS, FLAG_SLAB_CRC32C,
};
use crate::slab::{
    align_up, is_aligned, SlabEntry, TransitionPrior, SLAB_ENTRY_BYTES, TRANSITION_PRIOR_BYTES,
};
use crate::FormatError;

const COPY_CHUNK: usize = 1024 * 1024;
const ZERO_PAD_BUF_CAP: usize = 64 * 1024;

pub struct EmoeWriter {
    file: File,
    cfg: EmoeHeaderConfig,
    slab_table_offset: u64,
    reserved_slab_table_bytes: u64,
    reserved_router_offset: u64,
    reserved_router_bytes: u64,
    data_section_offset: u64,
    cursor: u64,
    zero_pad_buf: Vec<u8>,
    slabs: Vec<SlabEntry>,
    router_priors: Vec<TransitionPrior>,
}

impl EmoeWriter {
    pub fn create<P: AsRef<Path>>(path: P, cfg: EmoeHeaderConfig) -> Result<Self, FormatError> {
        let align = cfg.alignment;
        let min_align = DEFAULT_ALIGNMENT.max(EMOE_HEADER_SIZE as u64);
        if align == 0 || !align.is_power_of_two() || align < min_align {
            return Err(FormatError::AlignmentError(format!(
                "alignment must be a power of two >= {min_align}, got {align}"
            )));
        }

        let max_slabs = cfg
            .max_slabs
            .unwrap_or(u64::from(cfg.num_layers) * u64::from(cfg.num_experts_per_layer));
        let slab_table_offset = align;
        let reserved_slab_table_bytes = align_up(max_slabs * SLAB_ENTRY_BYTES as u64, align);
        let reserved_router_offset = slab_table_offset + reserved_slab_table_bytes;
        let reserved_router_bytes = if cfg.reserved_router_priors > 0 {
            align_up(
                cfg.reserved_router_priors as u64 * TRANSITION_PRIOR_BYTES as u64,
                align,
            )
        } else {
            0
        };
        let data_section_offset = reserved_router_offset + reserved_router_bytes;
        if !is_aligned(data_section_offset, align) {
            return Err(FormatError::AlignmentError(format!(
                "data_section_offset {data_section_offset} not aligned to {align}"
            )));
        }

        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)?;

        // Leave header/index region zeroed until finish().
        file.set_len(data_section_offset)?;
        file.seek(SeekFrom::Start(data_section_offset))?;

        let zero_buf_len = (align as usize).min(ZERO_PAD_BUF_CAP);
        Ok(Self {
            file,
            cfg,
            slab_table_offset,
            reserved_slab_table_bytes,
            reserved_router_offset,
            reserved_router_bytes,
            data_section_offset,
            cursor: data_section_offset,
            zero_pad_buf: vec![0u8; zero_buf_len],
            slabs: Vec::with_capacity(max_slabs as usize),
            router_priors: Vec::new(),
        })
    }

    /// Write one expert slab aligned to `cfg.alignment`, supporting mixed quant per slab.
    pub fn write_slab(
        &mut self,
        layer_id: u32,
        expert_id: u32,
        quant_type: u32,
        tensor_flags: u32,
        payload: &[u8],
    ) -> Result<SlabEntry, FormatError> {
        self.write_slab_with_reserved(layer_id, expert_id, quant_type, tensor_flags, 0, payload)
    }

    /// Write one expert slab with explicit `SlabEntry.reserved` metadata (used for per-role
    /// mixed-quant encoding when `SLAB_FLAG_MIXED_QUANT` is set).
    pub fn write_slab_with_reserved(
        &mut self,
        layer_id: u32,
        expert_id: u32,
        quant_type: u32,
        tensor_flags: u32,
        reserved: u32,
        payload: &[u8],
    ) -> Result<SlabEntry, FormatError> {
        let align = self.cfg.alignment;
        if !is_aligned(self.cursor, align) {
            return Err(FormatError::AlignmentError(format!(
                "writer cursor {} not aligned to {align}",
                self.cursor
            )));
        }

        let payload_bytes = payload.len() as u64;
        let padded_bytes = align_up(payload_bytes, align);
        let pad_len = (padded_bytes - payload_bytes) as usize;
        let crc = if self.cfg.enable_slab_crc32c {
            crc32c(payload)
        } else {
            0
        };

        let entry = SlabEntry {
            layer_id,
            expert_id,
            file_offset: self.cursor,
            payload_bytes,
            padded_bytes,
            crc32c: crc,
            quant_type,
            tensor_flags,
            reserved,
        };

        self.file.write_all(payload)?;
        let mut remaining_pad = pad_len;
        while remaining_pad > 0 {
            let chunk = remaining_pad.min(self.zero_pad_buf.len());
            self.file.write_all(&self.zero_pad_buf[..chunk])?;
            remaining_pad -= chunk;
        }

        self.cursor += padded_bytes;
        self.slabs.push(entry);
        Ok(entry)
    }

    /// Attach sparse `L -> L+1` router transition priors stored in the optional router table.
    pub fn write_router_stats(&mut self, priors: &[TransitionPrior]) -> Result<(), FormatError> {
        self.router_priors.extend_from_slice(priors);
        Ok(())
    }

    /// Finalize slab index, optional router stats, header CRC32C, and optional file SHA-256.
    pub fn finish(mut self) -> Result<EmoeHeader, FormatError> {
        let align = self.cfg.alignment;
        let slab_table_bytes = self.slabs.len() as u64 * SLAB_ENTRY_BYTES as u64;
        let slab_table_padded = align_up(slab_table_bytes, align);

        let router_stats_bytes = self.router_priors.len() as u64 * TRANSITION_PRIOR_BYTES as u64;
        let router_stats_padded = if router_stats_bytes > 0 {
            align_up(router_stats_bytes, align)
        } else {
            0
        };

        let required_data_offset = self.slab_table_offset + slab_table_padded + router_stats_padded;
        let actual_data_len = self.cursor - self.data_section_offset;

        // Shift the data section if actual tables exceed pre-reserved room.
        if required_data_offset > self.data_section_offset {
            let delta = required_data_offset - self.data_section_offset;
            shift_region_forward(
                &mut self.file,
                self.data_section_offset,
                actual_data_len,
                delta,
            )?;
            for slab in &mut self.slabs {
                slab.file_offset += delta;
            }
            self.data_section_offset += delta;
            self.cursor += delta;
        } else if slab_table_padded > self.reserved_slab_table_bytes
            || router_stats_padded > self.reserved_router_bytes
        {
            // Fits in combined reserved space; update router offset cleanly.
            self.reserved_router_offset = self.slab_table_offset + slab_table_padded;
        }

        let total_file_bytes = align_up(self.cursor, align);
        if total_file_bytes > self.cursor {
            self.file.set_len(total_file_bytes)?;
        }

        // Write slab table.
        self.file.seek(SeekFrom::Start(self.slab_table_offset))?;
        let mut table_buf = Vec::with_capacity(slab_table_padded as usize);
        for entry in &self.slabs {
            table_buf.extend_from_slice(&entry.encode());
        }
        table_buf.resize(slab_table_padded as usize, 0);
        self.file.write_all(&table_buf)?;

        // Write optional router transition stats table.
        let router_stats_offset = if router_stats_bytes > 0 {
            let off = self.slab_table_offset + slab_table_padded;
            self.file.seek(SeekFrom::Start(off))?;
            let mut rbuf = Vec::with_capacity(router_stats_padded as usize);
            for p in &self.router_priors {
                rbuf.extend_from_slice(&p.encode());
            }
            rbuf.resize(router_stats_padded as usize, 0);
            self.file.write_all(&rbuf)?;
            off
        } else {
            0
        };

        let mut flags = 0u32;
        if router_stats_bytes > 0 {
            flags |= FLAG_HAS_ROUTER_STATS;
        }
        if self.cfg.enable_slab_crc32c {
            flags |= FLAG_SLAB_CRC32C;
        }
        if self.cfg.enable_file_sha256 {
            flags |= FLAG_HAS_FILE_SHA256;
        }

        let mut header = EmoeHeader {
            format_version: EMOE_VERSION,
            header_size: EMOE_HEADER_SIZE as u32,
            alignment: align,
            flags,
            num_layers: self.cfg.num_layers,
            num_experts_per_layer: self.cfg.num_experts_per_layer,
            top_k: self.cfg.top_k,
            hidden_dim: self.cfg.hidden_dim,
            intermediate_dim: self.cfg.intermediate_dim,
            quant_type: self.cfg.quant_type,
            quant_block_size: self.cfg.quant_type.block_size(),
            num_shared_experts: self.cfg.num_shared_experts,
            vocab_size: self.cfg.vocab_size,
            slab_table_offset: self.slab_table_offset,
            slab_table_bytes,
            slab_count: self.slabs.len() as u64,
            data_section_offset: self.data_section_offset,
            total_file_bytes,
            router_stats_offset,
            router_stats_bytes,
            header_crc32c: 0,
            model_name: self.cfg.model_name,
            source_desc: self.cfg.source_desc,
            file_sha256: [0u8; 32],
        };

        let encoded = header.encode();
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&encoded)?;
        self.file.flush()?;

        if self.cfg.enable_file_sha256 {
            let digest = compute_file_sha256_zeroing_field(&mut self.file, total_file_bytes)?;
            header.file_sha256 = digest;
            self.file.seek(SeekFrom::Start(FILE_SHA256_OFFSET as u64))?;
            self.file.write_all(&digest)?;
            self.file.flush()?;
        }

        self.file.sync_all()?;
        Ok(header)
    }
}

pub(crate) fn compute_file_sha256_zeroing_field(
    file: &mut File,
    total_len: u64,
) -> Result<[u8; 32], FormatError> {
    let mut hasher = Sha256Hasher::new();
    let mut buf = vec![0u8; COPY_CHUNK];
    let mut pos: u64 = 0;
    file.seek(SeekFrom::Start(0))?;
    while pos < total_len {
        let want = (total_len - pos).min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..want])?;
        if pos == 0 && want >= FILE_SHA256_OFFSET + 32 {
            buf[FILE_SHA256_OFFSET..FILE_SHA256_OFFSET + 32].fill(0);
        }
        hasher.update(&buf[..want]);
        pos += want as u64;
    }
    Ok(hasher.finalize())
}

fn shift_region_forward(
    file: &mut File,
    start: u64,
    len: u64,
    delta: u64,
) -> Result<(), FormatError> {
    if len == 0 || delta == 0 {
        return Ok(());
    }
    file.set_len(start + len + delta)?;
    let mut buf = vec![0u8; COPY_CHUNK];
    let mut remaining = len;
    while remaining > 0 {
        let chunk = remaining.min(buf.len() as u64) as usize;
        let src_off = start + remaining - chunk as u64;
        let dst_off = src_off + delta;
        file.seek(SeekFrom::Start(src_off))?;
        file.read_exact(&mut buf[..chunk])?;
        file.seek(SeekFrom::Start(dst_off))?;
        file.write_all(&buf[..chunk])?;
        remaining -= chunk as u64;
    }
    Ok(())
}
