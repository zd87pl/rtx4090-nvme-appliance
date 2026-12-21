//! `.emoe` reader, alignment/integrity verifier, and thread-safe random slab reads.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::checksum::{crc32c, hex_digest};
use crate::header::{EmoeHeader, EMOE_HEADER_SIZE};
use crate::slab::{
    is_aligned, SlabEntry, TransitionPrior, SLAB_ENTRY_BYTES, TRANSITION_PRIOR_BYTES,
};
use crate::writer::compute_file_sha256_zeroing_field;
use crate::FormatError;

/// Verification summary returned by [`EmoeReader::verify_all`].
#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub path: PathBuf,
    pub total_file_bytes: u64,
    pub alignment: u64,
    pub slab_count: usize,
    pub aligned_slabs: usize,
    pub crc_checked_slabs: usize,
    pub router_priors_count: usize,
    pub sha256_verified: bool,
    pub sha256_hex: Option<String>,
}

/// Reader for 4096-byte aligned expert-major `.emoe` archives.
pub struct EmoeReader {
    path: PathBuf,
    file: File,
    header: EmoeHeader,
    slabs: Vec<SlabEntry>,
    index: HashMap<(u32, u32), usize>,
    router_priors: Vec<TransitionPrior>,
}

impl EmoeReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let path_buf = path.as_ref().to_path_buf();
        let mut file = File::open(&path_buf)?;
        let actual_len = file.metadata()?.len();
        if actual_len < EMOE_HEADER_SIZE as u64 {
            return Err(FormatError::InvalidHeader(format!(
                "file too small for header: {actual_len} bytes"
            )));
        }

        let mut hbuf = [0u8; EMOE_HEADER_SIZE];
        file.read_exact(&mut hbuf)?;
        let header = EmoeHeader::decode(&hbuf)?;

        let align = header.alignment;
        if !is_aligned(header.slab_table_offset, align) {
            return Err(FormatError::AlignmentError(format!(
                "slab_table_offset {} not aligned to {align}",
                header.slab_table_offset
            )));
        }
        if !is_aligned(header.data_section_offset, align) {
            return Err(FormatError::AlignmentError(format!(
                "data_section_offset {} not aligned to {align}",
                header.data_section_offset
            )));
        }
        if !is_aligned(header.total_file_bytes, align) {
            return Err(FormatError::AlignmentError(format!(
                "total_file_bytes {} not aligned to {align}",
                header.total_file_bytes
            )));
        }
        if actual_len != header.total_file_bytes {
            return Err(FormatError::InvalidHeader(format!(
                "file size mismatch: on-disk {actual_len} != header {}",
                header.total_file_bytes
            )));
        }

        let expected_table_bytes = header.slab_count.saturating_mul(SLAB_ENTRY_BYTES as u64);
        if header.slab_table_bytes < expected_table_bytes {
            return Err(FormatError::InvalidSlabTable(format!(
                "slab_table_bytes {} smaller than slab_count * 48 = {expected_table_bytes}",
                header.slab_table_bytes
            )));
        }
        let table_end = header
            .slab_table_offset
            .checked_add(header.slab_table_bytes)
            .ok_or_else(|| FormatError::InvalidSlabTable("slab table offset overflow".into()))?;
        if table_end > header.data_section_offset || table_end > actual_len {
            return Err(FormatError::InvalidSlabTable(
                "slab table extends past data section or EOF".into(),
            ));
        }

        let mut tbuf = vec![0u8; expected_table_bytes as usize];
        file.seek(SeekFrom::Start(header.slab_table_offset))?;
        file.read_exact(&mut tbuf)?;

        let mut slabs = Vec::with_capacity(header.slab_count as usize);
        let mut index = HashMap::with_capacity(header.slab_count as usize);
        for (i, chunk) in tbuf.chunks_exact(SLAB_ENTRY_BYTES).enumerate() {
            let entry = SlabEntry::decode(chunk)?;
            if index.insert((entry.layer_id, entry.expert_id), i).is_some() {
                return Err(FormatError::InvalidSlabTable(format!(
                    "duplicate slab entry for layer {} expert {}",
                    entry.layer_id, entry.expert_id
                )));
            }
            slabs.push(entry);
        }

        let mut router_priors = Vec::new();
        if header.has_router_stats() {
            if !is_aligned(header.router_stats_offset, align) {
                return Err(FormatError::AlignmentError(format!(
                    "router_stats_offset {} not aligned to {align}",
                    header.router_stats_offset
                )));
            }
            if header.router_stats_bytes % TRANSITION_PRIOR_BYTES as u64 != 0 {
                return Err(FormatError::InvalidSlabTable(
                    "router_stats_bytes not a multiple of 16".into(),
                ));
            }
            let r_end = header
                .router_stats_offset
                .checked_add(header.router_stats_bytes)
                .ok_or_else(|| FormatError::InvalidSlabTable("router offset overflow".into()))?;
            if r_end > header.data_section_offset || r_end > actual_len {
                return Err(FormatError::InvalidSlabTable(
                    "router stats extend past data section or EOF".into(),
                ));
            }
            let mut rbuf = vec![0u8; header.router_stats_bytes as usize];
            file.seek(SeekFrom::Start(header.router_stats_offset))?;
            file.read_exact(&mut rbuf)?;
            router_priors.reserve(rbuf.len() / TRANSITION_PRIOR_BYTES);
            for chunk in rbuf.chunks_exact(TRANSITION_PRIOR_BYTES) {
                router_priors.push(TransitionPrior::decode(chunk)?);
            }
        }

        Ok(Self {
            path: path_buf,
            file,
            header,
            slabs,
            index,
            router_priors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &EmoeHeader {
        &self.header
    }

    pub fn slabs(&self) -> &[SlabEntry] {
        &self.slabs
    }

    pub fn router_priors(&self) -> &[TransitionPrior] {
        &self.router_priors
    }

    pub fn slab(&self, layer: u32, expert: u32) -> Option<&SlabEntry> {
        self.index.get(&(layer, expert)).map(|&i| &self.slabs[i])
    }

    /// Validate that a slab entry satisfies strict 4 KiB (and header alignment) requirements
    /// for zero-amplification `O_DIRECT` reads.
    pub fn validate_direct_io_slab(&self, entry: &SlabEntry) -> Result<(), FormatError> {
        let align = self.header.alignment.max(crate::header::DEFAULT_ALIGNMENT);
        if !is_aligned(entry.file_offset, align) {
            return Err(FormatError::AlignmentError(format!(
                "slab L{} E{} file_offset {} not aligned to {align}",
                entry.layer_id, entry.expert_id, entry.file_offset
            )));
        }
        if !is_aligned(entry.padded_bytes, align) {
            return Err(FormatError::AlignmentError(format!(
                "slab L{} E{} padded_bytes {} not aligned to {align}",
                entry.layer_id, entry.expert_id, entry.padded_bytes
            )));
        }
        if entry.payload_bytes > entry.padded_bytes {
            return Err(FormatError::InvalidSlabTable(format!(
                "slab L{} E{} payload_bytes {} exceeds padded_bytes {}",
                entry.layer_id, entry.expert_id, entry.payload_bytes, entry.padded_bytes
            )));
        }
        let end = entry
            .file_offset
            .checked_add(entry.padded_bytes)
            .ok_or_else(|| FormatError::InvalidSlabTable("slab end overflow".into()))?;
        if end > self.header.total_file_bytes {
            return Err(FormatError::InvalidSlabTable(format!(
                "slab L{} E{} extends past EOF ({end} > {})",
                entry.layer_id, entry.expert_id, self.header.total_file_bytes
            )));
        }
        Ok(())
    }

    /// Read a slab with strict 4 KiB direct-I/O alignment checks on offset, length, and `buf`.
    pub fn read_slab_direct_aligned(
        &self,
        layer: u32,
        expert: u32,
        buf: &mut [u8],
    ) -> Result<usize, FormatError> {
        let entry = self.slab(layer, expert).ok_or_else(|| {
            FormatError::InvalidSlabTable(format!("missing slab L{layer} E{expert}"))
        })?;
        self.validate_direct_io_slab(entry)?;
        let align = self.header.alignment.max(crate::header::DEFAULT_ALIGNMENT);
        let to_read = entry.padded_bytes as usize;
        if buf.len() < to_read {
            return Err(FormatError::AlignmentError(format!(
                "direct I/O buffer too small for L{layer} E{expert}: {} < {to_read}",
                buf.len()
            )));
        }
        if !is_aligned(buf.as_ptr() as u64, align) {
            return Err(FormatError::AlignmentError(format!(
                "direct I/O buffer pointer {:p} not aligned to {align}",
                buf.as_ptr()
            )));
        }
        read_exact_at(&self.file, entry.file_offset, &mut buf[..to_read])?;
        Ok(to_read)
    }

    /// Read a slab's aligned padded bytes (or payload bytes if `buf.len() == payload_bytes`)
    /// into `buf`, returning bytes read.
    pub fn read_slab_into(
        &self,
        layer: u32,
        expert: u32,
        buf: &mut [u8],
    ) -> Result<usize, FormatError> {
        let entry = self.slab(layer, expert).ok_or_else(|| {
            FormatError::InvalidSlabTable(format!("missing slab L{layer} E{expert}"))
        })?;
        let to_read = if buf.len() as u64 >= entry.padded_bytes {
            entry.padded_bytes as usize
        } else if buf.len() as u64 >= entry.payload_bytes {
            entry.payload_bytes as usize
        } else {
            return Err(FormatError::InvalidSlabTable(format!(
                "buffer too small for L{layer} E{expert}: {} < {}",
                buf.len(),
                entry.payload_bytes
            )));
        };

        read_exact_at(&self.file, entry.file_offset, &mut buf[..to_read])?;
        Ok(to_read)
    }

    /// Verify header CRC32C, every slab's alignment/non-overlap/CRC32C, padding, and optional SHA-256.
    pub fn verify_all(&self, verify_sha256: bool) -> Result<VerifyReport, FormatError> {
        let align = self.header.alignment;
        let mut sorted: Vec<&SlabEntry> = self.slabs.iter().collect();
        sorted.sort_by_key(|s| s.file_offset);

        let mut prev_end = self.header.data_section_offset;
        let mut aligned_slabs = 0usize;
        let mut crc_checked = 0usize;
        let mut buf = Vec::new();

        for entry in sorted {
            if !is_aligned(entry.file_offset, align) {
                return Err(FormatError::AlignmentError(format!(
                    "slab L{} E{} offset {} not aligned to {align}",
                    entry.layer_id, entry.expert_id, entry.file_offset
                )));
            }
            if !is_aligned(entry.padded_bytes, align) {
                return Err(FormatError::AlignmentError(format!(
                    "slab L{} E{} padded_bytes {} not aligned to {align}",
                    entry.layer_id, entry.expert_id, entry.padded_bytes
                )));
            }
            if entry.payload_bytes > entry.padded_bytes {
                return Err(FormatError::InvalidSlabTable(format!(
                    "slab L{} E{} payload {} > padded {}",
                    entry.layer_id, entry.expert_id, entry.payload_bytes, entry.padded_bytes
                )));
            }
            if entry.file_offset < prev_end {
                return Err(FormatError::InvalidSlabTable(format!(
                    "slab L{} E{} overlaps previous region ({} < {prev_end})",
                    entry.layer_id, entry.expert_id, entry.file_offset
                )));
            }
            let end = entry
                .file_offset
                .checked_add(entry.padded_bytes)
                .ok_or_else(|| FormatError::InvalidSlabTable("slab end overflow".into()))?;
            if end > self.header.total_file_bytes {
                return Err(FormatError::InvalidSlabTable(format!(
                    "slab L{} E{} exceeds EOF ({end} > {})",
                    entry.layer_id, entry.expert_id, self.header.total_file_bytes
                )));
            }
            prev_end = end;
            aligned_slabs += 1;

            let need = entry.padded_bytes as usize;
            if buf.len() < need {
                buf.resize(need, 0);
            }
            read_exact_at(&self.file, entry.file_offset, &mut buf[..need])?;

            let payload = &buf[..entry.payload_bytes as usize];
            if self.header.has_slab_crc32c() {
                let actual = crc32c(payload);
                if actual != entry.crc32c {
                    return Err(FormatError::ChecksumMismatch {
                        context: format!("slab L{} E{}", entry.layer_id, entry.expert_id),
                        expected: entry.crc32c,
                        actual,
                    });
                }
                crc_checked += 1;
            }
        }

        let mut sha256_verified = false;
        let mut sha256_hex = None;
        if verify_sha256 && self.header.has_file_sha256() {
            let mut f = File::open(&self.path)?;
            let actual = compute_file_sha256_zeroing_field(&mut f, self.header.total_file_bytes)?;
            if actual != self.header.file_sha256 {
                return Err(FormatError::Sha256Mismatch {
                    expected: hex_digest(&self.header.file_sha256),
                    actual: hex_digest(&actual),
                });
            }
            sha256_verified = true;
            sha256_hex = Some(hex_digest(&actual));
        } else if self.header.has_file_sha256() {
            sha256_hex = Some(hex_digest(&self.header.file_sha256));
        }

        Ok(VerifyReport {
            path: self.path.clone(),
            total_file_bytes: self.header.total_file_bytes,
            alignment: align,
            slab_count: self.slabs.len(),
            aligned_slabs,
            crc_checked_slabs: crc_checked,
            router_priors_count: self.router_priors.len(),
            sha256_verified,
            sha256_hex,
        })
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), FormatError> {
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(FormatError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during pread",
            )));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), FormatError> {
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(buf)?;
    Ok(())
}
