//! Dense / shared-expert / attention / router / norm tensor sidecar format (v1).
//!
//! # Sidecar Specification (`emoe-dense-sidecar` v1)
//!
//! When repacking a real multi-shard MoE GGUF archive into expert-major `.emoe`,
//! non-routed tensors (embeddings, output head, attention projections, shared experts,
//! router gates/biases, and layer norms) remain resident in VRAM/RAM rather than being
//! paged as routed expert slabs. The sidecar stores them in two companion files:
//!
//! 1. **Binary blob (`<stem>.sidecar.bin`)**:
//!    - Contiguous sequence of tensor payloads.
//!    - Every tensor starts at a multiple of `alignment` (power of two, `>= 4096` bytes)
//!      and is zero-padded to `padded_bytes = align_up(payload_bytes, alignment)` for
//!      zero-amplification `O_DIRECT` loading.
//! 2. **JSON manifest (`<stem>.sidecar.json`)**:
//!    - `schema`: `"emoe-dense-sidecar"`
//!    - `schema_version`: `1`
//!    - `model_name`: string
//!    - `source_gguf_version`: integer (`2` or `3`)
//!    - `shard_count`: integer (`>= 1`)
//!    - `alignment`: integer (power of two, `>= 4096`)
//!    - `data_file`: basename of the companion `.bin` file (relative to manifest directory;
//!      absolute paths and `..` components are rejected)
//!    - `total_data_bytes`: total byte size of `data_file` (aligned to `alignment`)
//!    - `tensor_count`: integer matching `tensors.len()`
//!    - `tensors`: array of descriptors `{ name, kind, ggml_type, quant, dims, file_offset,
//!      payload_bytes, padded_bytes, crc32c, shard_index }`

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use crate::checksum::crc32c;
use crate::header::{QuantType, DEFAULT_ALIGNMENT};
use crate::slab::{align_up, is_aligned};
use crate::FormatError;

pub const SIDECAR_SCHEMA: &str = "emoe-dense-sidecar";
pub const SIDECAR_SCHEMA_VERSION: u32 = 1;
const ZERO_PAD_CAP: usize = 64 * 1024;

/// Semantic category for a non-routed tensor stored in the `.emoe` sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SidecarTensorKind {
    Embedding,
    Attention,
    SharedExpert,
    Router,
    Norm,
    Other,
}

impl SidecarTensorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Attention => "attention",
            Self::SharedExpert => "shared_expert",
            Self::Router => "router",
            Self::Norm => "norm",
            Self::Other => "other",
        }
    }

    pub fn parse(s: &str) -> Result<Self, FormatError> {
        match s {
            "embedding" => Ok(Self::Embedding),
            "attention" => Ok(Self::Attention),
            "shared_expert" => Ok(Self::SharedExpert),
            "router" => Ok(Self::Router),
            "norm" => Ok(Self::Norm),
            "other" => Ok(Self::Other),
            other => Err(FormatError::InvalidHeader(format!(
                "unknown sidecar tensor kind '{other}'"
            ))),
        }
    }
}

/// Classify a non-expert GGUF tensor name into its sidecar category.
pub fn classify_sidecar_tensor(name: &str) -> SidecarTensorKind {
    if name.starts_with("token_embd")
        || name.starts_with("output.")
        || name == "output"
        || name.starts_with("output_norm")
        || name.starts_with("position_embd")
    {
        return SidecarTensorKind::Embedding;
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((_layer, tail)) = rest.split_once('.') {
            if tail.starts_with("attn_") {
                return SidecarTensorKind::Attention;
            }
            if tail.contains("_shexp")
                || tail.starts_with("ffn_shared")
                || tail.contains("_shared_")
            {
                return SidecarTensorKind::SharedExpert;
            }
            if tail.starts_with("ffn_gate_inp")
                || tail.starts_with("exp_probs_b")
                || tail.contains("router")
            {
                return SidecarTensorKind::Router;
            }
            if tail.contains("norm") {
                return SidecarTensorKind::Norm;
            }
        }
    }
    SidecarTensorKind::Other
}

/// Descriptor for one aligned tensor stored inside the sidecar binary blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarTensorEntry {
    pub name: String,
    pub kind: SidecarTensorKind,
    pub ggml_type: u32,
    pub quant: QuantType,
    pub dims: Vec<u64>,
    pub file_offset: u64,
    pub payload_bytes: u64,
    pub padded_bytes: u64,
    pub crc32c: u32,
    pub shard_index: u32,
}

/// Complete parsed metadata manifest for a companion sidecar binary blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarManifest {
    pub schema: String,
    pub schema_version: u32,
    pub model_name: String,
    pub source_gguf_version: u32,
    pub shard_count: u32,
    pub alignment: u64,
    pub data_file: String,
    pub total_data_bytes: u64,
    pub tensor_count: u64,
    pub tensors: Vec<SidecarTensorEntry>,
}

impl SidecarManifest {
    /// Serialize the manifest to clean deterministic JSON.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(256 + self.tensors.len() * 192);
        s.push_str("{\n");
        push_kv_str(&mut s, 2, "schema", &self.schema, true);
        push_kv_u64(&mut s, 2, "schema_version", u64::from(self.schema_version), true);
        push_kv_str(&mut s, 2, "model_name", &self.model_name, true);
        push_kv_u64(
            &mut s,
            2,
            "source_gguf_version",
            u64::from(self.source_gguf_version),
            true,
        );
        push_kv_u64(&mut s, 2, "shard_count", u64::from(self.shard_count), true);
        push_kv_u64(&mut s, 2, "alignment", self.alignment, true);
        push_kv_str(&mut s, 2, "data_file", &self.data_file, true);
        push_kv_u64(&mut s, 2, "total_data_bytes", self.total_data_bytes, true);
        push_kv_u64(&mut s, 2, "tensor_count", self.tensor_count, true);
        s.push_str("  \"tensors\": [\n");
        for (i, t) in self.tensors.iter().enumerate() {
            s.push_str("    {\n");
            push_kv_str(&mut s, 6, "name", &t.name, true);
            push_kv_str(&mut s, 6, "kind", t.kind.as_str(), true);
            push_kv_u64(&mut s, 6, "ggml_type", u64::from(t.ggml_type), true);
            push_kv_str(&mut s, 6, "quant", t.quant.as_str(), true);
            s.push_str("      \"dims\": [");
            for (di, d) in t.dims.iter().enumerate() {
                if di > 0 {
                    s.push_str(", ");
                }
                s.push_str(&d.to_string());
            }
            s.push_str("],\n");
            push_kv_u64(&mut s, 6, "file_offset", t.file_offset, true);
            push_kv_u64(&mut s, 6, "payload_bytes", t.payload_bytes, true);
            push_kv_u64(&mut s, 6, "padded_bytes", t.padded_bytes, true);
            push_kv_u64(&mut s, 6, "crc32c", u64::from(t.crc32c), true);
            push_kv_u64(&mut s, 6, "shard_index", u64::from(t.shard_index), false);
            s.push_str("    }");
            if i + 1 < self.tensors.len() {
                s.push(',');
            }
            s.push('\n');
        }
        s.push_str("  ]\n");
        s.push_str("}\n");
        s
    }

    /// Parse and validate a sidecar manifest JSON document.
    pub fn from_json(raw: &str) -> Result<Self, FormatError> {
        let val = JsonParser::new(raw).parse()?;
        let obj = as_obj(&val, "sidecar manifest root")?;

        let schema = req_str(obj, "schema")?;
        if schema != SIDECAR_SCHEMA {
            return Err(FormatError::InvalidHeader(format!(
                "unexpected sidecar schema '{schema}' (expected '{SIDECAR_SCHEMA}')"
            )));
        }
        let schema_version = req_u32(obj, "schema_version")?;
        if schema_version != SIDECAR_SCHEMA_VERSION {
            return Err(FormatError::InvalidHeader(format!(
                "unsupported sidecar schema_version {schema_version} (expected {SIDECAR_SCHEMA_VERSION})"
            )));
        }
        let model_name = req_str(obj, "model_name")?;
        let source_gguf_version = req_u32(obj, "source_gguf_version")?;
        let shard_count = req_u32(obj, "shard_count")?;
        if shard_count == 0 {
            return Err(FormatError::InvalidHeader(
                "sidecar shard_count must be >= 1".into(),
            ));
        }
        let alignment = req_u64(obj, "alignment")?;
        if alignment == 0 || !alignment.is_power_of_two() || alignment < DEFAULT_ALIGNMENT {
            return Err(FormatError::AlignmentError(format!(
                "invalid sidecar alignment {alignment} (must be power of two >= {DEFAULT_ALIGNMENT})"
            )));
        }
        let data_file = req_str(obj, "data_file")?;
        validate_safe_data_file_name(&data_file)?;
        let total_data_bytes = req_u64(obj, "total_data_bytes")?;
        if !is_aligned(total_data_bytes, alignment) {
            return Err(FormatError::AlignmentError(format!(
                "sidecar total_data_bytes {total_data_bytes} not aligned to {alignment}"
            )));
        }
        let tensor_count = req_u64(obj, "tensor_count")?;
        let arr = match obj.get("tensors") {
            Some(JsonVal::Arr(a)) => a,
            _ => {
                return Err(FormatError::InvalidHeader(
                    "sidecar manifest missing 'tensors' array".into(),
                ));
            }
        };
        if arr.len() as u64 != tensor_count {
            return Err(FormatError::InvalidHeader(format!(
                "sidecar tensor_count {tensor_count} does not match tensors.len() {}",
                arr.len()
            )));
        }

        let mut tensors = Vec::with_capacity(arr.len());
        let mut seen = HashMap::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let tobj = as_obj(item, "sidecar tensor entry")?;
            let name = req_str(tobj, "name")?;
            if seen.insert(name.clone(), i).is_some() {
                return Err(FormatError::InvalidHeader(format!(
                    "duplicate sidecar tensor '{name}'"
                )));
            }
            let kind = SidecarTensorKind::parse(&req_str(tobj, "kind")?)?;
            let ggml_type = req_u32(tobj, "ggml_type")?;
            let quant_raw = req_str(tobj, "quant")?;
            let quant = quant_raw.parse::<QuantType>()?;
            if let Ok(mapped) = crate::gguf::ggml_type_to_quant(ggml_type) {
                if mapped != quant {
                    return Err(FormatError::InvalidHeader(format!(
                        "sidecar tensor '{name}' ggml_type {ggml_type} ({}) mismatches quant '{}'",
                        mapped.as_str(),
                        quant.as_str()
                    )));
                }
            }
            let dims_val = match tobj.get("dims") {
                Some(JsonVal::Arr(d)) => d,
                _ => {
                    return Err(FormatError::InvalidHeader(format!(
                        "sidecar tensor '{name}' missing 'dims' array"
                    )));
                }
            };
            let mut dims = Vec::with_capacity(dims_val.len());
            for dv in dims_val {
                match dv {
                    JsonVal::Num(n) => dims.push(*n),
                    _ => {
                        return Err(FormatError::InvalidHeader(format!(
                            "sidecar tensor '{name}' has non-integer dim"
                        )));
                    }
                }
            }
            let file_offset = req_u64(tobj, "file_offset")?;
            let payload_bytes = req_u64(tobj, "payload_bytes")?;
            let padded_bytes = req_u64(tobj, "padded_bytes")?;
            let crc32c = req_u32(tobj, "crc32c")?;
            let shard_index = req_u32(tobj, "shard_index")?;
            if !is_aligned(file_offset, alignment) {
                return Err(FormatError::AlignmentError(format!(
                    "sidecar tensor '{name}' file_offset {file_offset} not aligned to {alignment}"
                )));
            }
            if !is_aligned(padded_bytes, alignment) {
                return Err(FormatError::AlignmentError(format!(
                    "sidecar tensor '{name}' padded_bytes {padded_bytes} not aligned to {alignment}"
                )));
            }
            if payload_bytes > padded_bytes {
                return Err(FormatError::InvalidHeader(format!(
                    "sidecar tensor '{name}' payload_bytes {payload_bytes} > padded_bytes {padded_bytes}"
                )));
            }
            let end = file_offset.checked_add(padded_bytes).ok_or_else(|| {
                FormatError::InvalidHeader(format!("sidecar tensor '{name}' offset overflow"))
            })?;
            if end > total_data_bytes {
                return Err(FormatError::InvalidHeader(format!(
                    "sidecar tensor '{name}' extends past total_data_bytes ({end} > {total_data_bytes})"
                )));
            }
            if shard_index >= shard_count {
                return Err(FormatError::InvalidHeader(format!(
                    "sidecar tensor '{name}' shard_index {shard_index} >= shard_count {shard_count}"
                )));
            }
            tensors.push(SidecarTensorEntry {
                name,
                kind,
                ggml_type,
                quant,
                dims,
                file_offset,
                payload_bytes,
                padded_bytes,
                crc32c,
                shard_index,
            });
        }

        // Verify non-overlapping layout.
        let mut sorted: Vec<&SidecarTensorEntry> = tensors.iter().collect();
        sorted.sort_by_key(|t| t.file_offset);
        let mut prev_end = 0u64;
        for t in sorted {
            if t.file_offset < prev_end {
                return Err(FormatError::InvalidHeader(format!(
                    "sidecar tensor '{}' overlaps previous region ({} < {prev_end})",
                    t.name, t.file_offset
                )));
            }
            prev_end = t.file_offset + t.padded_bytes;
        }

        Ok(Self {
            schema,
            schema_version,
            model_name,
            source_gguf_version,
            shard_count,
            alignment,
            data_file,
            total_data_bytes,
            tensor_count,
            tensors,
        })
    }
}

/// Companion data file path derived from a manifest path (e.g., `foo.sidecar.json` -> `foo.sidecar.bin`).
pub fn sidecar_data_path_for_manifest(manifest_path: &Path) -> PathBuf {
    let file_name = manifest_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model.sidecar.json".to_string());
    let bin_name = if let Some(stem) = file_name.strip_suffix(".json") {
        format!("{stem}.bin")
    } else {
        format!("{file_name}.bin")
    };
    manifest_path
        .parent()
        .map(|p| p.join(&bin_name))
        .unwrap_or_else(|| PathBuf::from(bin_name))
}

/// Streaming writer for a 4096-byte aligned sidecar `.bin` blob and `.json` manifest.
pub struct SidecarWriter {
    manifest_path: PathBuf,
    data_file_name: String,
    data_file: File,
    model_name: String,
    source_gguf_version: u32,
    shard_count: u32,
    alignment: u64,
    cursor: u64,
    zero_pad_buf: Vec<u8>,
    tensors: Vec<SidecarTensorEntry>,
}

impl SidecarWriter {
    pub fn create<P: AsRef<Path>>(
        manifest_path: P,
        model_name: impl Into<String>,
        source_gguf_version: u32,
        shard_count: u32,
        alignment: u64,
    ) -> Result<Self, FormatError> {
        if alignment == 0 || !alignment.is_power_of_two() || alignment < DEFAULT_ALIGNMENT {
            return Err(FormatError::AlignmentError(format!(
                "sidecar alignment must be a power of two >= {DEFAULT_ALIGNMENT}, got {alignment}"
            )));
        }
        if shard_count == 0 {
            return Err(FormatError::InvalidHeader(
                "sidecar shard_count must be >= 1".into(),
            ));
        }
        let manifest_path = manifest_path.as_ref().to_path_buf();
        let data_path = sidecar_data_path_for_manifest(&manifest_path);
        let data_file_name = data_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .ok_or_else(|| FormatError::InvalidHeader("invalid sidecar data file name".into()))?;
        validate_safe_data_file_name(&data_file_name)?;

        let data_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&data_path)?;

        Ok(Self {
            manifest_path,
            data_file_name,
            data_file,
            model_name: model_name.into(),
            source_gguf_version,
            shard_count,
            alignment,
            cursor: 0,
            zero_pad_buf: vec![0u8; (alignment as usize).min(ZERO_PAD_CAP)],
            tensors: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_tensor(
        &mut self,
        name: impl Into<String>,
        kind: SidecarTensorKind,
        ggml_type: u32,
        quant: QuantType,
        dims: Vec<u64>,
        shard_index: u32,
        payload: &[u8],
    ) -> Result<SidecarTensorEntry, FormatError> {
        let name = name.into();
        if !is_aligned(self.cursor, self.alignment) {
            return Err(FormatError::AlignmentError(format!(
                "sidecar cursor {} not aligned to {}",
                self.cursor, self.alignment
            )));
        }
        let payload_bytes = payload.len() as u64;
        let padded_bytes = align_up(payload_bytes, self.alignment);
        let pad_len = (padded_bytes - payload_bytes) as usize;
        let crc = crc32c(payload);

        self.data_file.write_all(payload)?;
        let mut remaining = pad_len;
        while remaining > 0 {
            let chunk = remaining.min(self.zero_pad_buf.len());
            self.data_file.write_all(&self.zero_pad_buf[..chunk])?;
            remaining -= chunk;
        }

        let entry = SidecarTensorEntry {
            name,
            kind,
            ggml_type,
            quant,
            dims,
            file_offset: self.cursor,
            payload_bytes,
            padded_bytes,
            crc32c: crc,
            shard_index,
        };
        self.cursor += padded_bytes;
        self.tensors.push(entry.clone());
        Ok(entry)
    }

    pub fn finish(mut self) -> Result<SidecarManifest, FormatError> {
        let total_data_bytes = align_up(self.cursor, self.alignment);
        if total_data_bytes > self.cursor {
            self.data_file.set_len(total_data_bytes)?;
        }
        self.data_file.flush()?;
        self.data_file.sync_all()?;

        let manifest = SidecarManifest {
            schema: SIDECAR_SCHEMA.to_string(),
            schema_version: SIDECAR_SCHEMA_VERSION,
            model_name: self.model_name,
            source_gguf_version: self.source_gguf_version,
            shard_count: self.shard_count,
            alignment: self.alignment,
            data_file: self.data_file_name,
            total_data_bytes,
            tensor_count: self.tensors.len() as u64,
            tensors: self.tensors,
        };
        let json = manifest.to_json();
        std::fs::write(&self.manifest_path, json.as_bytes())?;
        Ok(manifest)
    }
}

/// Reader and verifier for an exported `.emoe` dense/shared/attention sidecar.
pub struct SidecarReader {
    manifest_path: PathBuf,
    data_path: PathBuf,
    file: File,
    manifest: SidecarManifest,
    index: HashMap<String, usize>,
}

impl SidecarReader {
    pub fn open<P: AsRef<Path>>(manifest_path: P) -> Result<Self, FormatError> {
        let manifest_path = manifest_path.as_ref().to_path_buf();
        let raw = std::fs::read_to_string(&manifest_path)?;
        let manifest = SidecarManifest::from_json(&raw)?;
        let data_path = manifest_path
            .parent()
            .map(|p| p.join(&manifest.data_file))
            .unwrap_or_else(|| PathBuf::from(&manifest.data_file));
        let file = File::open(&data_path)?;
        let actual_len = file.metadata()?.len();
        if actual_len != manifest.total_data_bytes {
            return Err(FormatError::InvalidHeader(format!(
                "sidecar data file size mismatch: on-disk {actual_len} != manifest {}",
                manifest.total_data_bytes
            )));
        }
        let mut index = HashMap::with_capacity(manifest.tensors.len());
        for (i, t) in manifest.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            manifest_path,
            data_path,
            file,
            manifest,
            index,
        })
    }

    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    pub fn data_path(&self) -> &Path {
        &self.data_path
    }

    pub fn manifest(&self) -> &SidecarManifest {
        &self.manifest
    }

    pub fn tensor(&self, name: &str) -> Option<&SidecarTensorEntry> {
        self.index.get(name).map(|&i| &self.manifest.tensors[i])
    }

    pub fn tensors_by_kind(&self, kind: SidecarTensorKind) -> Vec<&SidecarTensorEntry> {
        self.manifest
            .tensors
            .iter()
            .filter(|t| t.kind == kind)
            .collect()
    }

    /// Read a sidecar tensor's payload (or full aligned bytes if `buf` is at least `padded_bytes`)
    /// and verify its payload CRC32C checksum. Returns payload byte count.
    pub fn read_tensor_into(&self, name: &str, buf: &mut [u8]) -> Result<usize, FormatError> {
        let entry = self
            .tensor(name)
            .ok_or_else(|| FormatError::InvalidHeader(format!("missing sidecar tensor '{name}'")))?;
        let plen = entry.payload_bytes as usize;
        if buf.len() < plen {
            return Err(FormatError::InvalidHeader(format!(
                "buffer too small for sidecar tensor '{name}': {} < {plen}",
                buf.len()
            )));
        }
        let read_len = if buf.len() as u64 >= entry.padded_bytes {
            entry.padded_bytes as usize
        } else {
            plen
        };
        read_exact_at(&self.file, entry.file_offset, &mut buf[..read_len])?;
        let actual = crc32c(&buf[..plen]);
        if actual != entry.crc32c {
            return Err(FormatError::ChecksumMismatch {
                context: format!("sidecar tensor '{name}'"),
                expected: entry.crc32c,
                actual,
            });
        }
        Ok(plen)
    }

    /// Verify every tensor's CRC32C checksum inside the companion data file.
    pub fn verify_all(&self) -> Result<usize, FormatError> {
        let mut buf = Vec::new();
        for t in &self.manifest.tensors {
            let need = t.padded_bytes as usize;
            if buf.len() < need {
                buf.resize(need, 0);
            }
            let _ = self.read_tensor_into(&t.name, &mut buf[..need])?;
        }
        Ok(self.manifest.tensors.len())
    }
}

fn validate_safe_data_file_name(name: &str) -> Result<(), FormatError> {
    if name.is_empty() {
        return Err(FormatError::InvalidHeader(
            "sidecar data_file must not be empty".into(),
        ));
    }
    let p = Path::new(name);
    let mut comps = p.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(FormatError::InvalidHeader(format!(
            "sidecar data_file '{name}' must be a single relative file name"
        ))),
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), FormatError> {
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(FormatError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during sidecar pread",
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

// --- Zero-dependency JSON writer/parser helpers ---

fn escape_json(dst: &mut String, s: &str) {
    dst.push('"');
    for ch in s.chars() {
        match ch {
            '"' => dst.push_str("\\\""),
            '\\' => dst.push_str("\\\\"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            '\t' => dst.push_str("\\t"),
            c if (c as u32) < 0x20 => dst.push_str(&format!("\\u{:04x}", c as u32)),
            c => dst.push(c),
        }
    }
    dst.push('"');
}

fn push_kv_str(dst: &mut String, indent: usize, key: &str, val: &str, comma: bool) {
    for _ in 0..indent {
        dst.push(' ');
    }
    escape_json(dst, key);
    dst.push_str(": ");
    escape_json(dst, val);
    if comma {
        dst.push(',');
    }
    dst.push('\n');
}

fn push_kv_u64(dst: &mut String, indent: usize, key: &str, val: u64, comma: bool) {
    for _ in 0..indent {
        dst.push(' ');
    }
    escape_json(dst, key);
    dst.push_str(": ");
    dst.push_str(&val.to_string());
    if comma {
        dst.push(',');
    }
    dst.push('\n');
}

#[derive(Debug, Clone)]
enum JsonVal {
    Obj(HashMap<String, JsonVal>),
    Arr(Vec<JsonVal>),
    Str(String),
    Num(u64),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn parse(mut self) -> Result<JsonVal, FormatError> {
        let v = self.parse_val()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.err("trailing characters after JSON document"));
        }
        Ok(v)
    }

    fn parse_val(&mut self) -> Result<JsonVal, FormatError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => Ok(JsonVal::Str(self.parse_str()?)),
            Some(b'0'..=b'9') => Ok(JsonVal::Num(self.parse_u64()?)),
            Some(other) => Err(self.err(&format!("unexpected byte '{}'", other as char))),
            None => Err(self.err("unexpected EOF")),
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, FormatError> {
        self.expect(b'{')?;
        let mut map = HashMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_val()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, FormatError> {
        self.expect(b'[')?;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_str(&mut self) -> Result<String, FormatError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.next_byte() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .next_byte()
                        .ok_or_else(|| self.err("unterminated escape"))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| self.err("short \\u escape"))?;
                            let hs = std::str::from_utf8(hex)
                                .map_err(|_| self.err("invalid \\u escape"))?;
                            let cp = u32::from_str_radix(hs, 16)
                                .map_err(|_| self.err("invalid \\u hex"))?;
                            let ch =
                                char::from_u32(cp).ok_or_else(|| self.err("bad unicode scalar"))?;
                            out.push(ch);
                            self.pos += 4;
                        }
                        other => return Err(self.err(&format!("invalid escape \\{}", other as char))),
                    }
                }
                c => {
                    // Preserve multi-byte UTF-8 sequences cleanly.
                    let start = self.pos - 1;
                    if c.is_ascii() {
                        out.push(c as char);
                    } else {
                        let width = if c & 0xE0 == 0xC0 {
                            2
                        } else if c & 0xF0 == 0xE0 {
                            3
                        } else if c & 0xF8 == 0xF0 {
                            4
                        } else {
                            return Err(self.err("invalid UTF-8 byte in JSON string"));
                        };
                        let end = start + width;
                        let slice = self
                            .bytes
                            .get(start..end)
                            .ok_or_else(|| self.err("truncated UTF-8 in JSON string"))?;
                        let s = std::str::from_utf8(slice)
                            .map_err(|_| self.err("invalid UTF-8 in JSON string"))?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_u64(&mut self) -> Result<u64, FormatError> {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid number"))?;
        s.parse::<u64>()
            .map_err(|_| self.err(&format!("invalid integer '{s}'")))
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn expect(&mut self, ch: u8) -> Result<(), FormatError> {
        match self.next_byte() {
            Some(b) if b == ch => Ok(()),
            _ => Err(self.err(&format!("expected '{}'", ch as char))),
        }
    }

    fn err(&self, msg: &str) -> FormatError {
        FormatError::InvalidHeader(format!("sidecar JSON parse error at {}: {msg}", self.pos))
    }
}

fn as_obj<'a>(v: &'a JsonVal, ctx: &str) -> Result<&'a HashMap<String, JsonVal>, FormatError> {
    match v {
        JsonVal::Obj(m) => Ok(m),
        _ => Err(FormatError::InvalidHeader(format!("{ctx} must be a JSON object"))),
    }
}

fn req_str(obj: &HashMap<String, JsonVal>, key: &str) -> Result<String, FormatError> {
    match obj.get(key) {
        Some(JsonVal::Str(s)) => Ok(s.clone()),
        _ => Err(FormatError::InvalidHeader(format!(
            "sidecar manifest missing string field '{key}'"
        ))),
    }
}

fn req_u64(obj: &HashMap<String, JsonVal>, key: &str) -> Result<u64, FormatError> {
    match obj.get(key) {
        Some(JsonVal::Num(n)) => Ok(*n),
        _ => Err(FormatError::InvalidHeader(format!(
            "sidecar manifest missing integer field '{key}'"
        ))),
    }
}

fn req_u32(obj: &HashMap<String, JsonVal>, key: &str) -> Result<u32, FormatError> {
    let v = req_u64(obj, key)?;
    u32::try_from(v)
        .map_err(|_| FormatError::InvalidHeader(format!("sidecar field '{key}' overflows u32: {v}")))
}
