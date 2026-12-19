//! Minimal GGUF v2/v3 header + tensor-info reader and expert-major `.emoe` repacker.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::header::{EmoeHeader, EmoeHeaderConfig, QuantType, DEFAULT_ALIGNMENT};
use crate::slab::align_up;
use crate::writer::EmoeWriter;
use crate::FormatError;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Parsed GGUF tensor descriptor.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn element_count(&self) -> u64 {
        self.dims.iter().copied().product::<u64>()
    }

    pub fn quant_type(&self) -> Result<QuantType, FormatError> {
        ggml_type_to_quant(self.ggml_type)
    }

    pub fn byte_size(&self) -> Result<u64, FormatError> {
        let qt = self.quant_type()?;
        let elems = self.element_count();
        let bs = u64::from(qt.block_size());
        if elems % bs != 0 {
            return Err(FormatError::InvalidHeader(format!(
                "tensor '{}' elements {elems} not divisible by block_size {bs}",
                self.name
            )));
        }
        Ok((elems / bs) * qt.bytes_per_block() as u64)
    }
}

/// Metadata summary extracted from a GGUF v2/v3 file.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: HashMap<String, String>,
    pub metadata_u32: HashMap<String, u32>,
    pub tensors: Vec<GgufTensorInfo>,
}

/// Map GGML type IDs used by llama.cpp into `.emoe` [`QuantType`].
pub fn ggml_type_to_quant(ggml_type: u32) -> Result<QuantType, FormatError> {
    match ggml_type {
        0 => Ok(QuantType::F32),
        1 => Ok(QuantType::F16),
        2 => Ok(QuantType::Q4_0),
        8 => Ok(QuantType::Q8_0),
        10 => Ok(QuantType::Q2K),
        12 => Ok(QuantType::Q4K),
        16 => Ok(QuantType::Iq2Xxs),
        30 => Ok(QuantType::Bf16),
        other => Err(FormatError::InvalidHeader(format!(
            "unsupported GGML type id {other}"
        ))),
    }
}

/// Inverse mapping for synthetic GGUF fixture generation.
pub fn quant_to_ggml_type(qt: QuantType) -> u32 {
    match qt {
        QuantType::F32 => 0,
        QuantType::F16 => 1,
        QuantType::Q4_0 => 2,
        QuantType::Q8_0 => 8,
        QuantType::Q2K => 10,
        QuantType::Q4K => 12,
        QuantType::Iq2Xxs => 16,
        QuantType::Bf16 => 30,
    }
}

impl GgufFile {
    pub fn open_header<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(FormatError::InvalidHeader(format!(
                "invalid GGUF magic: {magic:02x?}"
            )));
        }
        let version = read_u32(&mut f)?;
        if version != 2 && version != 3 {
            return Err(FormatError::InvalidHeader(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = read_u64(&mut f)?;
        let kv_count = read_u64(&mut f)?;

        let mut metadata = HashMap::new();
        let mut metadata_u32 = HashMap::new();
        for _ in 0..kv_count {
            let key = read_gguf_string(&mut f)?;
            let val_type = read_u32(&mut f)?;
            match val_type {
                8 => {
                    let s = read_gguf_string(&mut f)?;
                    metadata.insert(key, s);
                }
                4 => {
                    let v = read_u32(&mut f)?;
                    metadata_u32.insert(key, v);
                }
                5 => {
                    let v = read_u32(&mut f)? as i32;
                    if v >= 0 {
                        metadata_u32.insert(key, v as u32);
                    }
                }
                10 => {
                    let v = read_u64(&mut f)?;
                    if let Ok(v32) = u32::try_from(v) {
                        metadata_u32.insert(key, v32);
                    }
                }
                other => {
                    skip_gguf_value(&mut f, other)?;
                }
            }
        }

        let alignment = metadata_u32
            .get("general.alignment")
            .copied()
            .map(u64::from)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_gguf_string(&mut f)?;
            let n_dims = read_u32(&mut f)?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut f)?);
            }
            let ggml_type = read_u32(&mut f)?;
            let offset = read_u64(&mut f)?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let pos = f.stream_position()?;
        let data_offset = align_up(pos, alignment);
        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            metadata_u32,
            tensors,
        })
    }
}

/// Options controlling GGUF -> `.emoe` expert-major repacking.
#[derive(Debug, Clone)]
pub struct RepackOptions {
    pub alignment: u64,
    pub enable_slab_crc32c: bool,
    pub enable_file_sha256: bool,
}

impl Default for RepackOptions {
    fn default() -> Self {
        Self {
            alignment: DEFAULT_ALIGNMENT,
            enable_slab_crc32c: true,
            enable_file_sha256: true,
        }
    }
}

/// Repack a GGUF v2/v3 file containing either stacked 3D `blk.{l}.ffn_{gate,up,down}_exps`
/// or per-expert `blk.{l}.ffn_{gate,up,down}.{e}.weight` tensors into `.emoe` format.
pub fn repack_gguf_to_emoe<P: AsRef<Path>, Q: AsRef<Path>>(
    gguf_path: P,
    emoe_path: Q,
    opts: &RepackOptions,
) -> Result<EmoeHeader, FormatError> {
    let gguf = GgufFile::open_header(&gguf_path)?;
    let mut src = File::open(&gguf_path)?;

    // Collect either stacked tensors: (layer) -> Vec<GgufTensorInfo>
    // or per-expert tensors: (layer, expert) -> Vec<GgufTensorInfo>
    let mut stacked: BTreeMap<u32, Vec<&GgufTensorInfo>> = BTreeMap::new();
    let mut per_expert: BTreeMap<(u32, u32), Vec<&GgufTensorInfo>> = BTreeMap::new();
    let mut max_layer = 0u32;
    let mut max_expert = 0u32;
    let mut first_quant = QuantType::Q4_0;
    let mut found_quant = false;

    for t in &gguf.tensors {
        if let Some(layer) = parse_stacked_expert_tensor(&t.name) {
            if !found_quant {
                first_quant = t.quant_type()?;
                found_quant = true;
            }
            max_layer = max_layer.max(layer + 1);
            if let Some(&exp_dim) = t.dims.last() {
                max_expert = max_expert.max(exp_dim as u32);
            }
            stacked.entry(layer).or_default().push(t);
        } else if let Some((layer, expert)) = parse_single_expert_tensor(&t.name) {
            if !found_quant {
                first_quant = t.quant_type()?;
                found_quant = true;
            }
            max_layer = max_layer.max(layer + 1);
            max_expert = max_expert.max(expert + 1);
            per_expert.entry((layer, expert)).or_default().push(t);
        }
    }

    if stacked.is_empty() && per_expert.is_empty() {
        return Err(FormatError::InvalidHeader(
            "no MoE expert tensors (blk.*.ffn_*_exps or blk.*.ffn_*.*.weight) found in GGUF".into(),
        ));
    }

    let arch = gguf
        .metadata
        .get("general.architecture")
        .cloned()
        .unwrap_or_else(|| "moe".to_string());
    let model_name = gguf
        .metadata
        .get("general.name")
        .cloned()
        .unwrap_or_else(|| "gguf-repacked".to_string());

    let num_layers = gguf
        .metadata_u32
        .get(&format!("{arch}.block_count"))
        .copied()
        .unwrap_or(max_layer)
        .max(max_layer);
    let num_experts = gguf
        .metadata_u32
        .get(&format!("{arch}.expert_count"))
        .copied()
        .unwrap_or(max_expert)
        .max(max_expert);
    let top_k = gguf
        .metadata_u32
        .get(&format!("{arch}.expert_used_count"))
        .copied()
        .unwrap_or(2)
        .min(num_experts.max(1));
    let hidden_dim = gguf
        .metadata_u32
        .get(&format!("{arch}.embedding_length"))
        .copied()
        .unwrap_or(64);
    let intermediate_dim = gguf
        .metadata_u32
        .get(&format!("{arch}.feed_forward_length"))
        .copied()
        .unwrap_or(128);

    let slab_count = if !per_expert.is_empty() {
        per_expert.len() as u64
    } else {
        u64::from(num_layers) * u64::from(num_experts)
    };

    let mut cfg = EmoeHeaderConfig::new(
        model_name,
        num_layers,
        num_experts,
        top_k,
        hidden_dim,
        intermediate_dim,
        first_quant,
    );
    cfg.source_desc = format!("gguf-v{}", gguf.version);
    cfg.alignment = opts.alignment;
    cfg.enable_slab_crc32c = opts.enable_slab_crc32c;
    cfg.enable_file_sha256 = opts.enable_file_sha256;
    cfg.max_slabs = Some(slab_count);

    let mut writer = EmoeWriter::create(emoe_path, cfg)?;

    if !stacked.is_empty() {
        for (layer, tensors) in stacked {
            let n_exp = tensors
                .iter()
                .filter_map(|t| t.dims.last().copied())
                .min()
                .unwrap_or(u64::from(num_experts)) as u32;
            let qt = tensors[0].quant_type()?;
            for expert in 0..n_exp {
                let mut slab_payload = Vec::new();
                for t in &tensors {
                    let total_bytes = t.byte_size()?;
                    let slice_bytes = total_bytes / u64::from(n_exp);
                    let start = gguf.data_offset + t.offset + u64::from(expert) * slice_bytes;
                    let mut part = vec![0u8; slice_bytes as usize];
                    src.seek(SeekFrom::Start(start))?;
                    src.read_exact(&mut part)?;
                    slab_payload.extend_from_slice(&part);
                }
                writer.write_slab(layer, expert, qt as u32, 0x07, &slab_payload)?;
            }
        }
    } else {
        for ((layer, expert), tensors) in per_expert {
            let qt = tensors[0].quant_type()?;
            let mut slab_payload = Vec::new();
            for t in tensors {
                let bytes = t.byte_size()?;
                let start = gguf.data_offset + t.offset;
                let mut part = vec![0u8; bytes as usize];
                src.seek(SeekFrom::Start(start))?;
                src.read_exact(&mut part)?;
                slab_payload.extend_from_slice(&part);
            }
            writer.write_slab(layer, expert, qt as u32, 0x07, &slab_payload)?;
        }
    }

    writer.finish()
}

/// Specification for writing a tiny synthetic GGUF v3 archive.
#[derive(Debug, Clone)]
pub struct SyntheticGgufSpec<'a> {
    pub model_name: &'a str,
    pub num_layers: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub quant: QuantType,
}

/// Write a tiny valid GGUF v3 file with stacked `blk.{l}.ffn_{gate,up,down}_exps` tensors.
/// Used by unit tests and CLI smoke workflows.
pub fn write_synthetic_gguf<P: AsRef<Path>>(
    path: P,
    spec: &SyntheticGgufSpec<'_>,
) -> Result<(), FormatError> {
    let model_name = spec.model_name;
    let num_layers = spec.num_layers;
    let num_experts = spec.num_experts;
    let top_k = spec.top_k;
    let hidden_dim = spec.hidden_dim;
    let intermediate_dim = spec.intermediate_dim;
    let quant = spec.quant;
    let mut f = File::create(path)?;
    let ggml_type = quant_to_ggml_type(quant);
    let tensor_names = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];
    let tensor_count = u64::from(num_layers) * tensor_names.len() as u64;
    let kv_count = 7u64;

    f.write_all(GGUF_MAGIC)?;
    f.write_all(&3u32.to_le_bytes())?; // GGUF v3
    f.write_all(&tensor_count.to_le_bytes())?;
    f.write_all(&kv_count.to_le_bytes())?;

    write_kv_str(&mut f, "general.architecture", "emoe_test")?;
    write_kv_str(&mut f, "general.name", model_name)?;
    write_kv_u32(&mut f, "emoe_test.block_count", num_layers)?;
    write_kv_u32(&mut f, "emoe_test.expert_count", num_experts)?;
    write_kv_u32(&mut f, "emoe_test.expert_used_count", top_k)?;
    write_kv_u32(&mut f, "emoe_test.embedding_length", hidden_dim)?;
    write_kv_u32(&mut f, "emoe_test.feed_forward_length", intermediate_dim)?;

    let mut cur_off = 0u64;
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(tensor_count as usize);
    for layer in 0..num_layers {
        for (idx, suffix) in tensor_names.iter().enumerate() {
            let name = format!("blk.{layer}.{suffix}");
            let (d0, d1) = if idx == 2 {
                (u64::from(intermediate_dim), u64::from(hidden_dim))
            } else {
                (u64::from(hidden_dim), u64::from(intermediate_dim))
            };
            let dims = [d0, d1, u64::from(num_experts)];
            let elems = d0 * d1 * u64::from(num_experts);
            let bs = u64::from(quant.block_size());
            let bytes = (elems / bs) * quant.bytes_per_block() as u64;

            write_gguf_string(&mut f, &name)?;
            f.write_all(&(dims.len() as u32).to_le_bytes())?;
            for d in dims {
                f.write_all(&d.to_le_bytes())?;
            }
            f.write_all(&ggml_type.to_le_bytes())?;
            f.write_all(&cur_off.to_le_bytes())?;

            let mut data = vec![0u8; bytes as usize];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((layer as usize * 31 + idx * 17 + i) & 0xFF) as u8;
            }
            payloads.push(data);
            cur_off += bytes;
        }
    }

    let pos = f.stream_position()?;
    let data_start = align_up(pos, GGUF_DEFAULT_ALIGNMENT);
    if data_start > pos {
        f.write_all(&vec![0u8; (data_start - pos) as usize])?;
    }
    for p in payloads {
        f.write_all(&p)?;
    }
    f.flush()?;
    Ok(())
}

fn parse_stacked_expert_tensor(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    if matches!(
        tail,
        "ffn_gate_exps"
            | "ffn_up_exps"
            | "ffn_down_exps"
            | "ffn_gate_exps.weight"
            | "ffn_up_exps.weight"
            | "ffn_down_exps.weight"
    ) {
        layer_str.parse::<u32>().ok()
    } else {
        None
    }
}

fn parse_single_expert_tensor(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix("blk.")?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() >= 4 && matches!(parts[1], "ffn_gate" | "ffn_up" | "ffn_down") {
        let layer = parts[0].parse::<u32>().ok()?;
        let expert = parts[2].parse::<u32>().ok()?;
        Some((layer, expert))
    } else {
        None
    }
}

fn read_u32(f: &mut File) -> Result<u32, FormatError> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(f: &mut File) -> Result<u64, FormatError> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(f: &mut File) -> Result<String, FormatError> {
    let len = read_u64(f)? as usize;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| FormatError::InvalidHeader(format!("non-utf8 GGUF str: {e}")))
}

fn skip_gguf_value(f: &mut File, val_type: u32) -> Result<(), FormatError> {
    let skip_bytes: i64 = match val_type {
        0 | 1 | 7 => 1, // u8, i8, bool
        2 | 3 => 2,     // u16, i16
        4..=6 => 4,     // u32, i32, f32
        10..=12 => 8,   // u64, i64, f64
        8 => {
            let len = read_u64(f)?;
            len as i64
        }
        9 => {
            let elem_type = read_u32(f)?;
            let count = read_u64(f)?;
            for _ in 0..count {
                skip_gguf_value(f, elem_type)?;
            }
            return Ok(());
        }
        other => {
            return Err(FormatError::InvalidHeader(format!(
                "unknown GGUF metadata value type {other}"
            )));
        }
    };
    f.seek(SeekFrom::Current(skip_bytes))?;
    Ok(())
}

fn write_gguf_string(f: &mut File, s: &str) -> Result<(), FormatError> {
    f.write_all(&(s.len() as u64).to_le_bytes())?;
    f.write_all(s.as_bytes())?;
    Ok(())
}

fn write_kv_str(f: &mut File, key: &str, val: &str) -> Result<(), FormatError> {
    write_gguf_string(f, key)?;
    f.write_all(&8u32.to_le_bytes())?;
    write_gguf_string(f, val)?;
    Ok(())
}

fn write_kv_u32(f: &mut File, key: &str, val: u32) -> Result<(), FormatError> {
    write_gguf_string(f, key)?;
    f.write_all(&4u32.to_le_bytes())?;
    f.write_all(&val.to_le_bytes())?;
    Ok(())
}
