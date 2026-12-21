//! GGUF v2/v3 single- and multi-shard reader, quant mapper, expert-major `.emoe` repacker,
//! and dense/shared/attention tensor sidecar exporter.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::header::{EmoeHeader, EmoeHeaderConfig, QuantType, DEFAULT_ALIGNMENT};
use crate::sidecar::{classify_sidecar_tensor, SidecarManifest, SidecarWriter};
use crate::slab::{
    align_up, encode_slab_role_quants, SLAB_FLAG_DOWN, SLAB_FLAG_GATE, SLAB_FLAG_MIXED_QUANT,
    SLAB_FLAG_UP,
};
use crate::writer::EmoeWriter;
use crate::FormatError;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

const ROLE_GATE: u8 = 0;
const ROLE_UP: u8 = 1;
const ROLE_DOWN: u8 = 2;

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
        let blocks = elems / bs;
        blocks
            .checked_mul(qt.bytes_per_block() as u64)
            .ok_or_else(|| {
                FormatError::InvalidHeader(format!("tensor '{}' byte size overflow", self.name))
            })
    }
}

/// Metadata summary extracted from a single GGUF v2/v3 file.
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: HashMap<String, String>,
    pub metadata_u32: HashMap<String, u32>,
    pub tensors: Vec<GgufTensorInfo>,
}

/// One shard within a discovered GGUF single- or multi-shard set.
#[derive(Debug, Clone)]
pub struct GgufShard {
    pub index: usize,
    pub path: PathBuf,
    pub file_len: u64,
    pub header: GgufFile,
}

/// Tensor descriptor tagged with the index of the shard owning its payload bytes.
#[derive(Debug, Clone)]
pub struct ShardedTensorInfo {
    pub shard_index: usize,
    pub tensor: GgufTensorInfo,
}

/// Validated single- or multi-shard GGUF archive view.
#[derive(Debug, Clone)]
pub struct GgufShardSet {
    pub version: u32,
    pub shards: Vec<GgufShard>,
    pub metadata: HashMap<String, String>,
    pub metadata_u32: HashMap<String, u32>,
    pub tensors: Vec<ShardedTensorInfo>,
}

/// Map GGML type IDs used by llama.cpp into `.emoe` [`QuantType`].
///
/// Verified against `ggml.h` (`enum ggml_type`):
/// - `0` = `F32`, `1` = `F16`, `2` = `Q4_0`, `8` = `Q8_0`
/// - `10` = `Q2_K`, `12` = `Q4_K`, `13` = `Q5_K`, `14` = `Q6_K`
/// - `16` = `IQ2_XXS`, `17` = `IQ2_XS`, `18` = `IQ3_XXS`, `23` = `IQ4_XS`
/// - `30` = `BF16`
pub fn ggml_type_to_quant(ggml_type: u32) -> Result<QuantType, FormatError> {
    match ggml_type {
        0 => Ok(QuantType::F32),
        1 => Ok(QuantType::F16),
        2 => Ok(QuantType::Q4_0),
        8 => Ok(QuantType::Q8_0),
        10 => Ok(QuantType::Q2K),
        12 => Ok(QuantType::Q4K),
        13 => Ok(QuantType::Q5K),
        14 => Ok(QuantType::Q6K),
        16 => Ok(QuantType::Iq2Xxs),
        17 => Ok(QuantType::Iq2Xs),
        18 => Ok(QuantType::Iq3Xxs),
        23 => Ok(QuantType::Iq4Xs),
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
        QuantType::Q5K => 13,
        QuantType::Q6K => 14,
        QuantType::Iq2Xxs => 16,
        QuantType::Iq2Xs => 17,
        QuantType::Iq3Xxs => 18,
        QuantType::Iq4Xs => 23,
        QuantType::Bf16 => 30,
    }
}

/// Discover all shards belonging to a GGUF file path.
///
/// - If `path` matches `*-<idx>-of-<total>.gguf` (e.g. `model-00001-of-00004.gguf`),
///   validates `total >= 1`, `1 <= idx <= total`, equal digit widths, and that every
///   shard `1..=total` exists in the same directory, returning them in ascending order.
/// - Otherwise returns `vec![path.as_ref().to_path_buf()]` for a single-file GGUF.
pub fn discover_gguf_shards<P: AsRef<Path>>(path: P) -> Result<Vec<PathBuf>, FormatError> {
    let p = path.as_ref();
    let Some(file_name) = p.file_name().and_then(|n| n.to_str()) else {
        return Ok(vec![p.to_path_buf()]);
    };
    let Some((prefix, idx_str, total_str)) = parse_shard_filename(file_name) else {
        return Ok(vec![p.to_path_buf()]);
    };

    if idx_str.len() != total_str.len() {
        return Err(FormatError::InvalidHeader(format!(
            "GGUF shard '{file_name}' has mismatched index/total digit widths ('{idx_str}' vs '{total_str}')"
        )));
    }
    let idx: u32 = idx_str.parse().map_err(|_| {
        FormatError::InvalidHeader(format!("invalid GGUF shard index in '{file_name}'"))
    })?;
    let total: u32 = total_str.parse().map_err(|_| {
        FormatError::InvalidHeader(format!("invalid GGUF shard count in '{file_name}'"))
    })?;
    if total == 0 {
        return Err(FormatError::InvalidHeader(format!(
            "GGUF shard '{file_name}' declares total shard count 0"
        )));
    }
    if idx == 0 || idx > total {
        return Err(FormatError::InvalidHeader(format!(
            "GGUF shard '{file_name}' index {idx} out of bounds for total {total}"
        )));
    }

    let width = total_str.len();
    let parent = p.parent().unwrap_or_else(|| Path::new(""));
    let mut paths = Vec::with_capacity(total as usize);
    for i in 1..=total {
        let shard_name = format!("{prefix}-{i:0width$}-of-{total:0width$}.gguf");
        let shard_path = if parent.as_os_str().is_empty() {
            PathBuf::from(shard_name)
        } else {
            parent.join(shard_name)
        };
        if !shard_path.is_file() {
            return Err(FormatError::InvalidHeader(format!(
                "missing GGUF shard {i}/{total}: {}",
                shard_path.display()
            )));
        }
        paths.push(shard_path);
    }
    Ok(paths)
}

fn parse_shard_filename(name: &str) -> Option<(&str, &str, &str)> {
    let stem = name.strip_suffix(".gguf")?;
    let (before_total, total_str) = stem.rsplit_once("-of-")?;
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_str) = before_total.rsplit_once('-')?;
    if prefix.is_empty() || idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((prefix, idx_str, total_str))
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
                2 => {
                    let mut b = [0u8; 2];
                    f.read_exact(&mut b)?;
                    metadata_u32.insert(key, u32::from(u16::from_le_bytes(b)));
                }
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

impl GgufShardSet {
    /// Discover and open a single- or multi-shard GGUF archive, validating shard indices,
    /// `split.no`/`split.count` metadata (when present), duplicate tensor names, and file bounds.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, FormatError> {
        let paths = discover_gguf_shards(path)?;
        let expected_shards = paths.len();
        let mut shards = Vec::with_capacity(expected_shards);
        let mut metadata = HashMap::new();
        let mut metadata_u32 = HashMap::new();
        let mut tensors = Vec::new();
        let mut seen_names = HashSet::new();
        let mut version = 0u32;

        for (shard_idx, shard_path) in paths.into_iter().enumerate() {
            let file_len = std::fs::metadata(&shard_path)?.len();
            let header = GgufFile::open_header(&shard_path)?;
            if shard_idx == 0 {
                version = header.version;
            } else if header.version != version {
                return Err(FormatError::InvalidHeader(format!(
                    "GGUF shard version mismatch in {}: {} != {}",
                    shard_path.display(),
                    header.version,
                    version
                )));
            }
            if header.data_offset > file_len {
                return Err(FormatError::InvalidHeader(format!(
                    "GGUF shard {} data_offset {} exceeds file size {file_len}",
                    shard_path.display(),
                    header.data_offset
                )));
            }
            if let Some(&split_count) = header.metadata_u32.get("split.count") {
                if split_count as usize != expected_shards {
                    return Err(FormatError::InvalidHeader(format!(
                        "GGUF shard {} split.count {split_count} != discovered shards {expected_shards}",
                        shard_path.display()
                    )));
                }
            }
            if let Some(&split_no) = header.metadata_u32.get("split.no") {
                if split_no as usize != shard_idx {
                    return Err(FormatError::InvalidHeader(format!(
                        "GGUF shard {} split.no {split_no} != expected index {shard_idx}",
                        shard_path.display()
                    )));
                }
            }

            // Shard 0 metadata takes precedence over later shards.
            for (k, v) in &header.metadata {
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
            for (k, v) in &header.metadata_u32 {
                metadata_u32.entry(k.clone()).or_insert(*v);
            }

            for t in &header.tensors {
                if !seen_names.insert(t.name.clone()) {
                    return Err(FormatError::InvalidHeader(format!(
                        "duplicate tensor '{}' across GGUF shards",
                        t.name
                    )));
                }
                let start = header.data_offset.checked_add(t.offset).ok_or_else(|| {
                    FormatError::InvalidHeader(format!(
                        "tensor '{}' offset overflow in shard {}",
                        t.name, shard_idx
                    ))
                })?;
                if start > file_len {
                    return Err(FormatError::InvalidHeader(format!(
                        "tensor '{}' starts past EOF in {} ({start} > {file_len})",
                        t.name,
                        shard_path.display()
                    )));
                }
                if let Ok(bytes) = t.byte_size() {
                    let end = start.checked_add(bytes).ok_or_else(|| {
                        FormatError::InvalidHeader(format!(
                            "tensor '{}' end offset overflow in shard {}",
                            t.name, shard_idx
                        ))
                    })?;
                    if end > file_len {
                        return Err(FormatError::InvalidHeader(format!(
                            "tensor '{}' extends past EOF in {} ({end} > {file_len})",
                            t.name,
                            shard_path.display()
                        )));
                    }
                }
                tensors.push(ShardedTensorInfo {
                    shard_index: shard_idx,
                    tensor: t.clone(),
                });
            }

            shards.push(GgufShard {
                index: shard_idx,
                path: shard_path,
                file_len,
                header,
            });
        }

        Ok(Self {
            version,
            shards,
            metadata,
            metadata_u32,
            tensors,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    fn open_files(&self) -> Result<Vec<File>, FormatError> {
        let mut files = Vec::with_capacity(self.shards.len());
        for s in &self.shards {
            files.push(File::open(&s.path)?);
        }
        Ok(files)
    }

    fn checked_tensor_range(&self, st: &ShardedTensorInfo) -> Result<(u64, u64), FormatError> {
        let shard = &self.shards[st.shard_index];
        let total_bytes = st.tensor.byte_size()?;
        let start = shard
            .header
            .data_offset
            .checked_add(st.tensor.offset)
            .ok_or_else(|| {
                FormatError::InvalidHeader(format!(
                    "tensor '{}' offset overflow in shard {}",
                    st.tensor.name, st.shard_index
                ))
            })?;
        let end = start.checked_add(total_bytes).ok_or_else(|| {
            FormatError::InvalidHeader(format!(
                "tensor '{}' end offset overflow in shard {}",
                st.tensor.name, st.shard_index
            ))
        })?;
        if end > shard.file_len {
            return Err(FormatError::InvalidHeader(format!(
                "tensor '{}' extends past EOF in {} ({end} > {})",
                st.tensor.name,
                shard.path.display(),
                shard.file_len
            )));
        }
        Ok((start, total_bytes))
    }
}

/// Options controlling GGUF -> `.emoe` expert-major repacking.
#[derive(Debug, Clone)]
pub struct RepackOptions {
    pub alignment: u64,
    pub enable_slab_crc32c: bool,
    pub enable_file_sha256: bool,
    /// Optional manifest path (e.g. `model.sidecar.json`) to export non-expert tensors
    /// (embeddings, attention, shared experts, router, norms) into a companion 4 KiB-aligned
    /// `.bin` blob + JSON manifest.
    pub sidecar_output: Option<PathBuf>,
}

impl Default for RepackOptions {
    fn default() -> Self {
        Self {
            alignment: DEFAULT_ALIGNMENT,
            enable_slab_crc32c: true,
            enable_file_sha256: true,
            sidecar_output: None,
        }
    }
}

/// Export all non-routed dense/shared/attention/router/norm tensors from a single- or
/// multi-shard GGUF archive into a companion 4 KiB-aligned sidecar `.bin` + `.json` manifest.
pub fn export_sidecar_from_gguf<P: AsRef<Path>, Q: AsRef<Path>>(
    gguf_path: P,
    manifest_path: Q,
    alignment: u64,
) -> Result<SidecarManifest, FormatError> {
    let shard_set = GgufShardSet::open(gguf_path)?;
    let mut files = shard_set.open_files()?;
    let non_expert: Vec<&ShardedTensorInfo> = shard_set
        .tensors
        .iter()
        .filter(|st| {
            parse_stacked_expert_tensor(&st.tensor.name).is_none()
                && parse_single_expert_tensor(&st.tensor.name).is_none()
        })
        .collect();
    write_sidecar_tensors(&shard_set, &mut files, &non_expert, manifest_path, alignment)
}

/// Repack a single- or multi-shard GGUF v2/v3 archive containing either stacked 3D
/// `blk.{l}.ffn_{gate,up,down}_exps` or per-expert `blk.{l}.ffn_{gate,up,down}.{e}.weight`
/// tensors into expert-major `.emoe` format with per-tensor mixed-quant validation.
pub fn repack_gguf_to_emoe<P: AsRef<Path>, Q: AsRef<Path>>(
    gguf_path: P,
    emoe_path: Q,
    opts: &RepackOptions,
) -> Result<EmoeHeader, FormatError> {
    let shard_set = GgufShardSet::open(&gguf_path)?;
    let mut files = shard_set.open_files()?;

    let mut stacked: BTreeMap<u32, Vec<(u8, &ShardedTensorInfo)>> = BTreeMap::new();
    let mut per_expert: BTreeMap<(u32, u32), Vec<(u8, &ShardedTensorInfo)>> = BTreeMap::new();
    let mut non_expert: Vec<&ShardedTensorInfo> = Vec::new();
    let mut max_layer = 0u32;
    let mut max_expert = 0u32;

    for st in &shard_set.tensors {
        if let Some((layer, role)) = parse_stacked_expert_tensor(&st.tensor.name) {
            let _ = st.tensor.quant_type()?;
            max_layer = max_layer.max(layer + 1);
            if let Some(&exp_dim) = st.tensor.dims.last() {
                max_expert = max_expert.max(exp_dim as u32);
            }
            stacked.entry(layer).or_default().push((role, st));
        } else if let Some((layer, expert, role)) = parse_single_expert_tensor(&st.tensor.name) {
            let _ = st.tensor.quant_type()?;
            max_layer = max_layer.max(layer + 1);
            max_expert = max_expert.max(expert + 1);
            per_expert
                .entry((layer, expert))
                .or_default()
                .push((role, st));
        } else {
            non_expert.push(st);
        }
    }

    if stacked.is_empty() && per_expert.is_empty() {
        return Err(FormatError::InvalidHeader(
            "no MoE expert tensors (blk.*.ffn_*_exps or blk.*.ffn_*.*.weight) found in GGUF".into(),
        ));
    }

    // Canonicalize tensor ordering (gate, up, down) and reject duplicate roles.
    for (layer, list) in &mut stacked {
        canonicalize_role_tensors(list, &format!("layer {layer}"))?;
    }
    for ((layer, expert), list) in &mut per_expert {
        canonicalize_role_tensors(list, &format!("layer {layer} expert {expert}"))?;
    }

    // Validate stacked tensor shapes, n_exp agreement, total_bytes % n_exp == 0, and shard bounds.
    struct StackedTensorPlan<'a> {
        role: u8,
        quant: QuantType,
        st: &'a ShardedTensorInfo,
        start: u64,
        slice_bytes: u64,
    }
    let mut stacked_plans: BTreeMap<u32, (u32, Vec<StackedTensorPlan<'_>>)> = BTreeMap::new();
    if !stacked.is_empty() {
        for (layer, list) in &stacked {
            let mut layer_n_exp: Option<u64> = None;
            let mut plans = Vec::with_capacity(list.len());
            for &(role, st) in list {
                if st.tensor.dims.len() < 2 {
                    return Err(FormatError::InvalidHeader(format!(
                        "stacked expert tensor '{}' must have >= 2 dims (got {:?})",
                        st.tensor.name, st.tensor.dims
                    )));
                }
                let exp_dim = *st.tensor.dims.last().unwrap();
                if exp_dim == 0 {
                    return Err(FormatError::InvalidHeader(format!(
                        "stacked expert tensor '{}' has zero expert dimension",
                        st.tensor.name
                    )));
                }
                match layer_n_exp {
                    None => layer_n_exp = Some(exp_dim),
                    Some(prev) if prev != exp_dim => {
                        return Err(FormatError::InvalidHeader(format!(
                            "layer {layer} stacked tensor '{}' expert count {exp_dim} mismatches {prev}",
                            st.tensor.name
                        )));
                    }
                    Some(_) => {}
                }
                let quant = st.tensor.quant_type()?;
                let (start, total_bytes) = shard_set.checked_tensor_range(st)?;
                if total_bytes % exp_dim != 0 {
                    return Err(FormatError::InvalidHeader(format!(
                        "stacked tensor '{}' total_bytes {total_bytes} (quant={}) not divisible by n_exp {exp_dim}",
                        st.tensor.name,
                        quant.as_str()
                    )));
                }
                plans.push(StackedTensorPlan {
                    role,
                    quant,
                    st,
                    start,
                    slice_bytes: total_bytes / exp_dim,
                });
            }
            let n_exp = u32::try_from(layer_n_exp.unwrap_or(0)).map_err(|_| {
                FormatError::InvalidHeader(format!("layer {layer} expert count overflows u32"))
            })?;
            stacked_plans.insert(*layer, (n_exp, plans));
        }
    }

    let first_quant = if let Some((_, (_, plans))) = stacked_plans.iter().next() {
        plans[0].quant
    } else if let Some((_, list)) = per_expert.iter().next() {
        list[0].1.tensor.quant_type()?
    } else {
        QuantType::Q4_0
    };

    let arch = shard_set
        .metadata
        .get("general.architecture")
        .cloned()
        .unwrap_or_else(|| "moe".to_string());
    let model_name = shard_set
        .metadata
        .get("general.name")
        .cloned()
        .unwrap_or_else(|| "gguf-repacked".to_string());

    let num_layers = shard_set
        .metadata_u32
        .get(&format!("{arch}.block_count"))
        .copied()
        .unwrap_or(max_layer)
        .max(max_layer);
    let num_experts = shard_set
        .metadata_u32
        .get(&format!("{arch}.expert_count"))
        .copied()
        .unwrap_or(max_expert)
        .max(max_expert);
    let top_k = shard_set
        .metadata_u32
        .get(&format!("{arch}.expert_used_count"))
        .copied()
        .unwrap_or(2)
        .min(num_experts.max(1));
    let hidden_dim = shard_set
        .metadata_u32
        .get(&format!("{arch}.embedding_length"))
        .copied()
        .unwrap_or(64);
    let intermediate_dim = shard_set
        .metadata_u32
        .get(&format!("{arch}.feed_forward_length"))
        .copied()
        .unwrap_or(128);

    let slab_count = if !stacked_plans.is_empty() {
        stacked_plans
            .values()
            .map(|(n_exp, _)| u64::from(*n_exp))
            .sum::<u64>()
    } else {
        per_expert.len() as u64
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
    cfg.source_desc = if shard_set.shard_count() > 1 {
        format!("gguf-v{}-{}shards", shard_set.version, shard_set.shard_count())
    } else {
        format!("gguf-v{}", shard_set.version)
    };
    cfg.alignment = opts.alignment;
    cfg.enable_slab_crc32c = opts.enable_slab_crc32c;
    cfg.enable_file_sha256 = opts.enable_file_sha256;
    cfg.max_slabs = Some(slab_count);

    let mut writer = EmoeWriter::create(emoe_path, cfg)?;

    if !stacked_plans.is_empty() {
        for (layer, (n_exp, plans)) in stacked_plans {
            let role_quants: Vec<(u8, QuantType)> =
                plans.iter().map(|p| (p.role, p.quant)).collect();
            let (slab_qt, tensor_flags, reserved) = summarize_slab_quants(&role_quants);
            for expert in 0..n_exp {
                let mut slab_payload = Vec::new();
                for p in &plans {
                    let start = p
                        .start
                        .checked_add(u64::from(expert) * p.slice_bytes)
                        .ok_or_else(|| {
                            FormatError::InvalidHeader(format!(
                                "read offset overflow for tensor '{}'",
                                p.st.tensor.name
                            ))
                        })?;
                    let mut part = vec![0u8; p.slice_bytes as usize];
                    let src = &mut files[p.st.shard_index];
                    src.seek(SeekFrom::Start(start))?;
                    src.read_exact(&mut part)?;
                    slab_payload.extend_from_slice(&part);
                }
                writer.write_slab_with_reserved(
                    layer,
                    expert,
                    slab_qt as u32,
                    tensor_flags,
                    reserved,
                    &slab_payload,
                )?;
            }
        }
    } else {
        for ((layer, expert), list) in per_expert {
            let mut role_quants = Vec::with_capacity(list.len());
            let mut slab_payload = Vec::new();
            for (role, st) in list {
                let qt = st.tensor.quant_type()?;
                let (start, bytes) = shard_set.checked_tensor_range(st)?;
                let mut part = vec![0u8; bytes as usize];
                let src = &mut files[st.shard_index];
                src.seek(SeekFrom::Start(start))?;
                src.read_exact(&mut part)?;
                slab_payload.extend_from_slice(&part);
                role_quants.push((role, qt));
            }
            let (slab_qt, tensor_flags, reserved) = summarize_slab_quants(&role_quants);
            writer.write_slab_with_reserved(
                layer,
                expert,
                slab_qt as u32,
                tensor_flags,
                reserved,
                &slab_payload,
            )?;
        }
    }

    let header = writer.finish()?;
    if let Some(ref sidecar_path) = opts.sidecar_output {
        write_sidecar_tensors(
            &shard_set,
            &mut files,
            &non_expert,
            sidecar_path,
            opts.alignment,
        )?;
    }
    Ok(header)
}

fn write_sidecar_tensors<P: AsRef<Path>>(
    shard_set: &GgufShardSet,
    files: &mut [File],
    non_expert: &[&ShardedTensorInfo],
    manifest_path: P,
    alignment: u64,
) -> Result<SidecarManifest, FormatError> {
    let model_name = shard_set
        .metadata
        .get("general.name")
        .cloned()
        .unwrap_or_else(|| "gguf-repacked".to_string());
    let mut sw = SidecarWriter::create(
        manifest_path,
        model_name,
        shard_set.version,
        shard_set.shard_count() as u32,
        alignment,
    )?;
    for st in non_expert {
        let qt = st.tensor.quant_type()?;
        let (start, bytes) = shard_set.checked_tensor_range(st)?;
        let mut payload = vec![0u8; bytes as usize];
        let src = &mut files[st.shard_index];
        src.seek(SeekFrom::Start(start))?;
        src.read_exact(&mut payload)?;
        let kind = classify_sidecar_tensor(&st.tensor.name);
        sw.write_tensor(
            &st.tensor.name,
            kind,
            st.tensor.ggml_type,
            qt,
            st.tensor.dims.clone(),
            st.shard_index as u32,
            &payload,
        )?;
    }
    sw.finish()
}

fn canonicalize_role_tensors(
    list: &mut [(u8, &ShardedTensorInfo)],
    ctx: &str,
) -> Result<(), FormatError> {
    list.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.tensor.name.cmp(&b.1.tensor.name)));
    for pair in list.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(FormatError::InvalidHeader(format!(
                "duplicate expert tensor role in {ctx}: '{}' and '{}'",
                pair[0].1.tensor.name, pair[1].1.tensor.name
            )));
        }
    }
    Ok(())
}

fn summarize_slab_quants(role_quants: &[(u8, QuantType)]) -> (QuantType, u32, u32) {
    let primary = role_quants[0].1;
    let mut flags = 0u32;
    let mut gate = None;
    let mut up = None;
    let mut down = None;
    let mut mixed = false;
    for &(role, qt) in role_quants {
        if qt != primary {
            mixed = true;
        }
        match role {
            ROLE_GATE => {
                flags |= SLAB_FLAG_GATE;
                gate = Some(qt as u32);
            }
            ROLE_UP => {
                flags |= SLAB_FLAG_UP;
                up = Some(qt as u32);
            }
            ROLE_DOWN => {
                flags |= SLAB_FLAG_DOWN;
                down = Some(qt as u32);
            }
            _ => {}
        }
    }
    let reserved = if mixed {
        flags |= SLAB_FLAG_MIXED_QUANT;
        encode_slab_role_quants(gate, up, down)
    } else {
        0
    };
    (primary, flags, reserved)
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

fn parse_stacked_expert_tensor(name: &str) -> Option<(u32, u8)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    let role = match tail {
        "ffn_gate_exps" | "ffn_gate_exps.weight" => ROLE_GATE,
        "ffn_up_exps" | "ffn_up_exps.weight" => ROLE_UP,
        "ffn_down_exps" | "ffn_down_exps.weight" => ROLE_DOWN,
        _ => return None,
    };
    Some((layer_str.parse::<u32>().ok()?, role))
}

fn parse_single_expert_tensor(name: &str) -> Option<(u32, u32, u8)> {
    let rest = name.strip_prefix("blk.")?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() >= 4 {
        let role = match parts[1] {
            "ffn_gate" => ROLE_GATE,
            "ffn_up" => ROLE_UP,
            "ffn_down" => ROLE_DOWN,
            _ => return None,
        };
        let layer = parts[0].parse::<u32>().ok()?;
        let expert = parts[2].parse::<u32>().ok()?;
        Some((layer, expert, role))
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
