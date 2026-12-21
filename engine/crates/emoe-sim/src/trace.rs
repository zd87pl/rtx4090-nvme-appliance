//! Real MoE router-trace JSONL loader and validator for `emoe-sim --trace`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::json::{parse_json, JsonValue};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceMetadata {
    pub schema: Option<String>,
    pub schema_version: Option<u32>,
    pub source: Option<String>,
    pub num_layers: Option<u32>,
    pub num_experts: Option<u32>,
    pub top_k: Option<u32>,
}

/// Validated router trace ready for direct replay inside `emoe-sim`.
#[derive(Debug, Clone)]
pub struct LoadedTrace {
    pub meta: Option<TraceMetadata>,
    /// `tokens[t_idx][layer_id]` contains distinct expert IDs for that step.
    pub tokens: Vec<Vec<Vec<u32>>>,
    pub num_layers: u32,
    pub num_experts: u32,
    pub max_top_k: u32,
    pub records_count: usize,
}

/// Load and validate a JSONL router trace file.
///
/// Each non-empty, non-comment line is either:
/// - an optional metadata line containing `"schema":"emoe-router-trace"` (or `"type":"meta"`), or
/// - a routing record `{"token": 0, "layer": 0, "expert_ids": [1, 3]}`.
///
/// If `bound_layers` or `bound_experts` are supplied, every record (and metadata header)
/// is strictly checked against those bounds.
pub fn load_router_trace(
    path: &Path,
    bound_layers: Option<u32>,
    bound_experts: Option<u32>,
) -> Result<LoadedTrace, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read router trace {}: {e}", path.display()))?;
    parse_router_trace_jsonl(&raw, bound_layers, bound_experts)
        .map_err(|e| format!("invalid router trace {}: {e}", path.display()))
}

pub fn parse_router_trace_jsonl(
    raw: &str,
    bound_layers: Option<u32>,
    bound_experts: Option<u32>,
) -> Result<LoadedTrace, String> {
    let mut meta: Option<TraceMetadata> = None;
    let mut by_token: BTreeMap<u64, BTreeMap<u32, Vec<u32>>> = BTreeMap::new();
    let mut observed_max_layer = 0u32;
    let mut observed_max_expert = 0u32;
    let mut max_top_k = 0u32;
    let mut records_count = 0usize;

    for (line_idx, raw_line) in raw.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let val = parse_json(line).map_err(|e| format!("line {line_no}: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("line {line_no}: expected JSON object"))?;

        let is_meta = obj
            .get("schema")
            .and_then(JsonValue::as_str)
            .map(|s| s == "emoe-router-trace")
            .unwrap_or(false)
            || obj
                .get("type")
                .and_then(JsonValue::as_str)
                .map(|s| s == "meta")
                .unwrap_or(false);

        if is_meta {
            if meta.is_some() {
                return Err(format!("line {line_no}: duplicate metadata line"));
            }
            if records_count > 0 {
                return Err(format!(
                    "line {line_no}: metadata line must appear before routing records"
                ));
            }
            let m_ver = match obj.get("schema_version") {
                None | Some(JsonValue::Null) => None,
                Some(v) => Some(
                    v.as_u32()
                        .ok_or_else(|| format!("line {line_no}: schema_version must be u32"))?,
                ),
            };
            if let Some(v) = m_ver {
                if v != 1 {
                    return Err(format!(
                        "line {line_no}: unsupported trace schema_version {v} (expected 1)"
                    ));
                }
            }
            let m_layers = opt_u32_line(obj, "num_layers", line_no)?;
            let m_experts = opt_u32_line(obj, "num_experts", line_no)?;
            let m_top_k = opt_u32_line(obj, "top_k", line_no)?;
            if m_layers == Some(0) || m_experts == Some(0) {
                return Err(format!(
                    "line {line_no}: num_layers and num_experts in metadata must be >= 1"
                ));
            }
            meta = Some(TraceMetadata {
                schema: obj.get("schema").and_then(JsonValue::as_str).map(str::to_string),
                schema_version: m_ver,
                source: obj.get("source").and_then(JsonValue::as_str).map(str::to_string),
                num_layers: m_layers,
                num_experts: m_experts,
                top_k: m_top_k,
            });
            continue;
        }

        let token = obj
            .get("token")
            .ok_or_else(|| format!("line {line_no}: missing required field 'token'"))?
            .as_u64()
            .ok_or_else(|| format!("line {line_no}: 'token' must be a non-negative integer"))?;
        let layer = obj
            .get("layer")
            .ok_or_else(|| format!("line {line_no}: missing required field 'layer'"))?
            .as_u32()
            .ok_or_else(|| format!("line {line_no}: 'layer' must be a non-negative integer"))?;
        let exp_arr = obj
            .get("expert_ids")
            .ok_or_else(|| format!("line {line_no}: missing required field 'expert_ids'"))?
            .as_array()
            .ok_or_else(|| format!("line {line_no}: 'expert_ids' must be an array of integers"))?;
        if exp_arr.is_empty() {
            return Err(format!("line {line_no}: 'expert_ids' must not be empty"));
        }

        let mut seen = BTreeSet::new();
        let mut expert_ids = Vec::with_capacity(exp_arr.len());
        for item in exp_arr {
            let eid = item.as_u32().ok_or_else(|| {
                format!("line {line_no}: expert_ids entries must be non-negative integers")
            })?;
            if !seen.insert(eid) {
                return Err(format!(
                    "line {line_no}: duplicate expert_id {eid} in (token={token}, layer={layer})"
                ));
            }
            if eid > observed_max_expert {
                observed_max_expert = eid;
            }
            expert_ids.push(eid);
        }

        if layer > observed_max_layer {
            observed_max_layer = layer;
        }
        let k = expert_ids.len() as u32;
        if k > max_top_k {
            max_top_k = k;
        }

        let layer_map = by_token.entry(token).or_default();
        if layer_map.insert(layer, expert_ids).is_some() {
            return Err(format!(
                "line {line_no}: duplicate record for (token={token}, layer={layer})"
            ));
        }
        records_count += 1;
    }

    if records_count == 0 {
        return Err("router trace contains zero routing records".into());
    }

    let meta_layers = meta.as_ref().and_then(|m| m.num_layers);
    let meta_experts = meta.as_ref().and_then(|m| m.num_experts);

    let eff_layers = match (bound_layers, meta_layers) {
        (Some(b), Some(m)) if m > b => {
            return Err(format!(
                "trace metadata num_layers ({m}) exceeds bound num_layers ({b})"
            ));
        }
        (Some(b), _) => b,
        (None, Some(m)) => m,
        (None, None) => observed_max_layer.checked_add(1).ok_or("layer overflow")?,
    };
    let eff_experts = match (bound_experts, meta_experts) {
        (Some(b), Some(m)) if m > b => {
            return Err(format!(
                "trace metadata num_experts ({m}) exceeds bound num_experts ({b})"
            ));
        }
        (Some(b), _) => b,
        (None, Some(m)) => m,
        (None, None) => observed_max_expert
            .checked_add(1)
            .ok_or("expert overflow")?,
    };

    if eff_layers == 0 || eff_experts == 0 {
        return Err("num_layers and num_experts must be >= 1".into());
    }
    if observed_max_layer >= eff_layers {
        return Err(format!(
            "layer index {observed_max_layer} out of bounds for num_layers={eff_layers}"
        ));
    }
    if observed_max_expert >= eff_experts {
        return Err(format!(
            "expert_id {observed_max_expert} out of bounds for num_experts={eff_experts}"
        ));
    }

    // Require every present token to cover the same layer range 0..required_layers.
    let required_layers = meta_layers.unwrap_or(observed_max_layer + 1);
    let mut tokens = Vec::with_capacity(by_token.len());
    for (tok_id, layer_map) in by_token {
        let mut layers = Vec::with_capacity(required_layers as usize);
        for l in 0..required_layers {
            let experts = layer_map.get(&l).ok_or_else(|| {
                format!(
                    "incomplete token {tok_id}: missing layer {l} (expected layers 0..{required_layers})"
                )
            })?;
            layers.push(experts.clone());
        }
        tokens.push(layers);
    }

    Ok(LoadedTrace {
        meta,
        tokens,
        num_layers: eff_layers,
        num_experts: eff_experts,
        max_top_k,
        records_count,
    })
}

fn opt_u32_line(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    line_no: usize,
) -> Result<Option<u32>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_u32()
            .map(Some)
            .ok_or_else(|| format!("line {line_no}: '{key}' must be a non-negative integer")),
    }
}
