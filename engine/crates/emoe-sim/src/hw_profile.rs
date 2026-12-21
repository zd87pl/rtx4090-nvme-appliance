//! Calibrated hardware profile schema, validation, and JSON loader for `emoe-sim`.

use std::collections::BTreeMap;
use std::path::Path;

use crate::json::{parse_json, JsonValue, JsonWriter};

pub const HARDWARE_PROFILE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct CalibrationMetadata {
    pub source: String,
    pub timestamp_utc: Option<String>,
    pub host_os: Option<String>,
    pub host_arch: Option<String>,
    pub kernel: Option<String>,
    pub gpu_name: Option<String>,
    pub pcie_link_gen: Option<u32>,
    pub pcie_link_width: Option<u32>,
    pub nvme_device: Option<String>,
    pub io_backend: Option<String>,
    pub direct_io: Option<bool>,
    pub pinned_staging: Option<bool>,
    pub ulimit_memlock: Option<String>,
    pub io_uring_disabled: Option<String>,
    pub cuda_available: Option<bool>,
    pub notes: Vec<String>,
}

/// Silicon-calibrated hardware parameters consumed by `emoe-sim` when `--hw-profile` is passed.
/// All bandwidths use decimal SI units (`1 GB/s = 1e9 bytes/s`).
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    pub schema_version: u32,
    pub profile_name: String,
    pub nvme_seq_bw_gbps: f64,
    pub nvme_rand_bw_gbps: f64,
    pub nvme_p50_latency_us: f64,
    pub nvme_p95_latency_us: f64,
    pub nvme_p99_latency_us: f64,
    pub pcie_h2d_bw_gbps: f64,
    pub vram_bw_gbps: f64,
    pub dense_layer_us: f64,
    pub vram_expert_us: f64,
    pub pcie_overhead_us: f64,
    pub queue_depth: u32,
    pub calibration_metadata: CalibrationMetadata,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            schema_version: HARDWARE_PROFILE_SCHEMA_VERSION,
            profile_name: "rtx4090-default-reference".to_string(),
            nvme_seq_bw_gbps: 7.0,
            nvme_rand_bw_gbps: 3.5,
            nvme_p50_latency_us: 25.0,
            nvme_p95_latency_us: 45.0,
            nvme_p99_latency_us: 90.0,
            pcie_h2d_bw_gbps: 25.0,
            vram_bw_gbps: 1008.0,
            dense_layer_us: 200.0,
            vram_expert_us: 12.0,
            pcie_overhead_us: 4.0,
            queue_depth: 64,
            calibration_metadata: CalibrationMetadata {
                source: "default-reference".to_string(),
                ..CalibrationMetadata::default()
            },
        }
    }
}

impl HardwareProfile {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != HARDWARE_PROFILE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported hardware profile schema_version {} (expected {})",
                self.schema_version, HARDWARE_PROFILE_SCHEMA_VERSION
            ));
        }
        if self.profile_name.trim().is_empty() {
            return Err("profile_name must be non-empty".into());
        }
        check_positive("nvme_seq_bw_gbps", self.nvme_seq_bw_gbps)?;
        check_positive("nvme_rand_bw_gbps", self.nvme_rand_bw_gbps)?;
        check_positive("pcie_h2d_bw_gbps", self.pcie_h2d_bw_gbps)?;
        check_positive("vram_bw_gbps", self.vram_bw_gbps)?;
        check_non_negative("nvme_p50_latency_us", self.nvme_p50_latency_us)?;
        check_non_negative("nvme_p95_latency_us", self.nvme_p95_latency_us)?;
        check_non_negative("nvme_p99_latency_us", self.nvme_p99_latency_us)?;
        if self.nvme_p95_latency_us + 1e-9 < self.nvme_p50_latency_us {
            return Err(format!(
                "nvme_p95_latency_us ({}) must be >= nvme_p50_latency_us ({})",
                self.nvme_p95_latency_us, self.nvme_p50_latency_us
            ));
        }
        if self.nvme_p99_latency_us + 1e-9 < self.nvme_p95_latency_us {
            return Err(format!(
                "nvme_p99_latency_us ({}) must be >= nvme_p95_latency_us ({})",
                self.nvme_p99_latency_us, self.nvme_p95_latency_us
            ));
        }
        check_non_negative("dense_layer_us", self.dense_layer_us)?;
        check_non_negative("vram_expert_us", self.vram_expert_us)?;
        check_non_negative("pcie_overhead_us", self.pcie_overhead_us)?;
        if self.queue_depth == 0 {
            return Err("queue_depth must be >= 1".into());
        }
        Ok(())
    }

    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read hw profile {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
            .map_err(|e| format!("invalid hw profile {}: {e}", path.display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let val = parse_json(raw)?;
        let obj = val
            .as_object()
            .ok_or_else(|| "hardware profile root must be a JSON object".to_string())?;

        let schema_version = req_u32(obj, "schema_version")?;
        let profile_name = req_str(obj, "profile_name")?;
        let nvme_seq_bw_gbps = req_f64(obj, "nvme_seq_bw_gbps")?;
        let nvme_rand_bw_gbps = req_f64(obj, "nvme_rand_bw_gbps")?;
        let nvme_p50_latency_us = req_f64(obj, "nvme_p50_latency_us")?;
        let nvme_p95_latency_us = req_f64(obj, "nvme_p95_latency_us")?;
        let nvme_p99_latency_us = req_f64(obj, "nvme_p99_latency_us")?;
        let pcie_h2d_bw_gbps = req_f64(obj, "pcie_h2d_bw_gbps")?;
        let vram_bw_gbps = opt_f64(obj, "vram_bw_gbps")?.unwrap_or(1008.0);
        let dense_layer_us = req_f64(obj, "dense_layer_us")?;
        let vram_expert_us = req_f64(obj, "vram_expert_us")?;
        let pcie_overhead_us = opt_f64(obj, "pcie_overhead_us")?.unwrap_or(4.0);
        let queue_depth = req_u32(obj, "queue_depth")?;

        let calibration_metadata = match obj.get("calibration_metadata") {
            None | Some(JsonValue::Null) => CalibrationMetadata::default(),
            Some(v) => {
                let m = v
                    .as_object()
                    .ok_or_else(|| "calibration_metadata must be a JSON object".to_string())?;
                parse_metadata(m)?
            }
        };

        let profile = Self {
            schema_version,
            profile_name,
            nvme_seq_bw_gbps,
            nvme_rand_bw_gbps,
            nvme_p50_latency_us,
            nvme_p95_latency_us,
            nvme_p99_latency_us,
            pcie_h2d_bw_gbps,
            vram_bw_gbps,
            dense_layer_us,
            vram_expert_us,
            pcie_overhead_us,
            queue_depth,
            calibration_metadata,
        };
        profile.validate()?;
        Ok(profile)
    }

    pub fn to_json(&self) -> String {
        let mut j = JsonWriter::new();
        j.begin_obj();
        j.kv_u64("schema_version", u64::from(self.schema_version));
        j.kv_str("profile_name", &self.profile_name);
        j.kv_f64("nvme_seq_bw_gbps", self.nvme_seq_bw_gbps);
        j.kv_f64("nvme_rand_bw_gbps", self.nvme_rand_bw_gbps);
        j.kv_f64("nvme_p50_latency_us", self.nvme_p50_latency_us);
        j.kv_f64("nvme_p95_latency_us", self.nvme_p95_latency_us);
        j.kv_f64("nvme_p99_latency_us", self.nvme_p99_latency_us);
        j.kv_f64("pcie_h2d_bw_gbps", self.pcie_h2d_bw_gbps);
        j.kv_f64("vram_bw_gbps", self.vram_bw_gbps);
        j.kv_f64("dense_layer_us", self.dense_layer_us);
        j.kv_f64("vram_expert_us", self.vram_expert_us);
        j.kv_f64("pcie_overhead_us", self.pcie_overhead_us);
        j.kv_u64("queue_depth", u64::from(self.queue_depth));

        let m = &self.calibration_metadata;
        j.key("calibration_metadata");
        j.begin_obj();
        j.kv_str("source", &m.source);
        j.kv_str_opt("timestamp_utc", m.timestamp_utc.as_deref());
        j.kv_str_opt("host_os", m.host_os.as_deref());
        j.kv_str_opt("host_arch", m.host_arch.as_deref());
        j.kv_str_opt("kernel", m.kernel.as_deref());
        j.kv_str_opt("gpu_name", m.gpu_name.as_deref());
        j.kv_u64_opt("pcie_link_gen", m.pcie_link_gen.map(u64::from));
        j.kv_u64_opt("pcie_link_width", m.pcie_link_width.map(u64::from));
        j.kv_str_opt("nvme_device", m.nvme_device.as_deref());
        j.kv_str_opt("io_backend", m.io_backend.as_deref());
        j.kv_bool_opt("direct_io", m.direct_io);
        j.kv_bool_opt("pinned_staging", m.pinned_staging);
        j.kv_str_opt("ulimit_memlock", m.ulimit_memlock.as_deref());
        j.kv_str_opt("io_uring_disabled", m.io_uring_disabled.as_deref());
        j.kv_bool_opt("cuda_available", m.cuda_available);
        j.key("notes");
        j.begin_arr();
        for note in &m.notes {
            j.push_str(note);
        }
        j.end_arr();
        j.end_obj();

        j.end_obj();
        j.finish()
    }
}

fn parse_metadata(m: &BTreeMap<String, JsonValue>) -> Result<CalibrationMetadata, String> {
    let notes = match m.get("notes") {
        None | Some(JsonValue::Null) => Vec::new(),
        Some(JsonValue::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(
                    item.as_str()
                        .ok_or_else(|| "calibration_metadata.notes items must be strings".to_string())?
                        .to_string(),
                );
            }
            out
        }
        _ => return Err("calibration_metadata.notes must be an array of strings".into()),
    };

    Ok(CalibrationMetadata {
        source: opt_str(m, "source")?.unwrap_or_default(),
        timestamp_utc: opt_str(m, "timestamp_utc")?,
        host_os: opt_str(m, "host_os")?,
        host_arch: opt_str(m, "host_arch")?,
        kernel: opt_str(m, "kernel")?,
        gpu_name: opt_str(m, "gpu_name")?,
        pcie_link_gen: opt_u32(m, "pcie_link_gen")?,
        pcie_link_width: opt_u32(m, "pcie_link_width")?,
        nvme_device: opt_str(m, "nvme_device")?,
        io_backend: opt_str(m, "io_backend")?,
        direct_io: opt_bool(m, "direct_io")?,
        pinned_staging: opt_bool(m, "pinned_staging")?,
        ulimit_memlock: opt_str(m, "ulimit_memlock")?,
        io_uring_disabled: opt_str(m, "io_uring_disabled")?,
        cuda_available: opt_bool(m, "cuda_available")?,
        notes,
    })
}

fn check_positive(name: &str, v: f64) -> Result<(), String> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{name} must be finite and > 0 (got {v})"));
    }
    Ok(())
}

fn check_non_negative(name: &str, v: f64) -> Result<(), String> {
    if !v.is_finite() || v < 0.0 {
        return Err(format!("{name} must be finite and >= 0 (got {v})"));
    }
    Ok(())
}

fn req_str(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<String, String> {
    obj.get(key)
        .ok_or_else(|| format!("missing required field '{key}'"))?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| format!("field '{key}' must be a string"))
}

fn opt_str(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| format!("field '{key}' must be a string or null")),
    }
}

fn req_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<f64, String> {
    obj.get(key)
        .ok_or_else(|| format!("missing required field '{key}'"))?
        .as_f64()
        .ok_or_else(|| format!("field '{key}' must be a number"))
}

fn opt_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("field '{key}' must be a number or null")),
    }
}

fn req_u32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<u32, String> {
    obj.get(key)
        .ok_or_else(|| format!("missing required field '{key}'"))?
        .as_u32()
        .ok_or_else(|| format!("field '{key}' must be a non-negative integer"))
}

fn opt_u32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<u32>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_u32()
            .map(Some)
            .ok_or_else(|| format!("field '{key}' must be a non-negative integer or null")),
    }
}

fn opt_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("field '{key}' must be a boolean or null")),
    }
}
