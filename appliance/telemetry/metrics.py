"""Thread-safe metrics store with Prometheus text and JSON renderers."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

from .gpu_probe import GpuSnapshot

_STRING_FIELDS = frozenset({"active_model", "active_backend"})
_RATIO_FIELDS = frozenset({"vram_hit_ratio", "ram_hit_ratio", "nvme_hit_ratio"})
_FLOAT_FIELDS = frozenset(
    {
        "decode_tok_s",
        "prefill_tok_s",
        "ttft_s",
        "vram_hit_ratio",
        "ram_hit_ratio",
        "nvme_hit_ratio",
        "nvme_read_bytes_per_s",
        "speculative_speedup",
    }
)
_INT_FIELDS = frozenset({"vram_requests_total", "ram_requests_total", "nvme_requests_total"})
ALLOWED_INGEST_FIELDS = _STRING_FIELDS | _FLOAT_FIELDS | _INT_FIELDS


@dataclass
class EngineMetrics:
    """Latest inference and 3-tier cache telemetry pushed by engines or benchmarks."""

    active_model: str = "idle"
    active_backend: str = "none"
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    ttft_s: float = 0.0
    vram_hit_ratio: float = 0.0
    ram_hit_ratio: float = 0.0
    nvme_hit_ratio: float = 0.0
    vram_requests_total: int = 0
    ram_requests_total: int = 0
    nvme_requests_total: int = 0
    nvme_read_bytes_per_s: float = 0.0
    speculative_speedup: float = 1.0


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_float(value: float) -> str:
    if not math.isfinite(value):
        return "0"
    return f"{value:.6g}"


def _validate_nonneg_float(key: str, raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Field '{key}' must be a number")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Field '{key}' must be a finite non-negative number")
    if key in _RATIO_FIELDS and val > 1.0:
        raise ValueError(f"Field '{key}' must be within [0.0, 1.0]")
    return val


def _validate_nonneg_int(key: str, raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Field '{key}' must be an integer")
    if raw < 0:
        raise ValueError(f"Field '{key}' must be non-negative")
    return raw


def _validate_str(key: str, raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Field '{key}' must be a string")
    if len(raw) > 256:
        raise ValueError(f"Field '{key}' exceeds 256 characters")
    return raw


class MetricsStore:
    """Thread-safe container combining engine-ingested metrics with GPU samples."""

    def __init__(self, initial: EngineMetrics | None = None) -> None:
        self._lock = threading.Lock()
        self._metrics = initial if initial is not None else EngineMetrics()
        self._started_monotonic = time.monotonic()
        self._last_ingest_unix: float | None = None

    def uptime_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_monotonic)

    def get_engine_metrics(self) -> EngineMetrics:
        with self._lock:
            return EngineMetrics(**asdict(self._metrics))

    def update(self, payload: dict[str, Any]) -> list[str]:
        if not isinstance(payload, dict):
            raise ValueError("JSON payload must be an object")
        unknown = sorted(set(payload.keys()) - ALLOWED_INGEST_FIELDS)
        if unknown:
            raise ValueError(f"Unknown metric field(s): {', '.join(unknown)}")

        validated: dict[str, Any] = {}
        for key, raw in payload.items():
            if key in _STRING_FIELDS:
                validated[key] = _validate_str(key, raw)
            elif key in _FLOAT_FIELDS:
                validated[key] = _validate_nonneg_float(key, raw)
            elif key in _INT_FIELDS:
                validated[key] = _validate_nonneg_int(key, raw)

        with self._lock:
            for key, value in validated.items():
                setattr(self._metrics, key, value)
            self._last_ingest_unix = time.time()
        return sorted(validated.keys())

    def snapshot(self, gpu: GpuSnapshot) -> dict[str, Any]:
        with self._lock:
            eng = asdict(self._metrics)
            last_ingest = self._last_ingest_unix
        return {
            "status": "ok",
            "uptime_s": round(self.uptime_seconds(), 3),
            "last_ingest_unix": last_ingest,
            "active_model": eng["active_model"],
            "active_backend": eng["active_backend"],
            "engine": eng,
            "gpu": gpu.to_dict(),
        }

    def render_prometheus(self, gpu: GpuSnapshot) -> str:
        with self._lock:
            m = EngineMetrics(**asdict(self._metrics))

        model_lbl = _escape_prom_label(m.active_model)
        backend_lbl = _escape_prom_label(m.active_backend)
        gpu_lbl = _escape_prom_label(gpu.name)

        lines = [
            "# HELP emoe_active_model_info Currently loaded model and backend (always 1).",
            "# TYPE emoe_active_model_info gauge",
            f'emoe_active_model_info{{model="{model_lbl}",backend="{backend_lbl}"}} 1',
            "# HELP emoe_decode_tokens_per_second Current decode throughput in tokens/sec.",
            "# TYPE emoe_decode_tokens_per_second gauge",
            f"emoe_decode_tokens_per_second {_fmt_float(m.decode_tok_s)}",
            "# HELP emoe_prefill_tokens_per_second Current prefill throughput in tokens/sec.",
            "# TYPE emoe_prefill_tokens_per_second gauge",
            f"emoe_prefill_tokens_per_second {_fmt_float(m.prefill_tok_s)}",
            "# HELP emoe_ttft_seconds Time to first token in seconds.",
            "# TYPE emoe_ttft_seconds gauge",
            f"emoe_ttft_seconds {_fmt_float(m.ttft_s)}",
            "# HELP emoe_cache_tier_hit_ratio Hit ratio per expert cache tier.",
            "# TYPE emoe_cache_tier_hit_ratio gauge",
            f'emoe_cache_tier_hit_ratio{{tier="vram"}} {_fmt_float(m.vram_hit_ratio)}',
            f'emoe_cache_tier_hit_ratio{{tier="ram"}} {_fmt_float(m.ram_hit_ratio)}',
            f'emoe_cache_tier_hit_ratio{{tier="nvme"}} {_fmt_float(m.nvme_hit_ratio)}',
            "# HELP emoe_cache_requests_total Total expert requests served by each tier.",
            "# TYPE emoe_cache_requests_total counter",
            f'emoe_cache_requests_total{{tier="vram"}} {m.vram_requests_total}',
            f'emoe_cache_requests_total{{tier="ram"}} {m.ram_requests_total}',
            f'emoe_cache_requests_total{{tier="nvme"}} {m.nvme_requests_total}',
            "# HELP emoe_nvme_read_bytes_per_second Sustained NVMe slab read throughput in bytes/sec.",
            "# TYPE emoe_nvme_read_bytes_per_second gauge",
            f"emoe_nvme_read_bytes_per_second {_fmt_float(m.nvme_read_bytes_per_s)}",
            "# HELP emoe_speculative_speedup Ratio of cache-aware speculative decode speed vs baseline.",
            "# TYPE emoe_speculative_speedup gauge",
            f"emoe_speculative_speedup {_fmt_float(m.speculative_speedup)}",
            "# HELP emoe_gpu_vram_used_bytes GPU VRAM currently allocated in bytes.",
            "# TYPE emoe_gpu_vram_used_bytes gauge",
            f'emoe_gpu_vram_used_bytes{{gpu="{gpu_lbl}"}} {gpu.vram_used_bytes}',
            "# HELP emoe_gpu_vram_total_bytes Total GPU VRAM capacity in bytes.",
            "# TYPE emoe_gpu_vram_total_bytes gauge",
            f'emoe_gpu_vram_total_bytes{{gpu="{gpu_lbl}"}} {gpu.vram_total_bytes}',
            "# HELP emoe_gpu_temperature_celsius GPU core temperature in Celsius.",
            "# TYPE emoe_gpu_temperature_celsius gauge",
            f'emoe_gpu_temperature_celsius{{gpu="{gpu_lbl}"}} {_fmt_float(gpu.temperature_c)}',
            "# HELP emoe_gpu_power_watts GPU board power draw in Watts.",
            "# TYPE emoe_gpu_power_watts gauge",
            f'emoe_gpu_power_watts{{gpu="{gpu_lbl}"}} {_fmt_float(gpu.power_watts)}',
            "# HELP emoe_gpu_utilization_ratio GPU compute utilization ratio (0..1).",
            "# TYPE emoe_gpu_utilization_ratio gauge",
            f'emoe_gpu_utilization_ratio{{gpu="{gpu_lbl}"}} {_fmt_float(gpu.utilization_ratio)}',
            "# HELP emoe_gpu_pcie_rx_bytes_per_second PCIe host-to-device throughput in bytes/sec.",
            "# TYPE emoe_gpu_pcie_rx_bytes_per_second gauge",
            f'emoe_gpu_pcie_rx_bytes_per_second{{gpu="{gpu_lbl}"}} {_fmt_float(gpu.pcie_rx_bytes_per_s)}',
            "# HELP emoe_gpu_pcie_tx_bytes_per_second PCIe device-to-host throughput in bytes/sec.",
            "# TYPE emoe_gpu_pcie_tx_bytes_per_second gauge",
            f'emoe_gpu_pcie_tx_bytes_per_second{{gpu="{gpu_lbl}"}} {_fmt_float(gpu.pcie_tx_bytes_per_s)}',
            "",
        ]
        return "\n".join(lines)
