"""Thread-safe metrics store with Prometheus text and JSON renderers."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

from .gpu_probe import GpuSnapshot

_STRING_FIELDS = frozenset({"active_model", "active_backend"})
# Canonical naming invariant: all dimensionless [0.0, 1.0] fractions use `*_ratio`.
_RATIO_FIELDS = frozenset(
    {
        "vram_hit_ratio",
        "ram_hit_ratio",
        "nvme_hit_ratio",
        "worst_layer_miss_ratio",
        "kv_vram_hit_ratio",
        "kv_ram_hit_ratio",
        "kv_nvme_hit_ratio",
        "kv_worst_layer_miss_ratio",
        "nvme_prefetch_byte_ratio",
        "prefetch_accuracy_ratio",
        "prefetch_coverage_ratio",
    }
)
_FLOAT_FIELDS = frozenset(
    {
        "decode_tok_s",
        "prefill_tok_s",
        "ttft_s",
        "vram_hit_ratio",
        "ram_hit_ratio",
        "nvme_hit_ratio",
        "worst_layer_miss_ratio",
        "p99_layer_stall_us",
        "kv_vram_hit_ratio",
        "kv_ram_hit_ratio",
        "kv_nvme_hit_ratio",
        "kv_worst_layer_miss_ratio",
        "nvme_read_bytes_per_s",
        "nvme_prefetch_byte_ratio",
        "nvme_latency_p50_us",
        "nvme_latency_p95_us",
        "nvme_latency_p99_us",
        "nvme_queue_depth",
        "prefetch_accuracy_ratio",
        "prefetch_coverage_ratio",
        "speculative_speedup",
        "speculative_avg_k",
    }
)
_INT_FIELDS = frozenset(
    {
        "vram_requests_total",
        "ram_requests_total",
        "nvme_requests_total",
        "worst_layer_id",
        "max_layer_misses",
        "total_layer_count",
        "tail_stall_evictions_avoided",
        "kv_vram_requests_total",
        "kv_ram_requests_total",
        "kv_nvme_requests_total",
        "kv_pages_evicted_total",
        "kv_prefill_warmed_pages_total",
        "kv_prefill_warm_hits_total",
        "kv_worst_layer_id",
        "kv_vram_used_bytes",
        "kv_ram_used_bytes",
        "kv_vram_budget_bytes",
        "kv_ram_budget_bytes",
        "kv_bytes_read_nvme_demand_total",
        "kv_bytes_read_nvme_prefill_total",
        "kv_sub_page_amplification_bytes_total",
        "moe_vram_budget_bytes",
        "moe_ram_budget_bytes",
        "nvme_bytes_read_total",
        "nvme_bytes_read_demand_total",
        "nvme_bytes_read_prefetch_total",
        "nvme_prefetch_reads_total",
        "prefetch_hits_total",
        "prefetch_late_total",
        "prefetch_wasted_total",
        "prefetch_expired_total",
    }
)
ALLOWED_INGEST_FIELDS = _STRING_FIELDS | _FLOAT_FIELDS | _INT_FIELDS


@dataclass
class EngineMetrics:
    """Latest inference, 3-tier cache, KV-tier, and demand-vs-prefetch telemetry."""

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
    worst_layer_miss_ratio: float = 0.0
    worst_layer_id: int = 0
    max_layer_misses: int = 0
    total_layer_count: int = 0
    tail_stall_evictions_avoided: int = 0
    p99_layer_stall_us: float = 0.0
    kv_vram_hit_ratio: float = 0.0
    kv_ram_hit_ratio: float = 0.0
    kv_nvme_hit_ratio: float = 0.0
    kv_vram_requests_total: int = 0
    kv_ram_requests_total: int = 0
    kv_nvme_requests_total: int = 0
    kv_pages_evicted_total: int = 0
    kv_prefill_warmed_pages_total: int = 0
    kv_prefill_warm_hits_total: int = 0
    kv_worst_layer_miss_ratio: float = 0.0
    kv_worst_layer_id: int = 0
    kv_vram_used_bytes: int = 0
    kv_ram_used_bytes: int = 0
    kv_vram_budget_bytes: int = 0
    kv_ram_budget_bytes: int = 0
    kv_bytes_read_nvme_demand_total: int = 0
    kv_bytes_read_nvme_prefill_total: int = 0
    kv_sub_page_amplification_bytes_total: int = 0
    moe_vram_budget_bytes: int = 0
    moe_ram_budget_bytes: int = 0
    nvme_read_bytes_per_s: float = 0.0
    nvme_bytes_read_total: int = 0
    nvme_bytes_read_demand_total: int = 0
    nvme_bytes_read_prefetch_total: int = 0
    nvme_prefetch_reads_total: int = 0
    nvme_prefetch_byte_ratio: float = 0.0
    nvme_latency_p50_us: float = 0.0
    nvme_latency_p95_us: float = 0.0
    nvme_latency_p99_us: float = 0.0
    nvme_queue_depth: float = 0.0
    prefetch_accuracy_ratio: float = 0.0
    prefetch_coverage_ratio: float = 0.0
    prefetch_hits_total: int = 0
    prefetch_late_total: int = 0
    prefetch_wasted_total: int = 0
    prefetch_expired_total: int = 0
    speculative_speedup: float = 1.0
    speculative_avg_k: float = 0.0


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_float(value: float) -> str:
    if not math.isfinite(value):
        return "0"
    return f"{value:.6g}"


def _clamp_ratio(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _lookup(data: dict[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = data
        found = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                found = False
                break
        if found and cur is not None:
            return cur
    return None


def _as_nonneg_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _as_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def sim_json_to_ingest_payload(sim_data: dict[str, Any]) -> dict[str, Any]:
    """Translate `emoe sim --json` output into a canonical `/ingest` payload.

    Normalizes Rust `*_rate` / `*_ratio` fields into telemetry's canonical `*_ratio`
    schema, extracts per-layer worst-layer stats, KV-tier stats, shared-pool budgets,
    and demand-vs-prefetch NVMe counters.
    """
    if not isinstance(sim_data, dict):
        raise ValueError("sim_data must be a JSON object")

    payload: dict[str, Any] = {}

    model = _lookup(sim_data, ("model",))
    if isinstance(model, str):
        payload["active_model"] = model[:256]
    backend = _lookup(sim_data, ("backend",))
    if isinstance(backend, str):
        payload["active_backend"] = backend[:256]

    for target_key, paths in [
        ("decode_tok_s", (("decode_tok_s",),)),
        ("prefill_tok_s", (("prefill_tok_s",),)),
        ("p99_layer_stall_us", (("cache", "p99_layer_stall_us"), ("p99_layer_stall_us",))),
        ("nvme_read_bytes_per_s", (("nvme_bytes_per_s",), ("nvme_read_bytes_per_s",))),
        ("speculative_speedup", (("speculative", "speedup_vs_standard"), ("speculative_speedup",))),
        ("speculative_avg_k", (("speculative", "avg_k_adaptive"), ("speculative_avg_k",))),
    ]:
        val = _as_nonneg_float(_lookup(sim_data, *paths))
        if val is not None:
            payload[target_key] = val

    ttft_ms = _as_nonneg_float(_lookup(sim_data, ("ttft_ms",)))
    if ttft_ms is not None:
        payload["ttft_s"] = ttft_ms / 1000.0
    elif (ttft_s := _as_nonneg_float(_lookup(sim_data, ("ttft_s",)))) is not None:
        payload["ttft_s"] = ttft_s

    # Fallback if only legacy `nvme_throughput_mb_s` (MiB/s) or decimal MB/s is present.
    if "nvme_read_bytes_per_s" not in payload:
        mb_dec = _as_nonneg_float(_lookup(sim_data, ("nvme_throughput_mb_s_decimal",)))
        mib_s = _as_nonneg_float(_lookup(sim_data, ("nvme_throughput_mib_s",)))
        legacy_mb = _as_nonneg_float(_lookup(sim_data, ("nvme_throughput_mb_s",)))
        if mb_dec is not None:
            payload["nvme_read_bytes_per_s"] = mb_dec * 1_000_000.0
        elif mib_s is not None:
            payload["nvme_read_bytes_per_s"] = mib_s * 1_048_576.0
        elif legacy_mb is not None:
            payload["nvme_read_bytes_per_s"] = legacy_mb * 1_048_576.0

    for target_key, paths in [
        ("vram_hit_ratio", (("vram_hit_ratio",), ("cache", "vram_hit_ratio"), ("vram_hit_rate",), ("cache", "vram_hit_rate"))),
        ("ram_hit_ratio", (("ram_hit_ratio",), ("cache", "ram_hit_ratio"), ("ram_hit_rate",), ("cache", "ram_hit_rate"))),
        ("nvme_hit_ratio", (("nvme_miss_ratio",), ("cache", "nvme_miss_ratio"), ("nvme_hit_ratio",), ("nvme_miss_rate",), ("cache", "nvme_miss_rate"))),
        ("worst_layer_miss_ratio", (("cache", "worst_layer_miss_ratio"), ("worst_layer_miss_ratio",), ("cache", "worst_layer_miss_rate"), ("worst_layer_miss_rate",))),
        ("nvme_prefetch_byte_ratio", (("cache", "nvme_prefetch_byte_ratio"), ("cache", "nvme_prefetch_byte_fraction"))),
        ("prefetch_accuracy_ratio", (("prefetch", "accuracy_ratio"), ("prefetch", "accuracy"))),
        ("prefetch_coverage_ratio", (("prefetch", "coverage_ratio"), ("prefetch", "coverage"))),
        ("kv_vram_hit_ratio", (("kv", "vram_hit_ratio"), ("kv", "vram_hit_rate"))),
        ("kv_ram_hit_ratio", (("kv", "ram_hit_ratio"), ("kv", "ram_hit_rate"))),
        ("kv_nvme_hit_ratio", (("kv", "nvme_miss_ratio"), ("kv", "nvme_hit_ratio"), ("kv", "nvme_miss_rate"))),
        ("kv_worst_layer_miss_ratio", (("kv", "worst_layer_miss_ratio"), ("kv", "worst_layer_miss_rate"))),
    ]:
        val = _as_nonneg_float(_lookup(sim_data, *paths))
        if val is not None:
            payload[target_key] = _clamp_ratio(val)

    for target_key, paths in [
        ("vram_requests_total", (("cache", "vram_hits"),)),
        ("ram_requests_total", (("cache", "ram_hits"),)),
        ("nvme_requests_total", (("cache", "nvme_misses"),)),
        ("worst_layer_id", (("cache", "worst_layer_id"), ("worst_layer_id",))),
        ("max_layer_misses", (("cache", "max_layer_misses"), ("max_layer_misses",))),
        ("total_layer_count", (("cache", "total_layer_count"),)),
        ("tail_stall_evictions_avoided", (("cache", "tail_stall_evictions_avoided"),)),
        ("nvme_bytes_read_total", (("cache", "bytes_read_nvme"),)),
        ("nvme_bytes_read_demand_total", (("cache", "bytes_read_nvme_demand"),)),
        ("nvme_bytes_read_prefetch_total", (("cache", "bytes_read_nvme_prefetch"),)),
        ("nvme_prefetch_reads_total", (("cache", "nvme_prefetch_reads"),)),
        ("prefetch_hits_total", (("prefetch", "useful_hits"),)),
        ("prefetch_late_total", (("prefetch", "late_hits"),)),
        ("prefetch_wasted_total", (("prefetch", "wasted_prefetches"),)),
        ("prefetch_expired_total", (("prefetch", "expired_inflight"),)),
        ("kv_vram_requests_total", (("kv", "vram_hits"),)),
        ("kv_ram_requests_total", (("kv", "ram_hits"),)),
        ("kv_nvme_requests_total", (("kv", "nvme_misses"),)),
        ("kv_pages_evicted_total", (("kv", "evictions_total"),)),
        ("kv_prefill_warmed_pages_total", (("kv", "prefill_warmed_pages"),)),
        ("kv_prefill_warm_hits_total", (("kv", "prefill_warm_hits"),)),
        ("kv_worst_layer_id", (("kv", "worst_layer_id"),)),
        ("kv_vram_used_bytes", (("kv", "vram_used_bytes"),)),
        ("kv_ram_used_bytes", (("kv", "ram_used_bytes"),)),
        ("kv_vram_budget_bytes", (("kv", "vram_budget_bytes"), ("shared_pool", "kv_vram_bytes"))),
        ("kv_ram_budget_bytes", (("kv", "ram_budget_bytes"), ("shared_pool", "kv_ram_bytes"))),
        ("kv_bytes_read_nvme_demand_total", (("kv", "bytes_read_nvme_demand"),)),
        ("kv_bytes_read_nvme_prefill_total", (("kv", "bytes_read_nvme_prefill"),)),
        ("kv_sub_page_amplification_bytes_total", (("kv", "sub_page_amplification_bytes"),)),
        ("moe_vram_budget_bytes", (("shared_pool", "moe_vram_bytes"), ("vram_budget_bytes",))),
        ("moe_ram_budget_bytes", (("shared_pool", "moe_ram_bytes"), ("ram_budget_bytes",))),
    ]:
        ival = _as_nonneg_int(_lookup(sim_data, *paths))
        if ival is not None:
            payload[target_key] = ival

    # Synthesize kv_pages_evicted_total if only split vram/ram evictions were emitted.
    if "kv_pages_evicted_total" not in payload:
        ev_v = _as_nonneg_int(_lookup(sim_data, ("kv", "evictions_vram")))
        ev_r = _as_nonneg_int(_lookup(sim_data, ("kv", "evictions_ram")))
        if ev_v is not None or ev_r is not None:
            payload["kv_pages_evicted_total"] = (ev_v or 0) + (ev_r or 0)

    # Synthesize nvme_prefetch_byte_ratio if byte counters are present without explicit ratio.
    if "nvme_prefetch_byte_ratio" not in payload:
        tot_b = payload.get("nvme_bytes_read_total")
        pf_b = payload.get("nvme_bytes_read_prefetch_total")
        if isinstance(tot_b, int) and tot_b > 0 and isinstance(pf_b, int):
            payload["nvme_prefetch_byte_ratio"] = _clamp_ratio(pf_b / tot_b)

    return payload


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
            "# HELP emoe_nvme_bytes_read_total Total NVMe bytes read split by demand vs prefetch.",
            "# TYPE emoe_nvme_bytes_read_total counter",
            f'emoe_nvme_bytes_read_total{{kind="all"}} {m.nvme_bytes_read_total}',
            f'emoe_nvme_bytes_read_total{{kind="demand"}} {m.nvme_bytes_read_demand_total}',
            f'emoe_nvme_bytes_read_total{{kind="prefetch"}} {m.nvme_bytes_read_prefetch_total}',
            "# HELP emoe_nvme_prefetch_reads_total Total speculative NVMe prefetch reads issued.",
            "# TYPE emoe_nvme_prefetch_reads_total counter",
            f"emoe_nvme_prefetch_reads_total {m.nvme_prefetch_reads_total}",
            "# HELP emoe_nvme_prefetch_byte_ratio Fraction of NVMe bytes issued by speculative prefetch.",
            "# TYPE emoe_nvme_prefetch_byte_ratio gauge",
            f"emoe_nvme_prefetch_byte_ratio {_fmt_float(m.nvme_prefetch_byte_ratio)}",
            "# HELP emoe_worst_layer_miss_ratio Worst per-layer expert cache miss ratio (0..1).",
            "# TYPE emoe_worst_layer_miss_ratio gauge",
            f"emoe_worst_layer_miss_ratio {_fmt_float(m.worst_layer_miss_ratio)}",
            "# HELP emoe_worst_layer_id Layer index exhibiting the highest miss ratio.",
            "# TYPE emoe_worst_layer_id gauge",
            f"emoe_worst_layer_id {m.worst_layer_id}",
            "# HELP emoe_max_layer_misses Maximum NVMe miss count observed on any single layer.",
            "# TYPE emoe_max_layer_misses gauge",
            f"emoe_max_layer_misses {m.max_layer_misses}",
            "# HELP emoe_total_layer_count Number of layers with at least one expert access.",
            "# TYPE emoe_total_layer_count gauge",
            f"emoe_total_layer_count {m.total_layer_count}",
            "# HELP emoe_tail_stall_evictions_avoided_total VRAM evictions steered away from spiking layers.",
            "# TYPE emoe_tail_stall_evictions_avoided_total counter",
            f"emoe_tail_stall_evictions_avoided_total {m.tail_stall_evictions_avoided}",
            "# HELP emoe_layer_stall_p99_microseconds P99 per-layer stall latency in microseconds.",
            "# TYPE emoe_layer_stall_p99_microseconds gauge",
            f"emoe_layer_stall_p99_microseconds {_fmt_float(m.p99_layer_stall_us)}",
            "# HELP emoe_kv_cache_tier_hit_ratio Hit ratio per KV-cache tier (VRAM/RAM/NVMe).",
            "# TYPE emoe_kv_cache_tier_hit_ratio gauge",
            f'emoe_kv_cache_tier_hit_ratio{{tier="vram"}} {_fmt_float(m.kv_vram_hit_ratio)}',
            f'emoe_kv_cache_tier_hit_ratio{{tier="ram"}} {_fmt_float(m.kv_ram_hit_ratio)}',
            f'emoe_kv_cache_tier_hit_ratio{{tier="nvme"}} {_fmt_float(m.kv_nvme_hit_ratio)}',
            "# HELP emoe_kv_cache_requests_total Total KV page requests served by each tier.",
            "# TYPE emoe_kv_cache_requests_total counter",
            f'emoe_kv_cache_requests_total{{tier="vram"}} {m.kv_vram_requests_total}',
            f'emoe_kv_cache_requests_total{{tier="ram"}} {m.kv_ram_requests_total}',
            f'emoe_kv_cache_requests_total{{tier="nvme"}} {m.kv_nvme_requests_total}',
            "# HELP emoe_kv_pages_evicted_total Total 4 KiB KV pages evicted across tiers.",
            "# TYPE emoe_kv_pages_evicted_total counter",
            f"emoe_kv_pages_evicted_total {m.kv_pages_evicted_total}",
            "# HELP emoe_kv_prefill_warmed_pages_total Total KV pages warmed during prefill.",
            "# TYPE emoe_kv_prefill_warmed_pages_total counter",
            f"emoe_kv_prefill_warmed_pages_total {m.kv_prefill_warmed_pages_total}",
            "# HELP emoe_kv_prefill_warm_hits_total Total hits against prefill-warmed KV pages.",
            "# TYPE emoe_kv_prefill_warm_hits_total counter",
            f"emoe_kv_prefill_warm_hits_total {m.kv_prefill_warm_hits_total}",
            "# HELP emoe_kv_worst_layer_miss_ratio Worst per-layer KV cache miss ratio (0..1).",
            "# TYPE emoe_kv_worst_layer_miss_ratio gauge",
            f"emoe_kv_worst_layer_miss_ratio {_fmt_float(m.kv_worst_layer_miss_ratio)}",
            "# HELP emoe_kv_worst_layer_id Layer index exhibiting the highest KV miss ratio.",
            "# TYPE emoe_kv_worst_layer_id gauge",
            f"emoe_kv_worst_layer_id {m.kv_worst_layer_id}",
            "# HELP emoe_kv_bytes_read_nvme_total Total KV NVMe bytes read split by demand vs prefill.",
            "# TYPE emoe_kv_bytes_read_nvme_total counter",
            f'emoe_kv_bytes_read_nvme_total{{kind="demand"}} {m.kv_bytes_read_nvme_demand_total}',
            f'emoe_kv_bytes_read_nvme_total{{kind="prefill"}} {m.kv_bytes_read_nvme_prefill_total}',
            "# HELP emoe_kv_sub_page_amplification_bytes_total Sub-4KiB KV read amplification bytes.",
            "# TYPE emoe_kv_sub_page_amplification_bytes_total counter",
            f"emoe_kv_sub_page_amplification_bytes_total {m.kv_sub_page_amplification_bytes_total}",
            "# HELP emoe_pool_budget_bytes Shared VRAM/RAM pool budget allocation between MoE and KV.",
            "# TYPE emoe_pool_budget_bytes gauge",
            f'emoe_pool_budget_bytes{{pool="moe",tier="vram"}} {m.moe_vram_budget_bytes}',
            f'emoe_pool_budget_bytes{{pool="moe",tier="ram"}} {m.moe_ram_budget_bytes}',
            f'emoe_pool_budget_bytes{{pool="kv",tier="vram"}} {m.kv_vram_budget_bytes}',
            f'emoe_pool_budget_bytes{{pool="kv",tier="ram"}} {m.kv_ram_budget_bytes}',
            "# HELP emoe_kv_used_bytes Resident KV page bytes per tier.",
            "# TYPE emoe_kv_used_bytes gauge",
            f'emoe_kv_used_bytes{{tier="vram"}} {m.kv_vram_used_bytes}',
            f'emoe_kv_used_bytes{{tier="ram"}} {m.kv_ram_used_bytes}',
            "# HELP emoe_nvme_read_latency_microseconds NVMe read latency quantiles in microseconds.",
            "# TYPE emoe_nvme_read_latency_microseconds gauge",
            f'emoe_nvme_read_latency_microseconds{{quantile="0.5"}} {_fmt_float(m.nvme_latency_p50_us)}',
            f'emoe_nvme_read_latency_microseconds{{quantile="0.95"}} {_fmt_float(m.nvme_latency_p95_us)}',
            f'emoe_nvme_read_latency_microseconds{{quantile="0.99"}} {_fmt_float(m.nvme_latency_p99_us)}',
            "# HELP emoe_nvme_queue_depth Observed in-flight NVMe I/O queue depth.",
            "# TYPE emoe_nvme_queue_depth gauge",
            f"emoe_nvme_queue_depth {_fmt_float(m.nvme_queue_depth)}",
            "# HELP emoe_prefetch_accuracy_ratio Fraction of prefetched expert slabs consumed.",
            "# TYPE emoe_prefetch_accuracy_ratio gauge",
            f"emoe_prefetch_accuracy_ratio {_fmt_float(m.prefetch_accuracy_ratio)}",
            "# HELP emoe_prefetch_coverage_ratio Fraction of expert activations covered by prefetch.",
            "# TYPE emoe_prefetch_coverage_ratio gauge",
            f"emoe_prefetch_coverage_ratio {_fmt_float(m.prefetch_coverage_ratio)}",
            "# HELP emoe_prefetch_hits_total Total prefetched expert slabs consumed.",
            "# TYPE emoe_prefetch_hits_total counter",
            f"emoe_prefetch_hits_total {m.prefetch_hits_total}",
            "# HELP emoe_prefetch_late_total Total prefetched expert slabs arriving after demand.",
            "# TYPE emoe_prefetch_late_total counter",
            f"emoe_prefetch_late_total {m.prefetch_late_total}",
            "# HELP emoe_prefetch_wasted_total Total prefetched expert slabs evicted unused.",
            "# TYPE emoe_prefetch_wasted_total counter",
            f"emoe_prefetch_wasted_total {m.prefetch_wasted_total}",
            "# HELP emoe_prefetch_expired_total Total stale inflight prefetches expired on skip/rollback.",
            "# TYPE emoe_prefetch_expired_total counter",
            f"emoe_prefetch_expired_total {m.prefetch_expired_total}",
            "# HELP emoe_speculative_speedup Ratio of cache-aware speculative decode speed vs baseline.",
            "# TYPE emoe_speculative_speedup gauge",
            f"emoe_speculative_speedup {_fmt_float(m.speculative_speedup)}",
            "# HELP emoe_speculative_avg_k Mean speculative draft depth K.",
            "# TYPE emoe_speculative_avg_k gauge",
            f"emoe_speculative_avg_k {_fmt_float(m.speculative_avg_k)}",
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
