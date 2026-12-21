"""Benchmark matrix execution, summary statistics, and optional telemetry push."""

from __future__ import annotations

import json
import math
import statistics
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from .adapters import (
    BackendTarget,
    TrialResult,
    default_targets,
    run_emoe_sim_trial,
    run_http_sse_trial,
    run_mock_trial,
)

SCHEMA_VERSION = 1
DEFAULT_PROMPTS = [
    "Explain why 4096-byte slab alignment improves O_DIRECT NVMe reads for MoE inference.",
    "Summarize the trade-off between VRAM pinning and LRU eviction in a 3-tier expert cache.",
]


@dataclass(frozen=True)
class BackendSummary:
    """Aggregated statistics across timed runs for one backend."""

    backend: str
    model: str
    source: str
    runs: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    vram_hit_ratio: float
    ram_hit_ratio: float
    nvme_hit_ratio: float
    nvme_throughput_mb_s: float
    speculative_speedup: float
    errors: list[str]
    nvme_read_bytes_per_s: float | None = None


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile matching standard p50/p95 definitions."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_trials(
    target: BackendTarget,
    trials: list[TrialResult],
    errors: list[str],
) -> BackendSummary:
    """Aggregate TrialResult samples into a single BackendSummary."""
    if not trials:
        return BackendSummary(
            backend=target.backend,
            model=target.model,
            source="error",
            runs=0,
            ttft_p50_ms=0.0,
            ttft_p95_ms=0.0,
            prefill_tok_s=0.0,
            decode_tok_s=0.0,
            vram_hit_ratio=0.0,
            ram_hit_ratio=0.0,
            nvme_hit_ratio=0.0,
            nvme_throughput_mb_s=0.0,
            speculative_speedup=1.0,
            errors=errors,
        )

    ttft_ms_values = [t.ttft_s * 1000.0 for t in trials]
    explicit_bps_values = [t.nvme_bytes_per_s for t in trials if t.nvme_bytes_per_s is not None]
    if len(explicit_bps_values) == len(trials):
        mean_bps = float(statistics.mean(explicit_bps_values))
        mean_mb_s = mean_bps / 1_000_000.0
    else:
        mean_mb_s = float(statistics.mean(t.nvme_throughput_mb_s for t in trials))
        mean_bps = mean_mb_s * 1_000_000.0

    return BackendSummary(
        backend=target.backend,
        model=trials[0].model,
        source=trials[0].source,
        runs=len(trials),
        ttft_p50_ms=round(percentile(ttft_ms_values, 50.0), 2),
        ttft_p95_ms=round(percentile(ttft_ms_values, 95.0), 2),
        prefill_tok_s=round(statistics.mean(t.prefill_tok_s for t in trials), 2),
        decode_tok_s=round(statistics.mean(t.decode_tok_s for t in trials), 2),
        vram_hit_ratio=round(statistics.mean(t.vram_hit_ratio for t in trials), 4),
        ram_hit_ratio=round(statistics.mean(t.ram_hit_ratio for t in trials), 4),
        nvme_hit_ratio=round(statistics.mean(t.nvme_hit_ratio for t in trials), 4),
        nvme_throughput_mb_s=round(mean_mb_s, 1),
        speculative_speedup=round(statistics.mean(t.speculative_speedup for t in trials), 3),
        errors=errors,
        nvme_read_bytes_per_s=round(mean_bps, 1),
    )


def _execute_trial(
    target: BackendTarget,
    prompt: str,
    *,
    max_tokens: int,
    run_index: int,
    mock: bool,
    base_url: str,
    emoe_bin: str | None,
) -> TrialResult:
    if mock or target.kind == "mock":
        return run_mock_trial(target, prompt, max_tokens=max_tokens, run_index=run_index)
    if target.kind == "emoe-sim":
        if not emoe_bin:
            raise RuntimeError("emoe binary path not provided (--emoe-bin)")
        return run_emoe_sim_trial(target, prompt, emoe_bin=emoe_bin, max_tokens=max_tokens)
    return run_http_sse_trial(target, prompt, base_url=base_url, max_tokens=max_tokens)


def push_telemetry(telemetry_url: str, summary: BackendSummary) -> bool:
    """Best-effort POST of a backend summary to emoe-telemetry `/ingest`."""
    nvme_bps = (
        summary.nvme_read_bytes_per_s
        if summary.nvme_read_bytes_per_s is not None
        else summary.nvme_throughput_mb_s * 1_000_000.0
    )
    payload = {
        "active_model": summary.model,
        "active_backend": summary.backend,
        "decode_tok_s": summary.decode_tok_s,
        "prefill_tok_s": summary.prefill_tok_s,
        "ttft_s": summary.ttft_p50_ms / 1000.0,
        "vram_hit_ratio": summary.vram_hit_ratio,
        "ram_hit_ratio": summary.ram_hit_ratio,
        "nvme_hit_ratio": summary.nvme_hit_ratio,
        "nvme_read_bytes_per_s": nvme_bps,
        "speculative_speedup": summary.speculative_speedup,
    }
    req = urllib.request.Request(
        telemetry_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            status_code: int = getattr(resp, "status", 0)
            return 200 <= status_code < 300
    except OSError:
        return False


def run_benchmark_matrix(
    *,
    targets: list[BackendTarget] | None = None,
    prompts: list[str] | None = None,
    max_tokens: int = 128,
    warmup: int = 1,
    runs: int = 3,
    mock: bool = False,
    base_url: str = "http://127.0.0.1:8080",
    emoe_bin: str | None = None,
    telemetry_url: str | None = None,
) -> dict[str, Any]:
    """Execute warmup + timed runs across all targets and return a schema-v1 report."""
    active_targets = targets if targets is not None else default_targets()
    active_prompts = prompts if prompts else list(DEFAULT_PROMPTS)

    summaries: list[BackendSummary] = []
    all_trials: list[dict[str, Any]] = []

    for target in active_targets:
        errors: list[str] = []
        trials: list[TrialResult] = []

        for w in range(max(0, warmup)):
            prompt = active_prompts[w % len(active_prompts)]
            try:
                _execute_trial(
                    target,
                    prompt,
                    max_tokens=max_tokens,
                    run_index=w,
                    mock=mock,
                    base_url=base_url,
                    emoe_bin=emoe_bin,
                )
            except Exception as exc:
                errors.append(f"warmup[{w}]: {exc}")

        for r in range(max(1, runs)):
            prompt = active_prompts[r % len(active_prompts)]
            try:
                result = _execute_trial(
                    target,
                    prompt,
                    max_tokens=max_tokens,
                    run_index=r,
                    mock=mock,
                    base_url=base_url,
                    emoe_bin=emoe_bin,
                )
                trials.append(result)
                all_trials.append(asdict(result))
            except Exception as exc:
                errors.append(f"run[{r}]: {exc}")

        summary = summarize_trials(target, trials, errors)
        summaries.append(summary)
        if telemetry_url and summary.runs > 0:
            push_telemetry(telemetry_url, summary)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "mock": mock,
        "config": {
            "base_url": base_url,
            "max_tokens": max_tokens,
            "warmup": warmup,
            "runs": runs,
            "num_prompts": len(active_prompts),
            "emoe_bin": emoe_bin,
        },
        "results": [asdict(s) for s in summaries],
        "trials": all_trials,
    }
