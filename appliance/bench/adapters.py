"""Backend adapters for HTTP OpenAI SSE, `emoe sim --json`, and deterministic mock mode."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BackendTarget:
    """One backend/model entry in a benchmark matrix."""

    backend: str
    model: str
    kind: str  # "http" | "emoe-sim" | "mock"
    workload: str = "zipf-markov"


@dataclass(frozen=True)
class TrialResult:
    """Metrics recorded from a single timed benchmark trial."""

    backend: str
    model: str
    prompt: str
    ttft_s: float
    prefill_tok_s: float
    decode_tok_s: float
    tokens_generated: int
    total_s: float
    vram_hit_ratio: float
    ram_hit_ratio: float
    nvme_hit_ratio: float
    nvme_throughput_mb_s: float
    speculative_speedup: float
    source: str
    nvme_bytes_per_s: float | None = None


def default_targets() -> list[BackendTarget]:
    """Return the five standard appliance benchmark targets."""
    return [
        BackendTarget(backend="open-jet", model="qwen3.8-27b-megakernel", kind="http"),
        BackendTarget(backend="llama.cpp", model="deepseek-v4.1-flash-llamacpp", kind="http"),
        BackendTarget(backend="xolotl", model="deepseek-v4.1-flash-552b", kind="http"),
        BackendTarget(backend="colibri", model="glm-5.2-744b-colibri", kind="http"),
        BackendTarget(backend="emoe", model="emoe-sim-prototype", kind="emoe-sim"),
    ]


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(round(value))


def _clamp_ratio(value: float) -> float:
    return max(0.0, min(1.0, value))


def parse_sse_stream(
    lines: Iterable[str | bytes],
    *,
    start_time: float,
    clock: Callable[[], float] = time.monotonic,
    prompt_tokens_est: int = 32,
) -> dict[str, Any]:
    """Parse an OpenAI-compatible Server-Sent Events stream into timing stats.

    Handles `data: {...}` chunks, ignores keep-alive comments/blank lines, stops at
    `data: [DONE]`, and extracts optional `timings` / `emoe_stats` extensions.
    """
    first_token_time: float | None = None
    chunks_with_text = 0
    completion_tokens: int | None = None
    prompt_tokens = prompt_tokens_est
    timings: dict[str, Any] = {}
    cache_stats: dict[str, Any] = {}

    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if not stripped.startswith("data:"):
            continue
        payload_text = stripped[5:].strip()
        if payload_text == "[DONE]":
            break
        try:
            event = json.loads(payload_text)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        if isinstance(event.get("timings"), dict):
            timings.update(event["timings"])
        if isinstance(event.get("emoe_stats"), dict):
            cache_stats.update(event["emoe_stats"])

        usage = event.get("usage")
        if isinstance(usage, dict):
            if "completion_tokens" in usage:
                completion_tokens = _safe_int(usage["completion_tokens"])
            if "prompt_tokens" in usage:
                prompt_tokens = max(1, _safe_int(usage["prompt_tokens"], prompt_tokens))

        choices = event.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                delta = first_choice.get("delta")
                text_piece = ""
                if isinstance(delta, dict):
                    content = delta.get("content")
                    if isinstance(content, str):
                        text_piece = content
                elif isinstance(first_choice.get("text"), str):
                    text_piece = first_choice["text"]
                if text_piece:
                    if first_token_time is None:
                        first_token_time = clock()
                    chunks_with_text += 1

    end_time = clock()
    total_s = max(1e-6, end_time - start_time)
    if first_token_time is None:
        first_token_time = end_time
    ttft_s = max(1e-6, first_token_time - start_time)
    decode_s = max(1e-6, end_time - first_token_time)

    tokens_gen = completion_tokens if completion_tokens is not None else chunks_with_text
    if "predicted_per_second" in timings:
        decode_tok_s = _safe_float(timings["predicted_per_second"])
    elif tokens_gen > 1:
        decode_tok_s = (tokens_gen - 1) / decode_s
    elif tokens_gen == 1:
        decode_tok_s = 1.0 / total_s
    else:
        decode_tok_s = 0.0

    if "prompt_per_second" in timings:
        prefill_tok_s = _safe_float(timings["prompt_per_second"])
    else:
        prefill_tok_s = prompt_tokens / ttft_s

    return {
        "ttft_s": ttft_s,
        "total_s": total_s,
        "prefill_tok_s": max(0.0, prefill_tok_s),
        "decode_tok_s": max(0.0, decode_tok_s),
        "tokens_generated": max(0, tokens_gen),
        "vram_hit_ratio": _clamp_ratio(_safe_float(cache_stats.get("vram_hit_ratio"), 0.0)),
        "ram_hit_ratio": _clamp_ratio(_safe_float(cache_stats.get("ram_hit_ratio"), 0.0)),
        "nvme_hit_ratio": _clamp_ratio(_safe_float(cache_stats.get("nvme_hit_ratio"), 0.0)),
        "nvme_throughput_mb_s": max(0.0, _safe_float(cache_stats.get("nvme_throughput_mb_s"), 0.0)),
        "speculative_speedup": max(0.0, _safe_float(cache_stats.get("speculative_speedup"), 1.0)),
    }


def run_http_sse_trial(
    target: BackendTarget,
    prompt: str,
    *,
    base_url: str,
    max_tokens: int,
    timeout_s: float = 180.0,
) -> TrialResult:
    """Issue a streaming `/v1/chat/completions` request against llama-swap."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": target.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    prompt_tokens_est = max(1, len(prompt.split()))
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        stats = parse_sse_stream(resp, start_time=start, prompt_tokens_est=prompt_tokens_est)

    return TrialResult(
        backend=target.backend,
        model=target.model,
        prompt=prompt,
        ttft_s=stats["ttft_s"],
        prefill_tok_s=stats["prefill_tok_s"],
        decode_tok_s=stats["decode_tok_s"],
        tokens_generated=stats["tokens_generated"],
        total_s=stats["total_s"],
        vram_hit_ratio=stats["vram_hit_ratio"],
        ram_hit_ratio=stats["ram_hit_ratio"],
        nvme_hit_ratio=stats["nvme_hit_ratio"],
        nvme_throughput_mb_s=stats["nvme_throughput_mb_s"],
        speculative_speedup=stats["speculative_speedup"],
        source="http-sse",
    )


def _lookup_float(data: dict[str, Any], *paths: tuple[str, ...], default: float = 0.0) -> float:
    for path in paths:
        cur: Any = data
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and not isinstance(cur, bool) and isinstance(cur, (int, float)):
            return float(cur)
    return default


def parse_emoe_sim_json(
    raw_json: str,
    target: BackendTarget,
    prompt: str,
) -> TrialResult:
    """Parse `emoe sim --json` output into a TrialResult.

    Accepts both flat summary keys and nested `cache`/`timing`/`speculative`/`io`
    sections so the harness remains resilient to minor schema evolutions.
    """
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from `emoe sim --json`")

    decode_tok_s = _lookup_float(
        data,
        ("decode_tok_s",),
        ("tokens_per_second",),
        ("timing", "decode_tok_s"),
        ("speculative", "adaptive_tok_s"),
        default=0.0,
    )
    prefill_tok_s = _lookup_float(
        data,
        ("prefill_tok_s",),
        ("timing", "prefill_tok_s"),
        default=decode_tok_s * 6.0 if decode_tok_s > 0.0 else 0.0,
    )
    ttft_ms = _lookup_float(data, ("ttft_ms",), ("timing", "ttft_ms"), default=0.0)
    ttft_s = (
        ttft_ms / 1000.0
        if ttft_ms > 0.0
        else _lookup_float(data, ("ttft_s",), ("timing", "ttft_s"), default=0.05)
    )
    total_s = _lookup_float(data, ("total_s",), ("elapsed_ms",), default=0.0)
    if "elapsed_ms" in data and total_s > 0.0 and "total_s" not in data:
        total_s /= 1000.0
    tokens_gen = _safe_int(
        data.get("tokens_generated", data.get("num_tokens", data.get("tokens", 0))),
        0,
    )

    vram_hit = _clamp_ratio(
        _lookup_float(data, ("vram_hit_ratio",), ("cache", "vram_hit_rate"), ("cache", "vram_hit_ratio"))
    )
    ram_hit = _clamp_ratio(
        _lookup_float(data, ("ram_hit_ratio",), ("cache", "ram_hit_rate"), ("cache", "ram_hit_ratio"))
    )
    nvme_hit = _clamp_ratio(
        _lookup_float(data, ("nvme_hit_ratio",), ("cache", "nvme_miss_rate"), ("cache", "nvme_hit_ratio"))
    )
    # Prefer explicit byte-exact / decimal MB/s fields when emitted; stay backward
    # compatible with legacy `nvme_throughput_mb_s` (which older `emoe sim` emitted as MiB/s).
    nvme_bytes_per_s: float | None = None
    explicit_bps = _lookup_float(
        data,
        ("nvme_bytes_per_s",),
        ("bytes_per_s",),
        ("io", "nvme_bytes_per_s"),
        ("io", "bytes_per_s"),
        default=-1.0,
    )
    explicit_mb_decimal = _lookup_float(
        data,
        ("nvme_throughput_mb_s_decimal",),
        ("io", "nvme_throughput_mb_s_decimal"),
        default=-1.0,
    )
    explicit_mib = _lookup_float(
        data,
        ("nvme_throughput_mib_s",),
        ("io", "nvme_throughput_mib_s"),
        default=-1.0,
    )
    if explicit_bps >= 0.0:
        nvme_bytes_per_s = explicit_bps
        nvme_mb_s = explicit_bps / 1_000_000.0
    elif explicit_mb_decimal >= 0.0:
        nvme_mb_s = explicit_mb_decimal
        nvme_bytes_per_s = explicit_mb_decimal * 1_000_000.0
    elif explicit_mib >= 0.0:
        nvme_bytes_per_s = explicit_mib * 1_048_576.0
        nvme_mb_s = nvme_bytes_per_s / 1_000_000.0
    else:
        nvme_mb_s = max(
            0.0,
            _lookup_float(
                data,
                ("nvme_throughput_mb_s",),
                ("io", "nvme_throughput_mb_s"),
                ("cache", "nvme_mb_per_s"),
                default=0.0,
            ),
        )
        if nvme_mb_s == 0.0:
            nvme_gb_s = _lookup_float(data, ("nvme_gbps",), ("io", "nvme_gb_s"), default=0.0)
            nvme_mb_s = nvme_gb_s * 1000.0

    spec_speedup = max(
        0.0,
        _lookup_float(
            data,
            ("speculative_speedup",),
            ("speculative", "speedup_vs_standard"),
            ("speculative", "speedup_vs_naive_mtp"),
            default=1.0,
        ),
    )

    model_label = str(data.get("model", target.model))
    return TrialResult(
        backend=target.backend,
        model=model_label,
        prompt=prompt,
        ttft_s=max(0.0, ttft_s),
        prefill_tok_s=max(0.0, prefill_tok_s),
        decode_tok_s=max(0.0, decode_tok_s),
        tokens_generated=max(0, tokens_gen),
        total_s=max(0.0, total_s),
        vram_hit_ratio=vram_hit,
        ram_hit_ratio=ram_hit,
        nvme_hit_ratio=nvme_hit,
        nvme_throughput_mb_s=nvme_mb_s,
        speculative_speedup=spec_speedup,
        source="emoe-sim",
        nvme_bytes_per_s=nvme_bytes_per_s,
    )


def run_emoe_sim_trial(
    target: BackendTarget,
    prompt: str,
    *,
    emoe_bin: str,
    max_tokens: int,
    timeout_s: float = 120.0,
) -> TrialResult:
    """Invoke `<emoe_bin> sim --json --tokens <n> --workload <w>`."""
    proc = subprocess.run(
        [emoe_bin, "sim", "--json", "--tokens", str(max_tokens), "--workload", target.workload],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=True,
    )
    return parse_emoe_sim_json(proc.stdout, target, prompt)


_MOCK_PROFILES: dict[str, dict[str, float]] = {
    "open-jet": {
        "ttft_s": 0.042,
        "prefill_tok_s": 2150.0,
        "decode_tok_s": 74.5,
        "vram_hit_ratio": 1.00,
        "ram_hit_ratio": 0.00,
        "nvme_hit_ratio": 0.00,
        "nvme_throughput_mb_s": 0.0,
        "speculative_speedup": 1.00,
    },
    "llama.cpp": {
        "ttft_s": 0.480,
        "prefill_tok_s": 310.0,
        "decode_tok_s": 6.4,
        "vram_hit_ratio": 0.56,
        "ram_hit_ratio": 0.30,
        "nvme_hit_ratio": 0.14,
        "nvme_throughput_mb_s": 4200.0,
        "speculative_speedup": 0.89,
    },
    "xolotl": {
        "ttft_s": 0.320,
        "prefill_tok_s": 440.0,
        "decode_tok_s": 11.8,
        "vram_hit_ratio": 0.68,
        "ram_hit_ratio": 0.24,
        "nvme_hit_ratio": 0.08,
        "nvme_throughput_mb_s": 6150.0,
        "speculative_speedup": 1.12,
    },
    "colibri": {
        "ttft_s": 0.365,
        "prefill_tok_s": 395.0,
        "decode_tok_s": 10.6,
        "vram_hit_ratio": 0.64,
        "ram_hit_ratio": 0.27,
        "nvme_hit_ratio": 0.09,
        "nvme_throughput_mb_s": 6840.0,
        "speculative_speedup": 1.06,
    },
    "emoe": {
        "ttft_s": 0.295,
        "prefill_tok_s": 470.0,
        "decode_tok_s": 13.4,
        "vram_hit_ratio": 0.72,
        "ram_hit_ratio": 0.22,
        "nvme_hit_ratio": 0.06,
        "nvme_throughput_mb_s": 7120.0,
        "speculative_speedup": 1.24,
    },
}


def run_mock_trial(
    target: BackendTarget,
    prompt: str,
    *,
    max_tokens: int,
    run_index: int = 0,
) -> TrialResult:
    """Produce a deterministic RTX 4090 mock trial for local testing and demos."""
    base = _MOCK_PROFILES.get(
        target.backend,
        {
            "ttft_s": 0.400,
            "prefill_tok_s": 350.0,
            "decode_tok_s": 8.0,
            "vram_hit_ratio": 0.60,
            "ram_hit_ratio": 0.25,
            "nvme_hit_ratio": 0.15,
            "nvme_throughput_mb_s": 5000.0,
            "speculative_speedup": 1.00,
        },
    )
    # Small deterministic run-to-run jitter so p50/p95 math is exercised.
    jitter = 1.0 + ((run_index % 3) - 1) * 0.025
    ttft_s = base["ttft_s"] * jitter
    decode_tok_s = base["decode_tok_s"] / jitter
    total_s = ttft_s + (max_tokens / max(decode_tok_s, 0.1))
    return TrialResult(
        backend=target.backend,
        model=target.model,
        prompt=prompt,
        ttft_s=round(ttft_s, 4),
        prefill_tok_s=round(base["prefill_tok_s"] / jitter, 2),
        decode_tok_s=round(decode_tok_s, 2),
        tokens_generated=max_tokens,
        total_s=round(total_s, 4),
        vram_hit_ratio=base["vram_hit_ratio"],
        ram_hit_ratio=base["ram_hit_ratio"],
        nvme_hit_ratio=base["nvme_hit_ratio"],
        nvme_throughput_mb_s=round(base["nvme_throughput_mb_s"], 1),
        speculative_speedup=round(base["speculative_speedup"], 3),
        source="mock",
    )
