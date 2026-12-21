#!/usr/bin/env python3
"""Day-1 silicon calibration harness for RTX 4090 / NVMe appliances.

Pure Python stdlib (zero extra dependencies). Works on Linux/RTX 4090 hosts and
supports `--dry-run`, `--emit-default-profile`, and mocked unit tests on macOS.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Callable, Optional

SCHEMA_VERSION = 1
DEFAULT_QD_SWEEP = [16, 32, 64, 128, 256]
DEFAULT_PCIE_SIZES = [
    64 * 1024,
    256 * 1024,
    1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
    64 * 1024 * 1024,
]
CUDA_LIB_CANDIDATES = (
    "/opt/cuda/lib64/libcudart.so",
    "/usr/local/cuda/lib64/libcudart.so",
    "/usr/lib/libcudart.so",
    "/usr/lib/x86_64-linux-gnu/libcudart.so",
    "libcudart.so",
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMOE_BIN = ROOT / "engine" / "target" / "release" / "emoe"


def bytes_per_s_to_mb_s(bytes_per_s: float) -> float:
    """Convert bytes/s to decimal MB/s (10^6 bytes/s)."""
    return bytes_per_s / 1_000_000.0


def bytes_per_s_to_mib_s(bytes_per_s: float) -> float:
    """Convert bytes/s to binary MiB/s (2^20 bytes/s)."""
    return bytes_per_s / (1024.0 * 1024.0)


def bytes_per_s_to_gb_s(bytes_per_s: float) -> float:
    """Convert bytes/s to decimal GB/s (10^9 bytes/s)."""
    return bytes_per_s / 1_000_000_000.0


def mib_s_to_gb_s(mib_s: float) -> float:
    """Convert binary MiB/s (2^20 bytes/s) to decimal GB/s (10^9 bytes/s)."""
    return (mib_s * 1024.0 * 1024.0) / 1_000_000_000.0


def parse_positive_int_csv(raw: str, label: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            raise ValueError(f"empty entry in {label}: {raw!r}")
        v = int(s)
        if v <= 0:
            raise ValueError(f"{label} entries must be > 0 (got {v})")
        values.append(v)
    if not values:
        raise ValueError(f"{label} must contain at least one value")
    return values


def _require_finite_number(obj: dict[str, Any], key: str, ctx: str) -> float:
    if key not in obj:
        raise ValueError(f"{ctx}: missing required field '{key}'")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx}: field '{key}' must be numeric (got {type(val).__name__})")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{ctx}: field '{key}' must be finite")
    return fval


def _normalize_io_entry(entry: dict[str, Any], ctx: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError(f"{ctx}: expected object")
    if "bytes_per_s" in entry:
        bps = _require_finite_number(entry, "bytes_per_s", ctx)
    elif "throughput_mb_s" in entry:
        bps = _require_finite_number(entry, "throughput_mb_s", ctx) * 1_000_000.0
    elif "throughput_mib_s" in entry:
        bps = _require_finite_number(entry, "throughput_mib_s", ctx) * (1024.0 * 1024.0)
    else:
        raise ValueError(f"{ctx}: missing throughput field (bytes_per_s/throughput_mb_s/throughput_mib_s)")

    if bps < 0.0:
        raise ValueError(f"{ctx}: throughput must be >= 0")

    qd_raw = entry.get("queue_depth", 1)
    if isinstance(qd_raw, bool) or not isinstance(qd_raw, int) or qd_raw < 1:
        raise ValueError(f"{ctx}: queue_depth must be positive int (got {qd_raw!r})")

    lat_raw = entry.get("latency_us")
    if not isinstance(lat_raw, dict):
        raise ValueError(f"{ctx}: missing latency_us object")
    latency_us = {
        k: _require_finite_number(lat_raw, k, f"{ctx}.latency_us")
        for k in ("min_us", "mean_us", "p50_us", "p95_us", "p99_us", "p999_us", "max_us")
    }
    return {
        "backend": str(entry.get("backend", "unknown")),
        "mode": str(entry.get("mode", "seq")),
        "queue_depth": qd_raw,
        "direct_io": bool(entry.get("direct_io", False)),
        "pinned": bool(entry.get("pinned", False)),
        "iterations": int(entry.get("iterations", 0)),
        "bytes_read": int(entry.get("bytes_read", 0)),
        "elapsed_ms": float(entry.get("elapsed_ms", 0.0)),
        "bytes_per_s": bps,
        "throughput_mb_s": bytes_per_s_to_mb_s(bps),
        "throughput_mib_s": bytes_per_s_to_mib_s(bps),
        "throughput_gb_s": bytes_per_s_to_gb_s(bps),
        "iops": float(entry.get("iops", 0.0)),
        "latency_us": latency_us,
    }


def parse_bench_io_json(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Parse single-run or `--qd-sweep` JSON emitted by `emoe bench-io --json`."""
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, dict):
        raise ValueError("bench-io JSON root must be an object")

    if "results" in data:
        rows = data["results"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("bench-io sweep JSON must have non-empty 'results' list")
        results = [_normalize_io_entry(r, f"results[{i}]") for i, r in enumerate(rows)]
    else:
        results = [_normalize_io_entry(data, "bench-io")]

    peak = max(results, key=lambda r: r["bytes_per_s"])
    return {
        "backend": str(data.get("backend", peak["backend"])),
        "mode": str(data.get("mode", peak["mode"])),
        "direct_io": bool(data.get("direct_io", peak["direct_io"])),
        "pinned": bool(data.get("pinned", peak["pinned"])),
        "results": results,
        "peak": peak,
    }


def parse_bench_pcie_json(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Parse JSON emitted by `emoe bench-pcie --json`."""
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, dict):
        raise ValueError("bench-pcie JSON root must be an object")
    rows = data.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("bench-pcie JSON 'results' must be a list")
    parsed_rows = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"bench-pcie results[{i}] must be an object")
        bps = _require_finite_number(r, "bytes_per_s", f"bench-pcie.results[{i}]")
        parsed_rows.append(
            {
                "size_bytes": int(r.get("size_bytes", 0)),
                "memory_kind": str(r.get("memory_kind", "unknown")),
                "pinned": bool(r.get("pinned", False)),
                "bytes_per_s": bps,
                "throughput_mb_s": bytes_per_s_to_mb_s(bps),
                "throughput_mib_s": bytes_per_s_to_mib_s(bps),
                "throughput_gb_s": bytes_per_s_to_gb_s(bps),
            }
        )
    return {
        "probe_kind": str(data.get("probe_kind", "unknown")),
        "cuda_runtime_found": bool(data.get("cuda_runtime_found", False)),
        "cuda_h2d_available": bool(data.get("cuda_h2d_available", False)),
        "cuda_note": str(data.get("cuda_note", "")),
        "pin_succeeded": bool(data.get("pin_succeeded", False)),
        "pin_error": data.get("pin_error"),
        "results": parsed_rows,
    }


def parse_nvidia_smi_pcie(output: str) -> Optional[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.total --format=csv,noheader,nounits`."""
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue

        def _opt_int(tok: str) -> Optional[int]:
            m = re.search(r"\d+", tok)
            return int(m.group(0)) if m else None

        mem_mib = _opt_int(parts[5]) if len(parts) >= 6 else None
        return {
            "gpu_name": parts[0] or None,
            "pcie_link_gen_current": _opt_int(parts[1]),
            "pcie_link_gen_max": _opt_int(parts[2]),
            "pcie_link_width_current": _opt_int(parts[3]),
            "pcie_link_width_max": _opt_int(parts[4]),
            "memory_total_mib": mem_mib,
        }
    return None


def _default_cmd_runner(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out: {' '.join(cmd)}"


def collect_host_facts(
    runner: Callable[[list[str]], tuple[int, str, str]] = _default_cmd_runner,
) -> dict[str, Any]:
    """Collect non-invasive host calibration facts (works cleanly on Linux and macOS)."""
    uname = platform.uname()
    facts: dict[str, Any] = {
        "host_os": uname.system,
        "host_arch": uname.machine,
        "kernel": uname.release,
        "ulimit_memlock": None,
        "io_uring_disabled": None,
        "gpu": None,
    }

    rc, out, _ = runner(["sh", "-c", "ulimit -l"])
    if rc == 0 and out.strip():
        facts["ulimit_memlock"] = out.strip()

    if uname.system == "Linux":
        rc, out, _ = runner(["sysctl", "-n", "kernel.io_uring_disabled"])
        if rc == 0 and out.strip():
            facts["io_uring_disabled"] = out.strip()
        else:
            p = Path("/proc/sys/kernel/io_uring_disabled")
            if p.exists():
                facts["io_uring_disabled"] = p.read_text().strip()

    rc, out, _ = runner(
        [
            "nvidia-smi",
            "--query-gpu=name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc == 0 and out.strip():
        facts["gpu"] = parse_nvidia_smi_pcie(out)

    return facts


def probe_cuda_pcie_ctypes(
    sizes: list[int] = DEFAULT_PCIE_SIZES,
    iterations: int = 16,
    candidates: tuple[str, ...] = CUDA_LIB_CANDIDATES,
) -> dict[str, Any]:
    """Optional CUDA Runtime H2D DMA sweep via ctypes (`libcudart.so`).

    Gracefully returns `cuda_available=False` when CUDA is absent (e.g., macOS).
    """
    lib = None
    loaded_path = None
    for cand in candidates:
        if cand.startswith("/") and not Path(cand).exists():
            continue
        try:
            lib = ctypes.CDLL(cand)
            loaded_path = cand
            break
        except OSError:
            continue

    if lib is None:
        return {
            "cuda_available": False,
            "library": None,
            "reason": "libcudart.so not found on host; skipping CUDA H2D DMA probe",
            "peak_pinned_h2d_gb_s": None,
            "results": [],
        }

    # CUDA Runtime constants and minimal ctypes signatures
    cuda_host_alloc_default = 0
    cuda_host_register_default = 0
    cuda_memcpy_h2d = 1

    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    lib.cudaHostAlloc.restype = ctypes.c_int
    lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
    lib.cudaFreeHost.restype = ctypes.c_int
    lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.cudaHostRegister.restype = ctypes.c_int
    lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
    lib.cudaHostUnregister.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaEventCreate.restype = ctypes.c_int
    lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaEventDestroy.restype = ctypes.c_int
    lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cudaEventRecord.restype = ctypes.c_int
    lib.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaEventSynchronize.restype = ctypes.c_int
    lib.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    lib.cudaEventElapsedTime.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int

    def _chk(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{label} failed with cudaError_t={rc}")

    results: list[dict[str, Any]] = []
    peak_pinned_gb_s: Optional[float] = None

    ev_start = ctypes.c_void_p()
    ev_stop = ctypes.c_void_p()
    try:
        _chk(lib.cudaEventCreate(ctypes.byref(ev_start)), "cudaEventCreate(start)")
        _chk(lib.cudaEventCreate(ctypes.byref(ev_stop)), "cudaEventCreate(stop)")
        for sz in sizes:
            dev_ptr = ctypes.c_void_p()
            pinned_ptr = ctypes.c_void_p()
            registered_buf = None
            reg_ptr = None
            try:
                _chk(lib.cudaMalloc(ctypes.byref(dev_ptr), sz), f"cudaMalloc({sz})")
                _chk(
                    lib.cudaHostAlloc(ctypes.byref(pinned_ptr), sz, cuda_host_alloc_default),
                    f"cudaHostAlloc({sz})",
                )
                ctypes.memset(pinned_ptr, 0x5A, sz)

                # Warmup + timed pinned H2D
                _chk(lib.cudaMemcpyAsync(dev_ptr, pinned_ptr, sz, cuda_memcpy_h2d, None), "warmup pinned")
                _chk(lib.cudaStreamSynchronize(None), "stream sync warmup")
                _chk(lib.cudaEventRecord(ev_start, None), "event start")
                for _ in range(iterations):
                    _chk(lib.cudaMemcpyAsync(dev_ptr, pinned_ptr, sz, cuda_memcpy_h2d, None), "h2d pinned")
                _chk(lib.cudaEventRecord(ev_stop, None), "event stop")
                _chk(lib.cudaEventSynchronize(ev_stop), "event sync")
                ms = ctypes.c_float(0.0)
                _chk(lib.cudaEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop), "elapsed")
                elapsed_s = max(float(ms.value) / 1000.0, 1e-9)
                bps = (sz * iterations) / elapsed_s
                gb_s = bytes_per_s_to_gb_s(bps)
                results.append(
                    {
                        "size_bytes": sz,
                        "memory_kind": "cudaHostAlloc",
                        "iterations": iterations,
                        "elapsed_ms": float(ms.value),
                        "bytes_per_s": bps,
                        "throughput_mb_s": bytes_per_s_to_mb_s(bps),
                        "throughput_mib_s": bytes_per_s_to_mib_s(bps),
                        "throughput_gb_s": gb_s,
                    }
                )
                if peak_pinned_gb_s is None or gb_s > peak_pinned_gb_s:
                    peak_pinned_gb_s = gb_s

                # cudaHostRegister H2D
                registered_buf = (ctypes.c_ubyte * sz)()
                reg_ptr = ctypes.cast(registered_buf, ctypes.c_void_p)
                if lib.cudaHostRegister(reg_ptr, sz, cuda_host_register_default) == 0:
                    try:
                        _chk(lib.cudaMemcpyAsync(dev_ptr, reg_ptr, sz, cuda_memcpy_h2d, None), "warmup reg")
                        _chk(lib.cudaStreamSynchronize(None), "sync reg warmup")
                        _chk(lib.cudaEventRecord(ev_start, None), "event start reg")
                        for _ in range(iterations):
                            _chk(lib.cudaMemcpyAsync(dev_ptr, reg_ptr, sz, cuda_memcpy_h2d, None), "h2d reg")
                        _chk(lib.cudaEventRecord(ev_stop, None), "event stop reg")
                        _chk(lib.cudaEventSynchronize(ev_stop), "event sync reg")
                        ms_r = ctypes.c_float(0.0)
                        _chk(lib.cudaEventElapsedTime(ctypes.byref(ms_r), ev_start, ev_stop), "elapsed reg")
                        elapsed_sr = max(float(ms_r.value) / 1000.0, 1e-9)
                        bps_r = (sz * iterations) / elapsed_sr
                        gb_sr = bytes_per_s_to_gb_s(bps_r)
                        results.append(
                            {
                                "size_bytes": sz,
                                "memory_kind": "cudaHostRegister",
                                "iterations": iterations,
                                "elapsed_ms": float(ms_r.value),
                                "bytes_per_s": bps_r,
                                "throughput_mb_s": bytes_per_s_to_mb_s(bps_r),
                                "throughput_mib_s": bytes_per_s_to_mib_s(bps_r),
                                "throughput_gb_s": gb_sr,
                            }
                        )
                        if peak_pinned_gb_s is None or gb_sr > peak_pinned_gb_s:
                            peak_pinned_gb_s = gb_sr
                    finally:
                        lib.cudaHostUnregister(reg_ptr)
            finally:
                if pinned_ptr.value:
                    lib.cudaFreeHost(pinned_ptr)
                if dev_ptr.value:
                    lib.cudaFree(dev_ptr)
    except Exception as exc:  # noqa: BLE001 - report runtime probe error cleanly
        return {
            "cuda_available": False,
            "library": loaded_path,
            "reason": f"CUDA probe failed: {exc}",
            "peak_pinned_h2d_gb_s": peak_pinned_gb_s,
            "results": results,
        }
    finally:
        if ev_start.value:
            lib.cudaEventDestroy(ev_start)
        if ev_stop.value:
            lib.cudaEventDestroy(ev_stop)

    return {
        "cuda_available": True,
        "library": loaded_path,
        "reason": "ok",
        "peak_pinned_h2d_gb_s": peak_pinned_gb_s,
        "results": results,
    }


def default_rtx4090_profile(notes: Optional[list[str]] = None) -> dict[str, Any]:
    return build_hardware_profile(
        profile_name="rtx4090-default-reference",
        nvme_seq_bw_gbps=7.0,
        nvme_rand_bw_gbps=3.5,
        nvme_p50_latency_us=25.0,
        nvme_p95_latency_us=45.0,
        nvme_p99_latency_us=90.0,
        pcie_h2d_bw_gbps=25.0,
        vram_bw_gbps=1008.0,
        dense_layer_us=200.0,
        vram_expert_us=12.0,
        pcie_overhead_us=4.0,
        queue_depth=64,
        calibration_metadata={
            "source": "default-reference",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "host_os": None,
            "host_arch": None,
            "kernel": None,
            "gpu_name": "RTX 4090 (reference)",
            "pcie_link_gen": 4,
            "pcie_link_width": 16,
            "nvme_device": None,
            "io_backend": None,
            "direct_io": None,
            "pinned_staging": None,
            "ulimit_memlock": None,
            "io_uring_disabled": None,
            "cuda_available": False,
            "notes": list(notes or ["Default RTX 4090 reference profile (uncalibrated)"]),
        },
    )


def build_hardware_profile(
    *,
    profile_name: str,
    nvme_seq_bw_gbps: float,
    nvme_rand_bw_gbps: float,
    nvme_p50_latency_us: float,
    nvme_p95_latency_us: float,
    nvme_p99_latency_us: float,
    pcie_h2d_bw_gbps: float,
    vram_bw_gbps: float = 1008.0,
    dense_layer_us: float = 200.0,
    vram_expert_us: float = 12.0,
    pcie_overhead_us: float = 4.0,
    queue_depth: int = 64,
    calibration_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    profile = {
        "schema_version": SCHEMA_VERSION,
        "profile_name": profile_name,
        "nvme_seq_bw_gbps": round(float(nvme_seq_bw_gbps), 6),
        "nvme_rand_bw_gbps": round(float(nvme_rand_bw_gbps), 6),
        "nvme_p50_latency_us": round(float(nvme_p50_latency_us), 6),
        "nvme_p95_latency_us": round(float(nvme_p95_latency_us), 6),
        "nvme_p99_latency_us": round(float(nvme_p99_latency_us), 6),
        "pcie_h2d_bw_gbps": round(float(pcie_h2d_bw_gbps), 6),
        "vram_bw_gbps": round(float(vram_bw_gbps), 6),
        "dense_layer_us": round(float(dense_layer_us), 6),
        "vram_expert_us": round(float(vram_expert_us), 6),
        "pcie_overhead_us": round(float(pcie_overhead_us), 6),
        "queue_depth": int(queue_depth),
        "calibration_metadata": calibration_metadata or {"source": "calibrate_silicon.py", "notes": []},
    }
    return validate_hardware_profile(profile)


def validate_hardware_profile(profile: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(profile, dict):
        raise ValueError("hardware profile must be a JSON object")
    if profile.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {profile.get('schema_version')!r} (expected {SCHEMA_VERSION})"
        )
    name = profile.get("profile_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("profile_name must be a non-empty string")

    for k in ("nvme_seq_bw_gbps", "nvme_rand_bw_gbps", "pcie_h2d_bw_gbps", "vram_bw_gbps"):
        v = _require_finite_number(profile, k, "profile")
        if v <= 0.0:
            raise ValueError(f"{k} must be > 0 (got {v})")

    for k in (
        "nvme_p50_latency_us",
        "nvme_p95_latency_us",
        "nvme_p99_latency_us",
        "dense_layer_us",
        "vram_expert_us",
        "pcie_overhead_us",
    ):
        v = _require_finite_number(profile, k, "profile")
        if v < 0.0:
            raise ValueError(f"{k} must be >= 0 (got {v})")

    p50 = float(profile["nvme_p50_latency_us"])
    p95 = float(profile["nvme_p95_latency_us"])
    p99 = float(profile["nvme_p99_latency_us"])
    if p95 + 1e-9 < p50 or p99 + 1e-9 < p95:
        raise ValueError(f"NVMe latencies must satisfy p50 <= p95 <= p99 (got {p50}, {p95}, {p99})")

    qd = profile.get("queue_depth")
    if isinstance(qd, bool) or not isinstance(qd, int) or qd < 1:
        raise ValueError(f"queue_depth must be integer >= 1 (got {qd!r})")

    meta = profile.get("calibration_metadata")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("calibration_metadata must be an object")

    return profile


def plan_calibration_commands(
    *,
    emoe_bin: str,
    model_path: str,
    backend: str,
    qd_sweep: list[int],
    iterations: int,
    pin: bool,
    no_direct: bool,
    skip_pcie: bool,
) -> list[list[str]]:
    common = ["--model", model_path, "--backend", backend, "--json"]
    if pin:
        common.append("--pin")
    if no_direct:
        common.append("--no-direct")

    cmds = [
        [
            emoe_bin,
            "bench-io",
            *common,
            "--mode",
            "seq",
            "--iterations",
            str(iterations),
            "--qd-sweep",
            ",".join(str(q) for q in qd_sweep),
        ],
        [
            emoe_bin,
            "bench-io",
            *common,
            "--mode",
            "4k",
            "--queue-depth",
            "1",
            "--iterations",
            str(iterations),
        ],
        [
            emoe_bin,
            "bench-io",
            *common,
            "--mode",
            "rand",
            "--queue-depth",
            str(max(qd_sweep)),
            "--iterations",
            str(iterations),
        ],
    ]
    if not skip_pcie:
        cmds.append([emoe_bin, "bench-pcie", "--iterations", "16", "--json"])
    return cmds


def _run_json_cmd(
    cmd: list[str], runner: Callable[[list[str]], tuple[int, str, str]]
) -> dict[str, Any]:
    rc, out, err = runner(cmd)
    if rc != 0:
        raise RuntimeError(f"command failed (rc={rc}): {' '.join(cmd)}\n{err.strip()}")
    try:
        return json.loads(out.strip())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from {' '.join(cmd)}: {exc}\nstdout={out[:400]!r}") from exc


def run_calibration(
    args: argparse.Namespace,
    runner: Callable[[list[str]], tuple[int, str, str]] = _default_cmd_runner,
    cuda_probe: Callable[..., dict[str, Any]] = probe_cuda_pcie_ctypes,
) -> dict[str, Any]:
    if args.emit_default_profile:
        return default_rtx4090_profile()

    qd_sweep = parse_positive_int_csv(args.qd_sweep, "--qd-sweep")
    host_facts = collect_host_facts(runner=runner)
    gpu_info = host_facts.get("gpu") or {}
    backend = args.backend or ("io-uring" if host_facts["host_os"] == "Linux" else "posix-nocache")
    model_str = str(args.model) if args.model else "<model.emoe>"

    planned = plan_calibration_commands(
        emoe_bin=str(args.emoe_bin),
        model_path=model_str,
        backend=backend,
        qd_sweep=qd_sweep,
        iterations=args.iterations,
        pin=args.pin,
        no_direct=args.no_direct,
        skip_pcie=args.skip_pcie,
    )

    if args.dry_run:
        notes = [
            "dry-run: NVMe and CUDA probes were not executed; emitted reference profile values",
            f"planned_commands={len(planned)}",
        ]
        for c in planned:
            print(f"[dry-run] {' '.join(c)}", file=sys.stderr)
        prof = default_rtx4090_profile(notes=notes)
        prof["profile_name"] = args.profile_name or f"dry-run-{host_facts['host_os'].lower()}"
        prof["queue_depth"] = max(qd_sweep)
        prof["calibration_metadata"].update(
            {
                "source": "calibrate_silicon.py (dry-run)",
                "host_os": host_facts["host_os"],
                "host_arch": host_facts["host_arch"],
                "kernel": host_facts["kernel"],
                "gpu_name": gpu_info.get("gpu_name"),
                "pcie_link_gen": gpu_info.get("pcie_link_gen_current") or gpu_info.get("pcie_link_gen_max"),
                "pcie_link_width": gpu_info.get("pcie_link_width_current") or gpu_info.get("pcie_link_width_max"),
                "io_backend": backend,
                "direct_io": not args.no_direct and backend in ("io-uring", "o-direct"),
                "pinned_staging": bool(args.pin),
                "ulimit_memlock": host_facts["ulimit_memlock"],
                "io_uring_disabled": host_facts["io_uring_disabled"],
                "cuda_available": False,
            }
        )
        return validate_hardware_profile(prof)

    if not args.model:
        raise ValueError("--model <file.emoe> is required unless --dry-run or --emit-default-profile is set")

    seq_raw = _run_json_cmd(planned[0], runner)
    seq_parsed = parse_bench_io_json(seq_raw)
    peak_qd = int(seq_parsed["peak"]["queue_depth"])
    nvme_seq_gb_s = max(float(seq_parsed["peak"]["throughput_gb_s"]), 1e-6)

    lat4k_raw = _run_json_cmd(planned[1], runner)
    lat4k_parsed = parse_bench_io_json(lat4k_raw)
    lat = lat4k_parsed["peak"]["latency_us"]
    p50_us = float(lat["p50_us"])
    p95_us = max(float(lat["p95_us"]), p50_us)
    p99_us = max(float(lat["p99_us"]), p95_us)

    rand_cmd = [
        str(args.emoe_bin),
        "bench-io",
        "--model",
        model_str,
        "--backend",
        backend,
        "--json",
        *(["--pin"] if args.pin else []),
        *(["--no-direct"] if args.no_direct else []),
        "--mode",
        "rand",
        "--queue-depth",
        str(peak_qd),
        "--iterations",
        str(args.iterations),
    ]
    rand_parsed = parse_bench_io_json(_run_json_cmd(rand_cmd, runner))
    nvme_rand_gb_s = max(float(rand_parsed["peak"]["throughput_gb_s"]), 1e-6)

    notes: list[str] = []
    if not args.skip_pcie:
        pcie_parsed = parse_bench_pcie_json(_run_json_cmd(planned[3], runner))
        if pcie_parsed["pin_error"]:
            notes.append(str(pcie_parsed["pin_error"]))
    else:
        pcie_parsed = None

    cuda_available = False
    pcie_h2d_gb_s = 25.0
    if not args.skip_cuda:
        cuda_res = cuda_probe(sizes=DEFAULT_PCIE_SIZES, iterations=16)
        cuda_available = bool(cuda_res.get("cuda_available"))
        if cuda_available and cuda_res.get("peak_pinned_h2d_gb_s"):
            pcie_h2d_gb_s = float(cuda_res["peak_pinned_h2d_gb_s"])
        else:
            notes.append(str(cuda_res.get("reason") or "CUDA H2D DMA unavailable; using 25.0 GB/s fallback"))
    else:
        notes.append("CUDA H2D DMA probe skipped via --skip-cuda; using 25.0 GB/s fallback")

    if pcie_parsed and not cuda_available:
        notes.append(f"host bench-pcie probe_kind={pcie_parsed['probe_kind']} (non-DMA)")

    notes.append(
        f"nvme_seq_peak: qd={peak_qd} {seq_parsed['peak']['throughput_mb_s']:.2f} MB/s ({seq_parsed['peak']['throughput_mib_s']:.2f} MiB/s)"
    )
    notes.append(
        f"nvme_rand_qd{peak_qd}: {rand_parsed['peak']['throughput_mb_s']:.2f} MB/s ({rand_parsed['peak']['throughput_mib_s']:.2f} MiB/s)"
    )

    profile_name = args.profile_name or f"{host_facts['host_os'].lower()}-{backend}-qd{peak_qd}"
    return build_hardware_profile(
        profile_name=profile_name,
        nvme_seq_bw_gbps=nvme_seq_gb_s,
        nvme_rand_bw_gbps=nvme_rand_gb_s,
        nvme_p50_latency_us=p50_us,
        nvme_p95_latency_us=p95_us,
        nvme_p99_latency_us=p99_us,
        pcie_h2d_bw_gbps=pcie_h2d_gb_s,
        vram_bw_gbps=args.vram_bw_gbps,
        dense_layer_us=args.dense_layer_us,
        vram_expert_us=args.vram_expert_us,
        pcie_overhead_us=args.pcie_overhead_us,
        queue_depth=peak_qd,
        calibration_metadata={
            "source": "calibrate_silicon.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "host_os": host_facts["host_os"],
            "host_arch": host_facts["host_arch"],
            "kernel": host_facts["kernel"],
            "gpu_name": gpu_info.get("gpu_name"),
            "pcie_link_gen": gpu_info.get("pcie_link_gen_current") or gpu_info.get("pcie_link_gen_max"),
            "pcie_link_width": gpu_info.get("pcie_link_width_current") or gpu_info.get("pcie_link_width_max"),
            "nvme_device": args.nvme_device,
            "io_backend": seq_parsed["backend"],
            "direct_io": seq_parsed["direct_io"],
            "pinned_staging": seq_parsed["pinned"],
            "ulimit_memlock": host_facts["ulimit_memlock"],
            "io_uring_disabled": host_facts["io_uring_disabled"],
            "cuda_available": cuda_available,
            "notes": notes,
        },
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Day-1 NVMe/PCIe calibration -> emoe-sim HardwareProfile JSON")
    p.add_argument("--model", type=Path, default=None, help="Path to 4096B-aligned .emoe archive for NVMe probing")
    p.add_argument("--emoe-bin", type=Path, default=DEFAULT_EMOE_BIN, help="Path to emoe binary")
    p.add_argument("--output", "-o", type=Path, default=None, help="Write HardwareProfile JSON to path (default stdout)")
    p.add_argument("--profile-name", type=str, default=None, help="Override profile_name")
    p.add_argument("--backend", type=str, default=None, help="io-uring | o-direct | posix-nocache | posix")
    p.add_argument("--qd-sweep", type=str, default="16,32,64,128,256", help="Comma-separated queue depths")
    p.add_argument("--iterations", type=int, default=128, help="Reads per benchmark pass")
    p.add_argument("--pin", action="store_true", help="Pass --pin to emoe bench-io")
    p.add_argument("--no-direct", action="store_true", help="Pass --no-direct to emoe bench-io")
    p.add_argument("--skip-pcie", action="store_true", help="Skip emoe bench-pcie")
    p.add_argument("--skip-cuda", action="store_true", help="Skip ctypes libcudart.so H2D probe")
    p.add_argument("--nvme-device", type=str, default=None, help="Optional NVMe device label for metadata")
    p.add_argument("--vram-bw-gbps", type=float, default=1008.0, help="VRAM bandwidth in decimal GB/s")
    p.add_argument("--dense-layer-us", type=float, default=200.0, help="Dense layer compute time in microseconds")
    p.add_argument("--vram-expert-us", type=float, default=12.0, help="Per-expert VRAM base overhead in microseconds")
    p.add_argument("--pcie-overhead-us", type=float, default=4.0, help="Per-expert PCIe base overhead in microseconds")
    p.add_argument("--emit-default-profile", action="store_true", help="Emit default RTX 4090 reference profile JSON")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands and emit dry-run profile JSON")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    profile = run_calibration(args)
    text = json.dumps(profile, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
