"""GPU probing backends (nvidia-smi with mock fallback for macOS/CI tests)."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass
from typing import Protocol

NVIDIA_SMI_QUERY_FIELDS = (
    "name,"
    "memory.used,"
    "memory.total,"
    "temperature.gpu,"
    "power.draw,"
    "utilization.gpu,"
    "pcie.link.gen.current,"
    "pcie.link.width.current"
)


@dataclass(frozen=True)
class GpuSnapshot:
    """Point-in-time GPU telemetry sample."""

    name: str
    vram_used_bytes: int
    vram_total_bytes: int
    temperature_c: float
    power_watts: float
    utilization_ratio: float
    pcie_rx_bytes_per_s: float
    pcie_tx_bytes_per_s: float
    pcie_gen: int
    pcie_width: int
    probe_source: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class GpuProbe(Protocol):
    """Protocol implemented by hardware and mock GPU probes."""

    @property
    def probe_name(self) -> str: ...

    def sample(self) -> GpuSnapshot: ...


def _parse_float(raw: str, default: float = 0.0) -> float:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"}:
        return default
    # Strip trailing units if a driver includes them despite nounits.
    token = cleaned.split()[0]
    try:
        return float(token)
    except ValueError:
        return default


def _parse_int(raw: str, default: int = 0) -> int:
    return int(round(_parse_float(raw, float(default))))


def parse_nvidia_smi_csv(
    csv_text: str,
    *,
    pcie_rx_bps: float = 0.0,
    pcie_tx_bps: float = 0.0,
) -> GpuSnapshot:
    """Parse one row of `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.

    Accepts 8 fields matching NVIDIA_SMI_QUERY_FIELDS. Optional 9th/10th fields
    (PCIe rx/tx in MiB/s or KB/s? None in query-gpu; passed via dmon helpers).
    """
    lines = [line.strip() for line in csv_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Empty nvidia-smi CSV output")
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 8:
        raise ValueError(f"Expected >=8 CSV fields from nvidia-smi, got {len(parts)}: {lines[0]!r}")

    name = parts[0] or "Unknown GPU"
    mem_used_mib = _parse_float(parts[1])
    mem_total_mib = _parse_float(parts[2])
    temp_c = _parse_float(parts[3])
    power_w = _parse_float(parts[4])
    util_pct = _parse_float(parts[5])
    pcie_gen = _parse_int(parts[6])
    pcie_width = _parse_int(parts[7])

    return GpuSnapshot(
        name=name,
        vram_used_bytes=max(0, int(round(mem_used_mib * 1024.0 * 1024.0))),
        vram_total_bytes=max(0, int(round(mem_total_mib * 1024.0 * 1024.0))),
        temperature_c=temp_c,
        power_watts=power_w,
        utilization_ratio=max(0.0, min(1.0, util_pct / 100.0)),
        pcie_rx_bytes_per_s=max(0.0, pcie_rx_bps),
        pcie_tx_bytes_per_s=max(0.0, pcie_tx_bps),
        pcie_gen=max(0, pcie_gen),
        pcie_width=max(0, pcie_width),
        probe_source="nvidia-smi",
    )


def parse_nvidia_smi_dmon_pcie(dmon_text: str) -> tuple[float, float]:
    """Parse `nvidia-smi dmon -s t -c 1` output into (rx_bytes_per_s, tx_bytes_per_s).

    nvidia-smi dmon reports PCIe rxpci/txpci in MB/s (10^6 bytes/s) or MiB/s depending
    on driver generation; headers contain `rxpci` and `txpci`.
    """
    header_cols: list[str] | None = None
    for raw_line in dmon_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            if "rxpci" in tokens and "txpci" in tokens:
                header_cols = tokens
            continue
        tokens = line.split()
        if header_cols is not None and len(tokens) == len(header_cols):
            rx_idx = header_cols.index("rxpci")
            tx_idx = header_cols.index("txpci")
            rx_mb_s = _parse_float(tokens[rx_idx])
            tx_mb_s = _parse_float(tokens[tx_idx])
            return (max(0.0, rx_mb_s * 1_000_000.0), max(0.0, tx_mb_s * 1_000_000.0))
        if len(tokens) >= 3 and tokens[0].isdigit():
            # Fallback when headers were omitted: idx, rxpci, txpci
            return (
                max(0.0, _parse_float(tokens[1]) * 1_000_000.0),
                max(0.0, _parse_float(tokens[2]) * 1_000_000.0),
            )
    return (0.0, 0.0)


class NvidiaSmiProbe:
    """Queries a local NVIDIA GPU via `nvidia-smi`."""

    def __init__(self, binary: str = "nvidia-smi", timeout_s: float = 2.0, query_pcie: bool = True) -> None:
        self._binary = binary
        self._timeout_s = timeout_s
        self._query_pcie = query_pcie

    @property
    def probe_name(self) -> str:
        return "nvidia-smi"

    def _sample_pcie_throughput(self) -> tuple[float, float]:
        if not self._query_pcie:
            return (0.0, 0.0)
        try:
            proc = subprocess.run(
                [self._binary, "dmon", "-s", "t", "-c", "1"],
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return (0.0, 0.0)
        if proc.returncode != 0:
            return (0.0, 0.0)
        return parse_nvidia_smi_dmon_pcie(proc.stdout)

    def sample(self) -> GpuSnapshot:
        proc = subprocess.run(
            [
                self._binary,
                f"--query-gpu={NVIDIA_SMI_QUERY_FIELDS}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=self._timeout_s,
            check=True,
        )
        rx_bps, tx_bps = self._sample_pcie_throughput()
        return parse_nvidia_smi_csv(proc.stdout, pcie_rx_bps=rx_bps, pcie_tx_bps=tx_bps)


class MockGpuProbe:
    """Deterministic RTX 4090 stub probe for macOS development and CI tests."""

    def __init__(self, snapshot: GpuSnapshot | None = None) -> None:
        self._snapshot = snapshot or GpuSnapshot(
            name="NVIDIA GeForce RTX 4090 (Mock)",
            vram_used_bytes=20_401_094_656,
            vram_total_bytes=25_757_220_864,
            temperature_c=58.0,
            power_watts=265.0,
            utilization_ratio=0.78,
            pcie_rx_bytes_per_s=18_500_000_000.0,
            pcie_tx_bytes_per_s=420_000_000.0,
            pcie_gen=4,
            pcie_width=16,
            probe_source="mock",
        )

    @property
    def probe_name(self) -> str:
        return "mock"

    def sample(self) -> GpuSnapshot:
        return self._snapshot


def _error_snapshot(probe_name: str, exc: BaseException) -> GpuSnapshot:
    return GpuSnapshot(
        name=f"probe-error: {type(exc).__name__}",
        vram_used_bytes=0,
        vram_total_bytes=0,
        temperature_c=0.0,
        power_watts=0.0,
        utilization_ratio=0.0,
        pcie_rx_bytes_per_s=0.0,
        pcie_tx_bytes_per_s=0.0,
        pcie_gen=0,
        pcie_width=0,
        probe_source=f"{probe_name}:error",
    )


class CachedGpuProbe:
    """Non-blocking background sampler caching the latest GpuSnapshot.

    Prevents `/metrics` scrapes from stalling ~1s while `nvidia-smi` / `dmon` executes.
    """

    def __init__(
        self,
        inner: GpuProbe,
        *,
        interval_s: float = 1.0,
        start_immediately: bool = True,
    ) -> None:
        self._inner = inner
        self._interval_s = max(0.05, float(interval_s))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._snapshot: GpuSnapshot = GpuSnapshot(
            name=f"{inner.probe_name}:warming",
            vram_used_bytes=0,
            vram_total_bytes=0,
            temperature_c=0.0,
            power_watts=0.0,
            utilization_ratio=0.0,
            pcie_rx_bytes_per_s=0.0,
            pcie_tx_bytes_per_s=0.0,
            pcie_gen=0,
            pcie_width=0,
            probe_source=f"{inner.probe_name}:warming",
        )
        self._thread: threading.Thread | None = None
        if start_immediately:
            self.start()

    @property
    def probe_name(self) -> str:
        return self._inner.probe_name

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"emoe-gpu-probe-{self._inner.probe_name}",
                daemon=True,
            )
            self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                snap = self._inner.sample()
            except Exception as exc:
                snap = _error_snapshot(self._inner.probe_name, exc)
            with self._lock:
                self._snapshot = snap
            if self._stop.wait(self._interval_s):
                break

    def sample(self) -> GpuSnapshot:
        with self._lock:
            return self._snapshot

    def close(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

    def __enter__(self) -> CachedGpuProbe:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_gpu_probe(mode: str = "auto") -> GpuProbe:
    """Construct a GPU probe matching mode ('auto', 'nvidia-smi', or 'mock')."""
    normalized = mode.strip().lower()
    if normalized == "mock":
        return MockGpuProbe()
    if normalized == "nvidia-smi":
        return NvidiaSmiProbe()
    if normalized == "auto":
        if shutil.which("nvidia-smi") is not None:
            return NvidiaSmiProbe()
        return MockGpuProbe()
    raise ValueError(f"Unsupported probe mode: {mode!r} (expected auto, nvidia-smi, or mock)")
