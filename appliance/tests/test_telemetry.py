"""Unit and live HTTP integration tests for `appliance/telemetry`."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

APPLIANCE_DIR = Path(__file__).resolve().parents[1]
if str(APPLIANCE_DIR) not in sys.path:
    sys.path.insert(0, str(APPLIANCE_DIR))

from telemetry.gpu_probe import (  # noqa: E402
    CachedGpuProbe,
    MockGpuProbe,
    build_gpu_probe,
    parse_nvidia_smi_csv,
    parse_nvidia_smi_dmon_pcie,
)
from telemetry.metrics import (  # noqa: E402
    ALLOWED_INGEST_FIELDS,
    EngineMetrics,
    MetricsStore,
    sim_json_to_ingest_payload,
)
from telemetry.server import MAX_INGEST_BYTES, create_server  # noqa: E402


def test_parse_nvidia_smi_csv_valid_and_na() -> None:
    snap = parse_nvidia_smi_csv(
        "NVIDIA GeForce RTX 4090, 21504, 24564, 67, 342.5, 93, 4, 16\n",
        pcie_rx_bps=19_200_000_000.0,
        pcie_tx_bps=510_000_000.0,
    )
    assert snap.name == "NVIDIA GeForce RTX 4090"
    assert snap.vram_used_bytes == 21504 * 1024 * 1024
    assert snap.vram_total_bytes == 24564 * 1024 * 1024
    assert snap.temperature_c == 67.0
    assert snap.power_watts == 342.5
    assert snap.utilization_ratio == pytest.approx(0.93)
    assert snap.pcie_gen == 4
    assert snap.pcie_width == 16
    assert snap.pcie_rx_bytes_per_s == 19_200_000_000.0

    na_snap = parse_nvidia_smi_csv("RTX 4090, [N/A], 24564, N/A, [Not Supported], 0, 4, 16\n")
    assert na_snap.vram_used_bytes == 0
    assert na_snap.temperature_c == 0.0
    assert na_snap.power_watts == 0.0

    with pytest.raises(ValueError, match="Expected >=8 CSV fields"):
        parse_nvidia_smi_csv("RTX 4090, 100, 200")


def test_parse_nvidia_smi_dmon_pcie() -> None:
    fixture = (
        "# gpu   rxpci   txpci\n"
        "# Idx    MB/s    MB/s\n"
        "    0   18500     410\n"
    )
    rx, tx = parse_nvidia_smi_dmon_pcie(fixture)
    assert rx == pytest.approx(18_500_000_000.0)
    assert tx == pytest.approx(410_000_000.0)


def test_build_gpu_probe_mock_and_invalid() -> None:
    probe = build_gpu_probe("mock")
    assert probe.probe_name == "mock"
    assert "RTX 4090" in probe.sample().name
    with pytest.raises(ValueError, match="Unsupported probe mode"):
        build_gpu_probe("invalid")


def test_cached_gpu_probe_is_non_blocking_and_closes() -> None:
    class _SlowProbe:
        probe_name = "slow"

        def __init__(self) -> None:
            self.calls = 0

        def sample(self):  # type: ignore[no-untyped-def]
            self.calls += 1
            time.sleep(0.25)
            return MockGpuProbe().sample()

    slow = _SlowProbe()
    cached = CachedGpuProbe(slow, interval_s=0.05)
    try:
        t0 = time.monotonic()
        initial = cached.sample()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert elapsed_ms < 50.0
        assert initial.probe_source == "slow:warming"

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = cached.sample()
            if snap.probe_source == "mock":
                break
            time.sleep(0.02)
        assert cached.sample().probe_source == "mock"
        assert slow.calls >= 1
    finally:
        cached.close(timeout_s=2.0)


def test_metrics_store_validation_and_prometheus() -> None:
    store = MetricsStore(EngineMetrics(active_model='qwen"test', active_backend="open-jet"))
    updated = store.update(
        {
            "decode_tok_s": 74.5,
            "vram_hit_ratio": 0.85,
            "ram_hit_ratio": 0.12,
            "nvme_hit_ratio": 0.03,
            "vram_requests_total": 100,
            "worst_layer_miss_ratio": 0.27,
            "worst_layer_id": 19,
            "max_layer_misses": 14,
            "total_layer_count": 32,
            "tail_stall_evictions_avoided": 6,
            "p99_layer_stall_us": 420.5,
            "kv_vram_hit_ratio": 0.65,
            "kv_ram_hit_ratio": 0.25,
            "kv_nvme_hit_ratio": 0.10,
            "kv_vram_requests_total": 65,
            "kv_ram_requests_total": 25,
            "kv_nvme_requests_total": 10,
            "kv_pages_evicted_total": 42,
            "kv_prefill_warmed_pages_total": 16,
            "kv_prefill_warm_hits_total": 12,
            "kv_worst_layer_miss_ratio": 0.40,
            "kv_worst_layer_id": 7,
            "kv_vram_used_bytes": 65536,
            "kv_ram_used_bytes": 131072,
            "kv_vram_budget_bytes": 262144,
            "kv_ram_budget_bytes": 524288,
            "kv_bytes_read_nvme_demand_total": 40960,
            "kv_bytes_read_nvme_prefill_total": 65536,
            "kv_sub_page_amplification_bytes_total": 0,
            "moe_vram_budget_bytes": 1048576,
            "moe_ram_budget_bytes": 2097152,
            "nvme_bytes_read_total": 100000,
            "nvme_bytes_read_demand_total": 60000,
            "nvme_bytes_read_prefetch_total": 40000,
            "nvme_prefetch_reads_total": 5,
            "nvme_prefetch_byte_ratio": 0.40,
            "nvme_latency_p50_us": 110.0,
            "nvme_latency_p95_us": 260.0,
            "nvme_latency_p99_us": 510.0,
            "nvme_queue_depth": 48.0,
            "prefetch_accuracy_ratio": 0.72,
            "prefetch_coverage_ratio": 0.35,
            "prefetch_hits_total": 310,
            "prefetch_late_total": 18,
            "prefetch_wasted_total": 120,
            "speculative_avg_k": 2.4,
        }
    )
    assert "decode_tok_s" in updated
    assert "worst_layer_miss_ratio" in updated
    assert "nvme_bytes_read_prefetch_total" in updated
    # Every canonical fraction field uses *_ratio (no mixed *_rate ingest keys).
    assert not [k for k in ALLOWED_INGEST_FIELDS if k.endswith("_rate")]

    prom = store.render_prometheus(MockGpuProbe().sample())
    assert 'emoe_active_model_info{model="qwen\\"test",backend="open-jet"} 1' in prom
    assert "emoe_decode_tokens_per_second 74.5" in prom
    assert 'emoe_cache_tier_hit_ratio{tier="vram"} 0.85' in prom
    assert 'emoe_cache_requests_total{tier="vram"} 100' in prom
    assert 'emoe_nvme_bytes_read_total{kind="demand"} 60000' in prom
    assert 'emoe_nvme_bytes_read_total{kind="prefetch"} 40000' in prom
    assert "emoe_nvme_prefetch_reads_total 5" in prom
    assert "emoe_nvme_prefetch_byte_ratio 0.4" in prom
    assert "emoe_worst_layer_miss_ratio 0.27" in prom
    assert "emoe_worst_layer_id 19" in prom
    assert "emoe_max_layer_misses 14" in prom
    assert "emoe_total_layer_count 32" in prom
    assert "emoe_tail_stall_evictions_avoided_total 6" in prom
    assert 'emoe_kv_cache_tier_hit_ratio{tier="ram"} 0.25' in prom
    assert 'emoe_kv_cache_requests_total{tier="nvme"} 10' in prom
    assert "emoe_kv_prefill_warm_hits_total 12" in prom
    assert "emoe_kv_worst_layer_miss_ratio 0.4" in prom
    assert 'emoe_kv_bytes_read_nvme_total{kind="prefill"} 65536' in prom
    assert 'emoe_pool_budget_bytes{pool="moe",tier="vram"} 1048576' in prom
    assert 'emoe_pool_budget_bytes{pool="kv",tier="ram"} 524288' in prom
    assert 'emoe_nvme_read_latency_microseconds{quantile="0.99"} 510' in prom
    assert "emoe_prefetch_accuracy_ratio 0.72" in prom
    assert "emoe_prefetch_coverage_ratio 0.35" in prom
    assert "emoe_prefetch_late_total 18" in prom
    assert "emoe_nvme_queue_depth 48" in prom
    assert "emoe_speculative_avg_k 2.4" in prom
    assert "emoe_gpu_vram_total_bytes" in prom

    for bad_payload in [
        {"unknown_field": 1},
        {"decode_tok_s": -1.0},
        {"decode_tok_s": True},
        {"vram_hit_ratio": 1.5},
        {"vram_hit_rate": 0.5},
        {"worst_layer_miss_ratio": 1.1},
        {"kv_vram_hit_ratio": -0.1},
        {"kv_worst_layer_miss_ratio": 1.2},
        {"nvme_prefetch_byte_ratio": 1.01},
        {"prefetch_accuracy_ratio": 2.0},
        {"prefetch_coverage_ratio": -0.01},
        {"vram_requests_total": 3.5},
        {"active_model": 123},
    ]:
        with pytest.raises(ValueError):
            store.update(bad_payload)


def test_sim_json_to_ingest_payload_normalizes_rates_and_nested_counters() -> None:
    sim_report = {
        "backend": "emoe-sim",
        "model": "synthetic-32L-64E",
        "ttft_ms": 142.5,
        "prefill_tok_s": 88.0,
        "decode_tok_s": 22.0,
        "nvme_bytes_per_s": 5_250_000_000.0,
        "vram_hit_rate": 0.62,
        "ram_hit_rate": 0.28,
        "nvme_miss_rate": 0.10,
        "cache": {
            "vram_hits": 620,
            "ram_hits": 280,
            "nvme_misses": 100,
            "bytes_read_nvme": 1000,
            "bytes_read_nvme_demand": 750,
            "bytes_read_nvme_prefetch": 250,
            "nvme_prefetch_reads": 4,
            "worst_layer_miss_rate": 0.35,
            "worst_layer_id": 11,
            "max_layer_misses": 9,
            "total_layer_count": 32,
            "tail_stall_evictions_avoided": 3,
        },
        "prefetch": {
            "useful_hits": 40,
            "late_hits": 5,
            "wasted_prefetches": 15,
            "accuracy": 0.727,
            "coverage": 0.25,
        },
        "speculative": {
            "speedup_vs_standard": 1.42,
            "avg_k_adaptive": 2.1,
        },
        "kv": {
            "vram_hits": 80,
            "ram_hits": 15,
            "nvme_misses": 5,
            "vram_hit_rate": 0.80,
            "ram_hit_rate": 0.15,
            "nvme_miss_rate": 0.05,
            "evictions_vram": 7,
            "evictions_ram": 3,
            "prefill_warmed_pages": 20,
            "prefill_warm_hits": 18,
            "worst_layer_miss_rate": 0.20,
            "worst_layer_id": 2,
            "vram_used_bytes": 40960,
            "ram_used_bytes": 81920,
            "bytes_read_nvme_demand": 20480,
            "bytes_read_nvme_prefill": 81920,
            "sub_page_amplification_bytes": 0,
        },
        "shared_pool": {
            "moe_vram_bytes": 1_000_000,
            "kv_vram_bytes": 200_000,
            "moe_ram_bytes": 2_000_000,
            "kv_ram_bytes": 500_000,
        },
    }
    payload = sim_json_to_ingest_payload(sim_report)
    store = MetricsStore()
    updated = store.update(payload)
    assert "kv_vram_hit_ratio" in updated
    m = store.get_engine_metrics()
    assert m.ttft_s == pytest.approx(0.1425)
    assert m.nvme_read_bytes_per_s == pytest.approx(5_250_000_000.0)
    assert m.vram_hit_ratio == pytest.approx(0.62)
    assert m.worst_layer_miss_ratio == pytest.approx(0.35)
    assert m.nvme_prefetch_byte_ratio == pytest.approx(0.25)
    assert m.kv_pages_evicted_total == 10
    assert m.kv_vram_budget_bytes == 200_000
    assert m.moe_vram_budget_bytes == 1_000_000
    assert m.prefetch_accuracy_ratio == pytest.approx(0.727)
    assert m.prefetch_late_total == 5


def test_end_to_end_emoe_cli_sim_json_to_telemetry_store() -> None:
    import subprocess

    repo_root = APPLIANCE_DIR.parent
    proc = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--manifest-path",
            str(repo_root / "engine" / "Cargo.toml"),
            "-p",
            "emoe-cli",
            "--bin",
            "emoe",
            "--",
            "sim",
            "--workload",
            "zipf-markov",
            "--tokens",
            "32",
            "--layers",
            "4",
            "--experts",
            "8",
            "--top-k",
            "2",
            "--kv-tier",
            "--kv-vram-ratio",
            "0.20",
            "--kv-ram-ratio",
            "0.20",
            "--kv-prefill-tokens",
            "64",
            "--kv-context-tokens",
            "128",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    sim_data = json.loads(proc.stdout)
    assert sim_data["schema_version"] == 2
    assert sim_data["kv"]["enabled"] is True
    assert sim_data["shared_pool"]["kv_vram_bytes"] > 0
    assert (
        sim_data["shared_pool"]["moe_vram_bytes"] + sim_data["shared_pool"]["kv_vram_bytes"]
        == sim_data["shared_pool"]["total_vram_bytes"]
    )
    assert sim_data["cache"]["bytes_read_nvme"] == (
        sim_data["cache"]["bytes_read_nvme_demand"]
        + sim_data["cache"]["bytes_read_nvme_prefetch"]
    )
    assert sim_data["kv"]["bytes_read_nvme"] == (
        sim_data["kv"]["bytes_read_nvme_demand"]
        + sim_data["kv"]["bytes_read_nvme_prefill"]
    )

    payload = sim_json_to_ingest_payload(sim_data)
    store = MetricsStore()
    store.update(payload)
    m = store.get_engine_metrics()
    assert m.total_layer_count == 4
    assert m.kv_prefill_warmed_pages_total > 0
    assert m.kv_prefill_warm_hits_total > 0
    assert m.kv_vram_budget_bytes == sim_data["shared_pool"]["kv_vram_bytes"]
    assert m.moe_vram_budget_bytes == sim_data["shared_pool"]["moe_vram_bytes"]
    assert m.nvme_bytes_read_total == sim_data["cache"]["bytes_read_nvme"]
    assert m.nvme_bytes_read_demand_total == sim_data["cache"]["bytes_read_nvme_demand"]
    assert m.nvme_bytes_read_prefetch_total == sim_data["cache"]["bytes_read_nvme_prefetch"]
    assert 0.0 <= m.worst_layer_miss_ratio <= 1.0
    assert 0.0 <= m.kv_worst_layer_miss_ratio <= 1.0
    assert 0.0 <= m.prefetch_accuracy_ratio <= 1.0
    prom = store.render_prometheus(MockGpuProbe().sample())
    assert "emoe_kv_prefill_warm_hits_total" in prom
    assert 'emoe_pool_budget_bytes{pool="kv",tier="vram"}' in prom
    assert 'emoe_nvme_bytes_read_total{kind="prefetch"}' in prom


def test_http_server_endpoints_and_ingest_limits() -> None:
    server = create_server(host="127.0.0.1", port=0, probe=MockGpuProbe())
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["gpu_probe"] == "mock"

        with urllib.request.urlopen(f"{base}/metrics", timeout=5) as resp:
            assert resp.status == 200
            assert "text/plain" in resp.headers["Content-Type"]
            body = resp.read().decode("utf-8")
            assert "# TYPE emoe_decode_tokens_per_second gauge" in body

        ingest_req = urllib.request.Request(
            f"{base}/ingest",
            data=json.dumps(
                {
                    "active_model": "deepseek-v4.1-flash-552b",
                    "active_backend": "xolotl",
                    "decode_tok_s": 12.4,
                    "prefill_tok_s": 420.0,
                    "ttft_s": 0.31,
                    "vram_hit_ratio": 0.71,
                    "ram_hit_ratio": 0.21,
                    "nvme_hit_ratio": 0.08,
                    "nvme_read_bytes_per_s": 6_400_000_000.0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(ingest_req, timeout=5) as resp:
            assert resp.status == 200
            res = json.loads(resp.read().decode("utf-8"))
            assert res["status"] == "ok"

        with urllib.request.urlopen(f"{base}/metrics.json", timeout=5) as resp:
            snap = json.loads(resp.read().decode("utf-8"))
            assert snap["active_model"] == "deepseek-v4.1-flash-552b"
            assert snap["engine"]["decode_tok_s"] == pytest.approx(12.4)

        accept_req = urllib.request.Request(
            f"{base}/metrics",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(accept_req, timeout=5) as resp:
            snap2 = json.loads(resp.read().decode("utf-8"))
            assert snap2["active_backend"] == "xolotl"

        with urllib.request.urlopen(f"{base}/metrics?format=json", timeout=5) as resp:
            snap3 = json.loads(resp.read().decode("utf-8"))
            assert snap3["gpu"]["probe_source"] == "mock"

        # Invalid JSON -> 400
        bad_json = urllib.request.Request(
            f"{base}/ingest",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_json, timeout=5)
        assert exc_info.value.code == 400

        # Oversized body (> 64 KiB) -> 413
        too_big = urllib.request.Request(
            f"{base}/ingest",
            data=b"x" * (MAX_INGEST_BYTES + 1),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(too_big, timeout=5)
        assert exc_info.value.code == 413

        # Unknown path -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/nope", timeout=5)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
