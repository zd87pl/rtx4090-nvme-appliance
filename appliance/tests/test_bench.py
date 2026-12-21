"""Unit and integration tests for `appliance/bench`."""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

APPLIANCE_DIR = Path(__file__).resolve().parents[1]
if str(APPLIANCE_DIR) not in sys.path:
    sys.path.insert(0, str(APPLIANCE_DIR))

from bench.__main__ import main as bench_main  # noqa: E402
from bench.adapters import (  # noqa: E402
    BackendTarget,
    parse_emoe_sim_json,
    parse_sse_stream,
    run_emoe_sim_trial,
    run_http_sse_trial,
)
from bench.report import render_markdown, write_reports  # noqa: E402
from bench.runner import SCHEMA_VERSION, percentile, run_benchmark_matrix  # noqa: E402
from telemetry.gpu_probe import MockGpuProbe  # noqa: E402
from telemetry.server import create_server  # noqa: E402


def test_parse_sse_stream_ttft_and_tok_s() -> None:
    times = iter([10.20, 10.50])
    lines = [
        ": keep-alive",
        "",
        'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"choices":[{"delta":{"content":" world"}}]}',
        'data: {"choices":[{"delta":{"content":"!"}}]}',
        'data: {"choices":[{"delta":{"content":"?"}}],"emoe_stats":{"vram_hit_ratio":0.7,"ram_hit_ratio":0.2,"nvme_hit_ratio":0.1,"nvme_throughput_mb_s":5500,"speculative_speedup":1.21}}',
        "data: [DONE]",
    ]
    stats = parse_sse_stream(lines, start_time=10.0, clock=lambda: next(times), prompt_tokens_est=40)
    assert stats["ttft_s"] == pytest.approx(0.20)
    assert stats["tokens_generated"] == 4
    assert stats["decode_tok_s"] == pytest.approx(3 / 0.30)
    assert stats["prefill_tok_s"] == pytest.approx(40 / 0.20)
    assert stats["vram_hit_ratio"] == pytest.approx(0.7)
    assert stats["nvme_throughput_mb_s"] == pytest.approx(5500.0)
    assert stats["speculative_speedup"] == pytest.approx(1.21)


def test_parse_emoe_sim_json_nested_and_flat() -> None:
    target = BackendTarget(backend="emoe", model="emoe-sim-prototype", kind="emoe-sim")
    nested = json.dumps(
        {
            "model": "synthetic-552b-moe",
            "tokens_generated": 64,
            "timing": {"ttft_ms": 240.0, "decode_tok_s": 14.5, "prefill_tok_s": 510.0},
            "cache": {"vram_hit_rate": 0.74, "ram_hit_rate": 0.20, "nvme_miss_rate": 0.06},
            "io": {"nvme_throughput_mb_s": 7250.0},
            "speculative": {"speedup_vs_naive_mtp": 1.38},
        }
    )
    res = parse_emoe_sim_json(nested, target, "test prompt")
    assert res.model == "synthetic-552b-moe"
    assert res.ttft_s == pytest.approx(0.24)
    assert res.decode_tok_s == pytest.approx(14.5)
    assert res.vram_hit_ratio == pytest.approx(0.74)
    assert res.nvme_throughput_mb_s == pytest.approx(7250.0)
    assert res.speculative_speedup == pytest.approx(1.38)

    # Explicit byte-exact & MiB/s vs decimal MB/s conversions.
    exact_bps = parse_emoe_sim_json(
        json.dumps({"decode_tok_s": 10.0, "bytes_per_s": 7_000_000_000.0}),
        target,
        "p",
    )
    assert exact_bps.nvme_bytes_per_s == pytest.approx(7_000_000_000.0)
    assert exact_bps.nvme_throughput_mb_s == pytest.approx(7000.0)

    mib_json = parse_emoe_sim_json(
        json.dumps({"decode_tok_s": 10.0, "nvme_throughput_mib_s": 6675.72021484375}),
        target,
        "p",
    )
    assert mib_json.nvme_bytes_per_s == pytest.approx(7_000_000_000.0)
    assert mib_json.nvme_throughput_mb_s == pytest.approx(7000.0)

    dec_json = parse_emoe_sim_json(
        json.dumps({"decode_tok_s": 10.0, "nvme_throughput_mb_s_decimal": 6543.2}),
        target,
        "p",
    )
    assert dec_json.nvme_bytes_per_s == pytest.approx(6_543_200_000.0)
    assert dec_json.nvme_throughput_mb_s == pytest.approx(6543.2)


def test_http_sse_adapter_against_local_mock_server() -> None:
    seen_payloads: list[dict[str, object]] = []

    class _SseHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen_payloads.append(json.loads(raw.decode("utf-8")))
            body = (
                'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" there"}}],'
                '"timings":{"prompt_per_second":600.0,"predicted_per_second":42.5}}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SseHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        target = BackendTarget(backend="llama.cpp", model="qwen4-35b-a3b", kind="http")
        res = run_http_sse_trial(target, "Hello world", base_url=f"http://127.0.0.1:{port}", max_tokens=16)
        assert res.source == "http-sse"
        assert res.tokens_generated == 2
        assert res.decode_tok_s == pytest.approx(42.5)
        assert res.prefill_tok_s == pytest.approx(600.0)
        assert seen_payloads[0]["stream_options"] == {"include_usage": True}
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_emoe_sim_adapter_subprocess(tmp_path: Path) -> None:
    fake_emoe = tmp_path / "emoe"
    fake_emoe.write_text(
        "#!/usr/bin/env bash\n"
        "printf '{\"decode_tok_s\":13.2,\"ttft_ms\":210,\"vram_hit_ratio\":0.73,\"ram_hit_ratio\":0.21,\"nvme_hit_ratio\":0.06,\"nvme_throughput_mb_s\":6900,\"speculative_speedup\":1.29,\"tokens_generated\":32}\\n'\n",
        encoding="utf-8",
    )
    os.chmod(fake_emoe, 0o755)

    target = BackendTarget(backend="emoe", model="emoe-sim-prototype", kind="emoe-sim")
    res = run_emoe_sim_trial(target, "test", emoe_bin=str(fake_emoe), max_tokens=32)
    assert res.source == "emoe-sim"
    assert res.decode_tok_s == pytest.approx(13.2)
    assert res.tokens_generated == 32


def test_mock_matrix_reports_and_telemetry_push(tmp_path: Path) -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)

    tel_server = create_server(host="127.0.0.1", port=0, probe=MockGpuProbe())
    tel_port = tel_server.server_address[1]
    tel_thread = threading.Thread(target=tel_server.serve_forever, daemon=True)
    tel_thread.start()
    try:
        report = run_benchmark_matrix(
            mock=True,
            max_tokens=32,
            warmup=1,
            runs=3,
            telemetry_url=f"http://127.0.0.1:{tel_port}/ingest",
        )
        assert report["schema_version"] == SCHEMA_VERSION
        assert len(report["results"]) == 5
        assert {r["backend"] for r in report["results"]} == {
            "open-jet",
            "llama.cpp",
            "xolotl",
            "colibri",
            "emoe",
        }
        json_path, md_path = write_reports(report, tmp_path)
        assert json_path.is_file() and md_path.is_file()
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["schema_version"] == 1
        md = render_markdown(loaded)
        assert "| Backend |" in md
        assert "`open-jet`" in md
        assert "`emoe`" in md

        with urllib.request.urlopen(f"http://127.0.0.1:{tel_port}/metrics.json", timeout=5) as resp:
            snap = json.loads(resp.read().decode("utf-8"))
            assert snap["active_backend"] == "emoe"
            assert snap["engine"]["decode_tok_s"] > 0
    finally:
        tel_server.shutdown()
        tel_server.server_close()
        tel_thread.join(timeout=2)


def test_bench_cli_mock(tmp_path: Path) -> None:
    rc = bench_main(["--mock", "--backends", "open-jet,emoe", "--runs", "2", "--warmup", "0", "--output-dir", str(tmp_path)])
    assert rc == 0
    assert len(list(tmp_path.glob("bench-*.json"))) == 1
    assert len(list(tmp_path.glob("bench-*.md"))) == 1


def test_bench_cli_emoe_bin_env_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_emoe = tmp_path / "emoe-env"
    fake_emoe.write_text(
        "#!/usr/bin/env bash\n"
        "printf '{\"decode_tok_s\":11.5,\"ttft_ms\":180,\"bytes_per_s\":7000000000,\"tokens_generated\":16}\\n'\n",
        encoding="utf-8",
    )
    os.chmod(fake_emoe, 0o755)
    monkeypatch.setenv("EMOE_BIN", str(fake_emoe))

    rc = bench_main(["--backends", "emoe", "--runs", "1", "--warmup", "0", "--output-dir", str(tmp_path)])
    assert rc == 0
    json_files = list(tmp_path.glob("bench-*.json"))
    assert len(json_files) == 1
    data = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert data["config"]["emoe_bin"] == str(fake_emoe)
    assert data["results"][0]["source"] == "emoe-sim"
    assert data["results"][0]["nvme_throughput_mb_s"] == pytest.approx(7000.0)
    assert data["results"][0]["nvme_read_bytes_per_s"] == pytest.approx(7_000_000_000.0)
