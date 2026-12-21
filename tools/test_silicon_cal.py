#!/usr/bin/env python3
"""Unit tests for tools/calibrate_silicon.py, tools/capture_router_trace.py, and tools/bench_ratchet.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_ratchet  # noqa: E402
import calibrate_silicon as cal  # noqa: E402
import capture_router_trace as crt  # noqa: E402


def _mock_io_entry(qd: int, bps: float, p50: float, p95: float, p99: float, mode: str = "seq") -> dict:
    return {
        "backend": "io_uring",
        "mode": mode,
        "queue_depth": qd,
        "direct_io": True,
        "pinned": True,
        "iterations": 128,
        "bytes_read": 128 * 4096,
        "elapsed_ms": 10.0,
        "bytes_per_s": bps,
        "throughput_mb_s": bps / 1_000_000.0,
        "throughput_mib_s": bps / (1024.0 * 1024.0),
        "throughput_gb_s": bps / 1_000_000_000.0,
        "iops": 12800.0,
        "latency_us": {
            "min_us": max(1.0, p50 * 0.6),
            "mean_us": p50 * 1.1,
            "p50_us": p50,
            "p95_us": p95,
            "p99_us": p99,
            "p999_us": p99 * 1.2,
            "max_us": p99 * 1.5,
        },
    }


class TestCalibrateSilicon(unittest.TestCase):
    def test_unit_conversions(self) -> None:
        bps = 1024.0 * 1024.0  # 1 MiB/s
        self.assertAlmostEqual(cal.bytes_per_s_to_mib_s(bps), 1.0, places=9)
        self.assertAlmostEqual(cal.bytes_per_s_to_mb_s(bps), 1.048576, places=9)
        self.assertAlmostEqual(cal.bytes_per_s_to_gb_s(bps), 0.001048576, places=9)
        self.assertAlmostEqual(cal.mib_s_to_gb_s(1000.0), 1.048576, places=9)

    def test_parse_bench_io_single_and_sweep(self) -> None:
        single = cal.parse_bench_io_json(json.dumps(_mock_io_entry(32, 3_200_000_000.0, 22.0, 40.0, 80.0)))
        self.assertEqual(single["peak"]["queue_depth"], 32)
        self.assertAlmostEqual(single["peak"]["throughput_gb_s"], 3.2, places=6)
        self.assertAlmostEqual(single["peak"]["throughput_mb_s"], 3200.0, places=6)
        self.assertAlmostEqual(single["peak"]["throughput_mib_s"], 3_200_000_000.0 / 1048576.0, places=4)

        sweep_payload = {
            "schema_version": 1,
            "backend": "io_uring",
            "mode": "seq",
            "direct_io": True,
            "pinned": True,
            "results": [
                _mock_io_entry(16, 4_000_000_000.0, 20.0, 35.0, 70.0),
                _mock_io_entry(64, 6_900_000_000.0, 25.0, 45.0, 95.0),
                _mock_io_entry(128, 6_500_000_000.0, 40.0, 75.0, 140.0),
            ],
        }
        sweep = cal.parse_bench_io_json(sweep_payload)
        self.assertEqual(sweep["peak"]["queue_depth"], 64)
        self.assertAlmostEqual(sweep["peak"]["throughput_gb_s"], 6.9, places=6)

        with self.assertRaises(ValueError):
            cal.parse_bench_io_json({"results": []})
        with self.assertRaises(ValueError):
            cal.parse_bench_io_json({"queue_depth": 1, "bytes_per_s": 100.0})

    def test_parse_nvidia_smi_pcie(self) -> None:
        raw = "NVIDIA GeForce RTX 4090, 4, 4, 16, 16, 24564\n"
        parsed = cal.parse_nvidia_smi_pcie(raw)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["gpu_name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(parsed["pcie_link_gen_current"], 4)
        self.assertEqual(parsed["pcie_link_width_current"], 16)
        self.assertEqual(parsed["memory_total_mib"], 24564)
        self.assertIsNone(cal.parse_nvidia_smi_pcie(""))

    def test_validate_and_default_profile(self) -> None:
        prof = cal.default_rtx4090_profile()
        self.assertEqual(cal.validate_hardware_profile(prof), prof)

        bad_lat = dict(prof)
        bad_lat["nvme_p95_latency_us"] = 5.0
        with self.assertRaises(ValueError):
            cal.validate_hardware_profile(bad_lat)

        bad_bw = dict(prof)
        bad_bw["pcie_h2d_bw_gbps"] = -1.0
        with self.assertRaises(ValueError):
            cal.validate_hardware_profile(bad_bw)

        bad_qd = dict(prof)
        bad_qd["queue_depth"] = 0
        with self.assertRaises(ValueError):
            cal.validate_hardware_profile(bad_qd)

        bad_ver = dict(prof)
        bad_ver["schema_version"] = 2
        with self.assertRaises(ValueError):
            cal.validate_hardware_profile(bad_ver)

    def test_dry_run_and_emit_default_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_def = Path(td) / "default.json"
            self.assertEqual(cal.main(["--emit-default-profile", "--output", str(out_def)]), 0)
            p_def = json.loads(out_def.read_text())
            cal.validate_hardware_profile(p_def)
            self.assertEqual(p_def["nvme_seq_bw_gbps"], 7.0)

            out_dry = Path(td) / "dry.json"
            self.assertEqual(
                cal.main(["--dry-run", "--qd-sweep", "16,32,64", "--output", str(out_dry)]),
                0,
            )
            p_dry = json.loads(out_dry.read_text())
            cal.validate_hardware_profile(p_dry)
            self.assertEqual(p_dry["queue_depth"], 64)
            self.assertIn("dry-run", p_dry["calibration_metadata"]["source"])

    def test_mocked_full_calibration_pipeline(self) -> None:
        def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
            if cmd[0] == "sh":
                return 0, "unlimited\n", ""
            if cmd[0] == "nvidia-smi":
                return 0, "NVIDIA GeForce RTX 4090, 4, 4, 16, 16, 24564\n", ""
            if cmd[0] == "sysctl":
                return 0, "0\n", ""
            if "bench-io" in cmd:
                if "seq" in cmd:
                    return 0, json.dumps(
                        {
                            "backend": "io_uring",
                            "mode": "seq",
                            "direct_io": True,
                            "pinned": True,
                            "results": [
                                _mock_io_entry(16, 5_100_000_000.0, 20.0, 40.0, 80.0, "seq"),
                                _mock_io_entry(64, 6_850_000_000.0, 28.0, 50.0, 100.0, "seq"),
                            ],
                        }
                    ), ""
                if "4k" in cmd:
                    return 0, json.dumps(_mock_io_entry(1, 450_000_000.0, 31.2, 54.5, 112.0, "4k")), ""
                if "rand" in cmd:
                    return 0, json.dumps(_mock_io_entry(64, 3_150_000_000.0, 35.0, 62.0, 130.0, "rand")), ""
            if "bench-pcie" in cmd:
                return 0, json.dumps(
                    {
                        "schema_version": 1,
                        "probe_kind": "host_staging_cpu_only",
                        "cuda_runtime_found": True,
                        "cuda_h2d_available": False,
                        "cuda_note": "mock",
                        "pin_succeeded": True,
                        "pin_error": None,
                        "results": [
                            {
                                "size_bytes": 16777216,
                                "memory_kind": "mlock_pinned",
                                "pinned": True,
                                "bytes_per_s": 30_000_000_000.0,
                            }
                        ],
                    }
                ), ""
            return 1, "", f"unexpected cmd: {cmd}"

        def fake_cuda_probe(**kwargs) -> dict:
            return {
                "cuda_available": True,
                "library": "/opt/cuda/lib64/libcudart.so",
                "reason": "ok",
                "peak_pinned_h2d_gb_s": 24.6,
                "results": [],
            }

        args = cal.build_arg_parser().parse_args(
            ["--model", "fake.emoe", "--backend", "io-uring", "--pin", "--qd-sweep", "16,64"]
        )
        prof = cal.run_calibration(args, runner=fake_runner, cuda_probe=fake_cuda_probe)
        cal.validate_hardware_profile(prof)
        self.assertAlmostEqual(prof["nvme_seq_bw_gbps"], 6.85, places=6)
        self.assertAlmostEqual(prof["nvme_rand_bw_gbps"], 3.15, places=6)
        self.assertAlmostEqual(prof["nvme_p50_latency_us"], 31.2, places=6)
        self.assertAlmostEqual(prof["nvme_p95_latency_us"], 54.5, places=6)
        self.assertAlmostEqual(prof["nvme_p99_latency_us"], 112.0, places=6)
        self.assertAlmostEqual(prof["pcie_h2d_bw_gbps"], 24.6, places=6)
        self.assertEqual(prof["queue_depth"], 64)
        self.assertTrue(prof["calibration_metadata"]["cuda_available"])
        self.assertEqual(prof["calibration_metadata"]["pcie_link_gen"], 4)
        self.assertEqual(prof["calibration_metadata"]["pcie_link_width"], 16)


class TestCaptureRouterTrace(unittest.TestCase):
    def test_generate_sample_deterministic_and_cli(self) -> None:
        r1 = crt.generate_sample_records(num_tokens=16, num_layers=4, num_experts=8, top_k=2, seed=7)
        r2 = crt.generate_sample_records(num_tokens=16, num_layers=4, num_experts=8, top_k=2, seed=7)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 64)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sample.jsonl"
            stats_out = Path(td) / "stats.json"
            rc = crt.main(
                [
                    "--generate-sample",
                    "--tokens",
                    "8",
                    "--layers",
                    "4",
                    "--experts",
                    "8",
                    "--top-k",
                    "2",
                    "--output",
                    str(out),
                    "--stats-out",
                    str(stats_out),
                ]
            )
            self.assertEqual(rc, 0)
            lines = out.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1 + 8 * 4)
            meta = json.loads(lines[0])
            self.assertEqual(meta["schema"], "emoe-router-trace")
            self.assertEqual(meta["num_layers"], 4)
            stats = json.loads(stats_out.read_text())
            self.assertEqual(stats["num_tokens"], 8)
            self.assertEqual(stats["num_records"], 32)
            self.assertEqual(len(stats["per_layer_entropy_bits"]), 4)

    def test_convert_jsonl_csv_and_llamacpp(self) -> None:
        jsonl_in = "\n".join(
            [
                '{"token":0,"layer":0,"expert_ids":[0,1]}',
                '{"tok":0,"layer_id":1,"experts":[2,3]}',
                '{"token":1,"layer":0,"expert_ids":[0,1]}',
                '{"token":1,"layer":1,"expert_ids":[2,3]}',
            ]
        )
        out_j, st_j = crt.convert_text(jsonl_in, fmt="auto", num_layers=2, num_experts=4)
        self.assertEqual(st_j["mean_layer_reuse"], 1.0)
        self.assertEqual(st_j["p99_layer_reuse"], 1.0)
        self.assertAlmostEqual(st_j["mean_entropy_bits"], 1.0, places=6)
        self.assertIn('"schema":"emoe-router-trace"', out_j)

        csv_in = "token,layer,expert_ids\n0,0,0;1\n0,1,2;3\n1,0,0;2\n1,1,1;3\n"
        out_c, st_c = crt.convert_text(csv_in, fmt="auto", num_layers=2, num_experts=4)
        self.assertEqual(st_c["num_tokens"], 2)
        self.assertAlmostEqual(st_c["mean_layer_reuse"], 0.5, places=6)
        self.assertIn('"expert_ids":[0,1]', out_c)

        llama_in = "\n".join(
            [
                "llama_decode: warmup complete",
                "token 0 layer 0 experts: 0 1",
                "blk.1.ffn_moe_gate: tok=0 experts=[2, 3]",
                "[router] tok=1 layer=0 selected=0,1",
                "layer=1 token=1 experts=[2,3]",
            ]
        )
        out_l, st_l = crt.convert_text(llama_in, fmt="auto", num_layers=2, num_experts=4)
        self.assertEqual(st_l["num_records"], 4)
        self.assertEqual(st_l["mean_layer_reuse"], 1.0)
        self.assertIn('"token":1,"layer":1,"expert_ids":[2,3]', out_l)

    def test_stats_entropy_and_worst_layer_skew(self) -> None:
        # Layer 0 always chooses [0] (entropy 0, top1_share 1.0); Layer 1 cycles uniformly over 0..3
        records = [
            {"token": t, "layer": 0, "expert_ids": [0]}
            for t in range(4)
        ] + [
            {"token": t, "layer": 1, "expert_ids": [t]}
            for t in range(4)
        ]
        norm, nl, ne, _ = crt.validate_and_normalize_records(records, num_layers=2, num_experts=4)
        st = crt.compute_trace_stats(norm, nl, ne)
        self.assertAlmostEqual(st["per_layer_entropy_bits"][0], 0.0, places=6)
        self.assertAlmostEqual(st["per_layer_entropy_bits"][1], math.log2(4), places=6)
        self.assertEqual(st["worst_layer_skew"]["layer"], 0)
        self.assertAlmostEqual(st["worst_layer_skew"]["top1_share"], 1.0, places=6)
        self.assertAlmostEqual(st["worst_layer_skew"]["normalized_skew"], 1.0, places=6)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            crt.convert_text("   \n# comment\n", fmt="auto")
        with self.assertRaises(ValueError):
            crt.convert_text('{"token":0,"layer":0,"expert_ids":[0,0]}\n', fmt="jsonl")
        with self.assertRaises(ValueError):
            crt.convert_text('{"token":0,"layer":2,"expert_ids":[0,1]}\n', fmt="jsonl", num_layers=2)
        with self.assertRaises(ValueError):
            crt.convert_text('{"token":0,"layer":0,"expert_ids":[0,9]}\n', fmt="jsonl", num_experts=8)
        with self.assertRaises(ValueError):
            crt.convert_text(
                '{"token":0,"layer":0,"expert_ids":[0,1]}\n{"token":0,"layer":0,"expert_ids":[2,3]}\n',
                fmt="jsonl",
            )
        with self.assertRaises(ValueError):
            crt.convert_text(
                '{"token":0,"layer":0,"expert_ids":[0,1]}\n{"token":0,"layer":2,"expert_ids":[0,1]}\n',
                fmt="jsonl",
                num_layers=3,
            )


class TestBenchRatchetFlags(unittest.TestCase):
    def test_default_and_opt_in_commands(self) -> None:
        default_cmd = bench_ratchet.build_sim_command("zipf-markov")
        self.assertEqual(
            default_cmd[-7:],
            ["sim", "--workload", "zipf-markov", "--tokens", "512", "--seed", "42", "--json"][-7:],
        )
        self.assertNotIn("--hw-profile", default_cmd)
        self.assertNotIn("--trace", default_cmd)

        opt_cmd = bench_ratchet.build_sim_command(
            "trace", hw_profile="/tmp/hw.json", trace="/tmp/t.jsonl"
        )
        self.assertIn("--trace", opt_cmd)
        self.assertIn("/tmp/t.jsonl", opt_cmd)
        self.assertIn("--hw-profile", opt_cmd)
        self.assertIn("/tmp/hw.json", opt_cmd)
        self.assertNotIn("--workload", opt_cmd)


if __name__ == "__main__":
    unittest.main()
