#!/usr/bin/env python3
import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "engine" / "target" / "release" / "emoe"
WORKLOADS = ["zipf-markov", "phase-shift", "uniform-adversarial"]


def build_sim_command(
    w: str,
    *,
    hw_profile: Optional[str] = None,
    trace: Optional[str] = None,
) -> list[str]:
    if trace is not None:
        cmd = [str(BIN), "sim", "--trace", str(trace), "--seed", "42", "--json"]
    else:
        cmd = [str(BIN), "sim", "--workload", w, "--tokens", "512", "--seed", "42", "--json"]
    if hw_profile is not None:
        cmd.extend(["--hw-profile", str(hw_profile)])
    return cmd


def run_workload(
    w: str,
    *,
    hw_profile: Optional[str] = None,
    trace: Optional[str] = None,
) -> dict:
    proc = subprocess.run(
        build_sim_command(w, hw_profile=hw_profile, trace=trace),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic multi-workload emoe-sim ratchet benchmark")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    parser.add_argument("--hw-profile", default=None, help="Optional opt-in HardwareProfile JSON path")
    parser.add_argument("--trace", default=None, help="Optional opt-in router trace JSONL path")
    args = parser.parse_args()

    workloads = ["trace"] if args.trace is not None else WORKLOADS
    results = {}
    vals = []
    for w in workloads:
        data = run_workload(w, hw_profile=args.hw_profile, trace=args.trace)
        results[w] = {
            "decode_tok_s": data["decode_tok_s"],
            "ttft_ms": data["ttft_ms"],
            "nvme_throughput_mb_s": data["nvme_throughput_mb_s"],
            "vram_hit_rate": data["vram_hit_rate"],
            "ram_hit_rate": data["ram_hit_rate"],
            "nvme_miss_rate": data["nvme_miss_rate"],
            "pin_promotions": data["cache"]["pin_promotions"],
            "pin_evictions": data["cache"]["pin_evictions"],
            "evictions_vram": data["cache"]["evictions_vram"],
            "bytes_read_nvme": data["cache"]["bytes_read_nvme"],
            "avg_fetch_latency_us": data["cache"]["avg_fetch_latency_us"],
            "prefetch_useful": data["prefetch"]["useful_hits"],
            "prefetch_wasted": data["prefetch"]["wasted_prefetches"],
            "prefetch_accuracy": data["prefetch"]["accuracy"],
            "prefetch_coverage": data["prefetch"]["coverage"],
            "spec_standard_tok_s": data["speculative"]["standard_tok_s"],
            "spec_naive_mtp_tok_s": data["speculative"]["naive_mtp_tok_s"],
            "spec_adaptive_tok_s": data["speculative"]["adaptive_tok_s"],
            "spec_avg_k": data["speculative"]["avg_k_adaptive"],
            "spec_vs_naive_mtp": data["speculative"]["speedup_vs_naive_mtp"],
        }
        vals.append(max(data["decode_tok_s"], 1e-9))
        vals.append(max(data["speculative"]["adaptive_tok_s"], 1e-9))

    geomean = math.exp(sum(math.log(v) for v in vals) / len(vals))
    out = {
        "composite_geomean_tok_s": round(geomean, 4),
        "workloads": results,
    }
    if args.out is not None:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"METRIC={geomean:.4f}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
