#!/usr/bin/env python3
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "engine" / "target" / "release" / "emoe"
WORKLOADS = ["zipf-markov", "phase-shift", "uniform-adversarial"]

def run_workload(w: str) -> dict:
    proc = subprocess.run(
        [str(BIN), "sim", "--workload", w, "--tokens", "512", "--seed", "42", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())

def main() -> None:
    results = {}
    vals = []
    for w in WORKLOADS:
        data = run_workload(w)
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
    if "--out" in sys.argv:
        idx = sys.argv.index("--out")
        Path(sys.argv[idx + 1]).write_text(json.dumps(out, indent=2) + "\n")
    print(f"METRIC={geomean:.4f}")
    print(json.dumps(out))

if __name__ == "__main__":
    main()
