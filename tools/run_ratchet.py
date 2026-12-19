#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RESULTS_TSV = ROOT / "results.tsv"
HISTORY_JSON = RUNS_DIR / "metrics_history.json"
ENV = os.environ.copy()
ENV["PATH"] = f"{Path.home()}/.local/bin:{Path.home()}/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:" + ENV.get("PATH", "")

HINTS = [
    (
        "a1",
        "Lookahead Prefetcher Confidence Gating & Anti-Pollution (engine/crates/emoe-prefetch)",
        "Focus ONLY on engine/crates/emoe-prefetch/src/. On uniform-adversarial, the prefetcher wastes ~40,529 prefetches (6.4% accuracy), polluting VRAM/RAM and burning PCIe/NVMe bandwidth. Also on phase-shift, accuracy is only 50%. Add adaptive confidence/entropy gating, exponential decay / sliding window on transition counts so phase shifts adapt quickly, and throttle/suppress prefetching when recent hit accuracy drops below a break-even threshold."
    ),
    (
        "a2",
        "3-Tier Cache Pinning & Replacement Policy (engine/crates/emoe-cache)",
        "Focus ONLY on engine/crates/emoe-cache/src/. Look at the huge pin thrashing (pin_promotions ~10,705 vs pin_evictions ~10,672 on zipf-markov) and high VRAM/RAM evictions. Optimize the 3-tier replacement/admission/pinning policy (e.g., frequency-with-decay / W-TinyLFU or segmented LRU + hysteresis for pin promotion/eviction + avoiding VRAM pollution on one-shot cold misses) to increase VRAM hit rate and reduce NVMe misses across zipf-markov, phase-shift, and uniform-adversarial."
    ),
    (
        "a3",
        "Cache-Aware Speculative Decoding K-Controller (engine/crates/emoe-speculative)",
        "Focus ONLY on engine/crates/emoe-speculative/src/. Currently cache-aware-adaptive achieves Avg K ~1.00 on zipf-markov (40.69 tok/s vs 36.61 standard) and ~0.95 on phase-shift (29.83 tok/s). Analyze cost_model.rs and gate.rs carefully and improve the dynamic K selection / expected-speedup optimization (e.g. searching optimal K in 0..=max_k using tighter hit-rate / cold-miss overlap accounting and EWMA hit-rate tracking) without hurting uniform-adversarial (which should stay gated at K=0)."
    ),
    (
        "a4",
        "Higher-Order / Top-K Transition Prediction & Prefetch Budget Tuning (engine/crates/emoe-prefetch + emoe-cache)",
        "Focus on engine/crates/emoe-prefetch/src/ and/or engine/crates/emoe-cache/src/. Push useful prefetch coverage higher on zipf-markov and phase-shift while keeping wasted prefetches minimal on uniform-adversarial (e.g., blending per-layer global frequency + markov transitions with adaptive confidence threshold, or RAM-tier prefetch admission without evicting hot VRAM experts)."
    ),
    (
        "a5",
        "Joint Tuning & Remaining Bottleneck Optimization (emoe-cache / emoe-prefetch / emoe-speculative)",
        "Inspect the latest per-workload metrics across zipf-markov, phase-shift, and uniform-adversarial, identify the single highest-leverage remaining bottleneck across emoe-cache, emoe-prefetch, or emoe-speculative, and make one clean, well-tested optimization to push the composite geometric mean score even higher."
    ),
]

def sh(cmd, check=True, timeout=None):
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=ENV,
        shell=isinstance(cmd, str),
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )

def head_sha():
    return sh("git rev-parse --short HEAD").stdout.strip()

def run_checks(bench_out: Path):
    env = ENV.copy()
    env["BENCH_OUT"] = str(bench_out)
    p = subprocess.run(["./checks.sh"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    metric = None
    for line in p.stdout.splitlines():
        if line.startswith("METRIC="):
            metric = float(line.split("=", 1)[1].strip())
    data = json.loads(bench_out.read_text()) if bench_out.exists() else None
    return p.returncode == 0 and metric is not None, metric, data, p.stdout, p.stderr

def append_tsv(commit, attempt_id, status, metric, summary):
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text("commit\tattempt_id\tstatus\tmetric\tsummary\n")
    s = " ".join(summary.replace("\t", " ").splitlines())[:160]
    m = f"{metric:.4f}" if metric is not None else "fail"
    with RESULTS_TSV.open("a") as f:
        f.write(f"{commit}\t{attempt_id}\t{status}\t{m}\t{s}\n")

def main():
    RUNS_DIR.mkdir(exist_ok=True)
    history = []

    # Baseline (a0)
    b_out = RUNS_DIR / "a0_metrics.json"
    ok, base_metric, base_data, out, err = run_checks(b_out)
    if not ok:
        print("Baseline checks failed!", out, err, file=sys.stderr)
        sys.exit(1)
    best_metric = base_metric
    base_sha = head_sha()
    append_tsv(base_sha, "a0", "baseline", base_metric, "Initial baseline before ratchet optimizations")
    entry0 = {
        "attempt_id": "a0",
        "status": "baseline",
        "commit": base_sha,
        "metric": base_metric,
        "delta_pct_vs_baseline": 0.0,
        "title": "Baseline (initial Antigravity build)",
        "summary": "Initial baseline across zipf-markov, phase-shift, and uniform-adversarial.",
        "metrics": base_data,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (RUNS_DIR / "a0.json").write_text(json.dumps(entry0, indent=2) + "\n")
    history.append(entry0)
    print(f"[a0] baseline metric={base_metric:.4f} sha={base_sha}", flush=True)

    for attempt_id, title, hint in HINTS:
        t0 = time.time()
        pre_sha = head_sha()
        latest_kept = [h for h in history if h["status"] in ("baseline", "keep")][-1]
        tsv_text = RESULTS_TSV.read_text()

        prompt = f"""You are running iteration {attempt_id} of an automated agent-build-loop ratchet on this repository.

CURRENT SCOREBOARD (results.tsv):
{tsv_text}

CURRENT BEST METRIC: {best_metric:.4f} (composite geometric mean of decode_tok_s and speculative.adaptive_tok_s across zipf-markov, phase-shift, uniform-adversarial).
LATEST KEPT DETAILED METRICS:
{json.dumps(latest_kept["metrics"], indent=2)}

HARD RULES (from program.md):
- NEVER edit any Protected file: program.md, checks.sh, tools/**, engine/crates/emoe-sim/**, engine/crates/emoe-cli/**, appliance/**.
- ONLY edit files under: engine/crates/emoe-cache/src/**, engine/crates/emoe-prefetch/src/**, engine/crates/emoe-speculative/src/**, engine/crates/emoe-format/src/**, engine/crates/emoe-io/src/**.
- Do NOT run git commit or git push (the ratchet driver handles commit/revert).
- Make ONE focused, genuine algorithmic optimization, run `./checks.sh` to verify tests pass and check the new METRIC, and keep your code clean and well-tested.

TARGET FOR THIS ITERATION ({attempt_id} — {title}):
{hint}

End your response with a single line starting with: SUMMARY: <concise 1-sentence description of what you changed and why>
"""
        print(f"[{attempt_id}] invoking agy gemini-helium-xhigh ({title})...", flush=True)
        agy_p = subprocess.run(
            [
                "agy",
                "--model", "gemini-helium-xhigh",
                "--effort", "xhigh",
                "--mode", "auto",
                "--dangerously-skip-permissions",
                "-p", prompt,
            ],
            cwd=ROOT,
            env=ENV,
            capture_output=True,
            text=True,
            timeout=300,
        )
        wall_s = round(time.time() - t0, 1)

        summary = title
        for line in reversed(agy_p.stdout.splitlines()):
            if line.strip().startswith("SUMMARY:"):
                summary = line.strip()[len("SUMMARY:"):].strip()
                break

        changed = sh("git diff --name-only HEAD").stdout.strip().splitlines()
        m_out = RUNS_DIR / f"{attempt_id}_metrics.json"
        ok, metric, m_data, c_out, c_err = run_checks(m_out)

        if ok and changed and metric > best_metric + 0.005:
            status = "keep"
            best_metric = metric
            sh("git add engine/crates/")
            sh(["git", "commit", "-m", f"perf(engine): {attempt_id} {summary[:72]}"])
            commit_sha = head_sha()
        else:
            status = "discard"
            if not changed:
                reason = "No editable files changed"
            elif not ok:
                reason = "checks.sh failed (tests or protected file)"
            else:
                reason = f"Did not beat bar ({metric:.4f} <= {best_metric:.4f})"
            summary = f"{summary} [discarded: {reason}]"
            # Revert all working tree changes in engine/
            sh("git checkout -- .")
            sh("git clean -fd engine/")
            commit_sha = pre_sha

        delta_pct = round(((metric - base_metric) / base_metric) * 100.0, 2) if metric is not None else None
        append_tsv(commit_sha, attempt_id, status, metric, summary)
        entry = {
            "attempt_id": attempt_id,
            "status": status,
            "commit": commit_sha,
            "metric": metric,
            "delta_pct_vs_baseline": delta_pct,
            "wall_seconds": wall_s,
            "changed_files": changed,
            "title": title,
            "summary": summary,
            "metrics": m_data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        (RUNS_DIR / f"{attempt_id}.json").write_text(json.dumps(entry, indent=2) + "\n")
        history.append(entry)
        HISTORY_JSON.write_text(json.dumps(history, indent=2) + "\n")
        print(f"[{attempt_id}] status={status} metric={metric} delta={delta_pct}% wall={wall_s}s sha={commit_sha}", flush=True)

    HISTORY_JSON.write_text(json.dumps(history, indent=2) + "\n")
    sh("git add results.tsv runs/")
    sh("git commit -m 'chore(ratchet): record agent-build-loop optimization results and metrics'")
    sh("git push origin main")
    print("=== RATCHET COMPLETE ===", flush=True)

if __name__ == "__main__":
    main()
