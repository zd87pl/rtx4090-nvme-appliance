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
        "emoe-prefetch",
        "Prefetch Confidence Gating & Phase-Shift Decay",
        "Edit ONLY engine/crates/emoe-prefetch/src/ (read only files in that crate). On uniform-adversarial, 40,529 wasted prefetches (6.4% accuracy) pollute VRAM/RAM and burn PCIe/NVMe bandwidth; on phase-shift, accuracy is 50%. Add adaptive confidence gating (e.g. skip prefetching when recent EWMA accuracy or transition probability is low, and decay old transition counts so phase shifts adapt quickly). Make ONE focused, clean change, run `cargo test --manifest-path engine/Cargo.toml -p emoe-prefetch` once, and finish immediately."
    ),
    (
        "a2",
        "emoe-cache",
        "3-Tier Cache Pin Hysteresis & Anti-Pollution",
        "Edit ONLY engine/crates/emoe-cache/src/ (read only files in that crate). Baseline shows massive pin thrashing (10,705 pin_promotions vs 10,672 pin_evictions on zipf-markov) and high VRAM evictions. Optimize the 3-tier replacement/admission/pinning policy (hysteresis on pin promotion/eviction, frequency decay or segmented admission so one-shot cold misses don't evict hot VRAM experts) to raise VRAM hit rate and cut NVMe misses across all 3 workloads. Make ONE focused change, run `cargo test --manifest-path engine/Cargo.toml -p emoe-cache` once, and finish immediately."
    ),
    (
        "a3",
        "emoe-speculative",
        "Cache-Aware Speculative Decoding K-Controller",
        "Edit ONLY engine/crates/emoe-speculative/src/ (read only files in that crate). Analyze cost_model.rs and gate.rs and optimize dynamic K selection (0..=max_k) and hit-rate estimation to maximize adaptive speculative tok/s on zipf-markov and phase-shift while keeping uniform-adversarial safely gated at K=0. Make ONE focused change, run `cargo test --manifest-path engine/Cargo.toml -p emoe-speculative` once, and finish immediately."
    ),
    (
        "a4",
        "emoe-prefetch",
        "Higher-Coverage Markov + Frequency Lookahead Predictor",
        "Edit ONLY engine/crates/emoe-prefetch/src/ (read only files in that crate). Now that wasted prefetches are controlled, improve useful prefetch coverage on zipf-markov and phase-shift (e.g. top-K transition candidates or blending transition probability with layer-hotness prior when confidence is high) without re-introducing wasted prefetches on uniform-adversarial. Make ONE focused change, run `cargo test --manifest-path engine/Cargo.toml -p emoe-prefetch` once, and finish immediately."
    ),
    (
        "a5",
        "emoe-cache",
        "Prefetch-Aware Tier Admission & RAM-Tier Retention",
        "Edit ONLY engine/crates/emoe-cache/src/ (read only files in that crate). Look at the latest metrics across all 3 workloads and eliminate the biggest remaining cache bottleneck (e.g. smarter RAM-tier eviction / frequency-recency balance / prefetch admission so RAM hits stay high and NVMe misses drop further). Make ONE focused change, run `cargo test --manifest-path engine/Cargo.toml -p emoe-cache` once, and finish immediately."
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

def compact_metrics(m: dict) -> str:
    lines = [f"composite_geomean_tok_s={m['composite_geomean_tok_s']}"]
    for w, d in m["workloads"].items():
        lines.append(
            f"  {w}: decode={d['decode_tok_s']:.2f} tok/s, spec_adaptive={d['spec_adaptive_tok_s']:.2f} (avg_k={d['spec_avg_k']:.2f}), "
            f"vram_hit={d['vram_hit_rate']*100:.1f}%, ram_hit={d['ram_hit_rate']*100:.1f}%, nvme_miss={d['nvme_miss_rate']*100:.1f}%, "
            f"pin_promo={d['pin_promotions']}/evict={d['pin_evictions']}, "
            f"prefetch_acc={d['prefetch_accuracy']*100:.1f}% cov={d['prefetch_coverage']*100:.1f}% wasted={d['prefetch_wasted']}"
        )
    return "\n".join(lines)

def main():
    RUNS_DIR.mkdir(exist_ok=True)
    # Clean any partial working tree edits from interrupted run
    sh("git checkout -- engine/ || true")
    sh("git clean -fd engine/ || true")

    # Reset results.tsv and history cleanly from current HEAD (a0)
    if RESULTS_TSV.exists():
        RESULTS_TSV.unlink()
    history = []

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

    for attempt_id, crate, title, hint in HINTS:
        t0 = time.time()
        pre_sha = head_sha()
        latest_kept = [h for h in history if h["status"] in ("baseline", "keep")][-1]
        tsv_text = RESULTS_TSV.read_text()

        prompt = f"""You are running iteration {attempt_id} of an automated agent-build-loop ratchet.
Be fast and surgical: read ONLY files in engine/crates/{crate}/src/, apply ONE focused optimization, run `cargo test --manifest-path engine/Cargo.toml -p {crate}` ONCE, and stop immediately. Do NOT run ./checks.sh or git commit (the outer ratchet driver handles that).

CURRENT SCOREBOARD:
{tsv_text}

CURRENT BEST METRIC: {best_metric:.4f}
LATEST KEPT METRICS:
{compact_metrics(latest_kept["metrics"])}

HARD RULES:
- ONLY edit files under engine/crates/{crate}/src/.
- NEVER touch program.md, checks.sh, tools/, engine/crates/emoe-sim/, engine/crates/emoe-cli/, or appliance/.

TASK ({attempt_id} — {title}):
{hint}

End with a single line: SUMMARY: <concise 1-sentence description of what you changed and why>
"""
        print(f"[{attempt_id}] invoking agy gemini-helium-high ({title})...", flush=True)
        stdout_text = ""
        timed_out = False
        try:
            agy_p = subprocess.run(
                [
                    "agy",
                    "--model", "gemini-helium-high",
                    "--effort", "high",
                    "--mode", "auto",
                    "--dangerously-skip-permissions",
                    "-p", prompt,
                ],
                cwd=ROOT,
                env=ENV,
                capture_output=True,
                text=True,
                timeout=150,
            )
            stdout_text = agy_p.stdout
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_text = (exc.stdout or b"").decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")

        wall_s = round(time.time() - t0, 1)
        summary = title
        for line in reversed(stdout_text.splitlines()):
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
                reason = "timeout before edits" if timed_out else "no editable files changed"
            elif not ok:
                reason = "checks.sh failed"
            else:
                reason = f"did not beat bar ({metric:.4f} <= {best_metric:.4f})"
            summary = f"{summary} [discarded: {reason}]"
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
    sh("git add tools/run_ratchet.py results.tsv runs/")
    sh("git commit -m 'chore(ratchet): record agent-build-loop optimization results and metrics'")
    sh("git push origin main")
    print("=== RATCHET COMPLETE ===", flush=True)

if __name__ == "__main__":
    main()
