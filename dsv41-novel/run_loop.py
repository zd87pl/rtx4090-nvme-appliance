#!/usr/bin/env python3
"""Autonomous agent-build-loop ratchet for DeepSeek-V4.1-Flash novel RTX 4090 speedups (dsv41-novel)."""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TSV = HERE / "results.tsv"
RUNS = HERE / "runs"
BRANCH = "feat/novel-rtx4090-speedups-abl"
KEEP_MARGIN = 1.01
ATTEMPTS = int(os.environ.get("ABL_ATTEMPTS", "8"))
AGENT_TIMEOUT = int(os.environ.get("ABL_AGENT_TIMEOUT", "1800"))
ENV = os.environ.copy()
ENV["PATH"] = f"{Path.home()}/.local/bin:" + ENV.get("PATH", "")

HINTS = [
    "Reclaim idle VRAM + P-core pinning + ngram-mod: set --moe-cache-mib 15000, taskset 0,2,4,6,8,10,12,14 with -t 8, and --spec-type ngram-mod:n_max=6,n_min=2,ngram_size_n=8 in dsv41-novel/candidate.json.",
    "Compiler & Ada sm_89 MMQ fix: patch ggml/src/ggml-cuda/mmq.cuh (cap smpbo <= 99 KiB / graceful fallback), set -DGGML_LTO=ON and -DGGML_CUDA_FORCE_CUBLAS=OFF in candidate.json cmake_args, and drop GGML_CUDA_NO_PINNED=1.",
    "Engram PLE O_DIRECT + token-start io_uring prefetch + bounded LRU: isolate per_layer_token_embd reads from the Linux page cache so Engram faults stop evicting MoE experts from the 125 GiB RAM.",
    "Bounded zero-copy staging ring (16 x 8 MiB) registered via mlock -> IORING_REGISTER_BUFFERS -> cudaHostRegister (safe on kernel 7.0.0) + async L/L+1 CUDA-stream DMA overlap.",
    "Tune MoE cache replacement policy (--moe-cache-policy classlru vs lru) and decayed-CRF / hysteresis admission in ik_llama.cpp src/.",
    "Audit CPU AVX-VNNI flags (-march=raptorlake / HAVE_VNNI256) and sweep -t 8 vs 10 vs 12 on P-cores.",
    "DSPARK 0% acceptance isolation & fix in ik_llama.cpp (verify attn_mask, kv_pos, hidden-state tap h_37..39).",
    "Measure IQ1_M CPU miss BW; ONLY if < 45.1 GB/s, prototype simultaneous GPU+CPU split-expert execution.",
]

def sh(cmd, check=False):
    return subprocess.run(cmd, cwd=ROOT, env=ENV, shell=isinstance(cmd, str), capture_output=True, text=True, check=check)

def head_sha():
    return sh("git rev-parse --short HEAD").stdout.strip()

def run_checks(out: Path):
    env = ENV.copy()
    env["BENCH_OUT"] = str(out)
    p = subprocess.run([str(HERE / "checks.sh")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    metric = None
    for line in p.stdout.splitlines():
        if line.startswith("METRIC="):
            metric = float(line.split("=", 1)[1])
    data = json.loads(out.read_text()) if out.exists() else None
    return p.returncode, metric, data, p.stdout + p.stderr

def append_tsv(commit, attempt_id, status, metric, summary):
    if not TSV.exists():
        TSV.write_text("commit\tattempt_id\tstatus\tmetric\tsummary\n")
    s = " ".join(summary.replace("\t", " ").splitlines())[:220]
    m = f"{metric:.4f}" if metric is not None else "fail"
    with TSV.open("a") as f:
        f.write(f"{commit}\t{attempt_id}\t{status}\t{m}\t{s}\n")

def current_best():
    if not TSV.exists():
        return None
    best = None
    for line in TSV.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 4 and parts[2] in ("baseline", "keep"):
            try:
                v = float(parts[3])
                if best is None or v > best:
                    best = v
            except ValueError:
                pass
    return best

def next_attempt_index():
    if not TSV.exists():
        return 1
    n = 0
    for line in TSV.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1].startswith("a"):
            try:
                n = max(n, int(parts[1][1:]))
            except ValueError:
                pass
    return n + 1

def revert_candidate():
    sh("git checkout HEAD -- dsv41-novel/src dsv41-novel/candidate.json")
    sh("git clean -fd dsv41-novel/src")

def main():
    RUNS.mkdir(exist_ok=True)
    branch = sh("git rev-parse --abbrev-ref HEAD").stdout.strip()
    if branch != BRANCH:
        print(f"NOT STARTING: expected branch {BRANCH}, on {branch}", flush=True)
        sys.exit(2)
    if sh(["agy", "login", "--status"]).returncode != 0:
        print("NOT STARTING: agy is not signed in (run: agy login --no-browser)", flush=True)
        sys.exit(3)

    best = current_best()
    if best is None:
        revert_candidate()
        rc, base, base_data, log = run_checks(RUNS / "baseline_bench.json")
        if rc != 0 or base is None:
            print("Baseline checks failed rc=", rc, log[-3000:], file=sys.stderr)
            sys.exit(1)
        best = base
        append_tsv(head_sha(), "baseline", "baseline", base, "Untouched ik_llama.cpp UD-IQ1_M baseline (--moe-cache-mib 7000, -t 16, NO_PINNED=1)")
        sh("git add dsv41-novel/results.tsv dsv41-novel/runs")
        sh(["git", "commit", "-q", "-m", "chore(dsv41-novel): record baseline"])
        print(f"[baseline] metric={base:.4f}", flush=True)

    start_idx = next_attempt_index()
    for offset in range(ATTEMPTS):
        idx = start_idx + offset
        aid = f"a{idx}"
        hint = HINTS[(idx - 1) % len(HINTS)]
        prompt = (
            f"You are running iteration {aid} of an automated agent-build-loop ratchet on rtx.\n"
            "Read dsv41-novel/program.md, docs/DAY1_DIAGNOSTICS.md, and docs/NOVEL_RTX4090_SPEEDUPS.md.\n"
            "Apply ONE focused optimization, then stop. Do NOT run checks.sh, llama-server, benchmarks, systemctl, or git commit.\n\n"
            f"CURRENT SCOREBOARD (dsv41-novel/results.tsv):\n{TSV.read_text()}\n"
            f"CURRENT BEST METRIC: {best:.4f}\n\n"
            "EDITABLE: dsv41-novel/candidate.json and files under dsv41-novel/src/. Everything else is protected.\n\n"
            f"TASK ({aid}): {hint}\n\n"
            "End with a single line: SUMMARY: <one sentence describing what you changed and why>\n"
        )
        print(f"[{aid}] invoking agy gemini-helium-high ...", flush=True)
        out_text = ""
        try:
            p = subprocess.run(
                ["agy", "--model", "gemini-helium-high", "--effort", "high", "--mode", "auto",
                 "--dangerously-skip-permissions", "-p", prompt],
                cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=AGENT_TIMEOUT,
            )
            out_text = p.stdout + "\n" + p.stderr
        except subprocess.TimeoutExpired as e:
            out_text = (e.stdout or "") + "\nTIMEOUT"
        (RUNS / f"{aid}_agent.log").write_text(out_text)

        summary = hint[:120]
        for line in reversed(out_text.splitlines()):
            if line.strip().startswith("SUMMARY:"):
                summary = line.split("SUMMARY:", 1)[1].strip()
                break

        rc, metric, data, clog = run_checks(RUNS / f"{aid}_bench.json")
        (RUNS / f"{aid}_checks.log").write_text(clog)
        if rc == 0 and metric is not None and metric >= best * KEEP_MARGIN:
            best = metric
            sh("git add dsv41-novel/candidate.json dsv41-novel/src")
            sh(["git", "commit", "-q", "-m", f"perf(dsv41-novel): {aid} metric={metric:.4f}"])
            append_tsv(head_sha(), aid, "keep", metric, summary)
            sh("git add dsv41-novel/results.tsv dsv41-novel/runs")
            sh(["git", "commit", "-q", "--amend", "--no-edit"])
            print(f"[{aid}] KEEP metric={metric:.4f} ({summary})", flush=True)
        else:
            revert_candidate()
            append_tsv(head_sha(), aid, "discard" if rc == 0 else f"fail({rc})", metric, summary)
            sh("git add dsv41-novel/results.tsv dsv41-novel/runs")
            sh(["git", "commit", "-q", "-m", f"chore(dsv41-novel): {aid} discard/fail"])
            print(f"[{aid}] DISCARD/FAIL rc={rc} metric={metric} ({summary})", flush=True)

if __name__ == "__main__":
    main()
