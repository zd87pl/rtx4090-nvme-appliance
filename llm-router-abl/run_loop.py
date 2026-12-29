#!/usr/bin/env python3
"""Autonomous agent-build-loop ratchet for llm-router latency and failover, driven by local NemoChonk."""
import json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent

ROOT = HERE.parent
TSV = HERE / "results.tsv"
RUNS = HERE / "runs"
STATE = Path(os.environ.get("ABL_STATE", Path.home() / ".cache/abl-llm-router"))
BRANCH = "perf/llm-router-abl"
MOD = "appliance/router"
PKG = MOD + "/cmd/llm-router"
KEEP_MARGIN = 1.03
ATTEMPTS = int(os.environ.get("ABL_ATTEMPTS", "12"))
AGENT_TIMEOUT = int(os.environ.get("ABL_AGENT_TIMEOUT", "1200"))
COLS = "commit\tattempt_id\tstatus\tmetric\tratio\tttft_p50_us\tttft_p99_us\tstream_kev_s\treq_s\tfailover_ms\tsecs\tsummary\n"

HINTS = [
    "Skip the blocking health probe for requests that can only go to rtx (rtx aliases, rtx/ prefixes, configured rtx models). Today handleRouted always calls rt.statuses first, so even local requests wait for a sleeping Mac.",
    "Refresh health in the background: when HealthCacheMs > 0 and a cached status exists, return the cached status immediately and refresh it asynchronously (at most one refresh at a time, or a background goroutine started lazily). Keep synchronous behavior when HealthCacheMs == 0 or there is no cache yet.",
    "If forwarding an alias request to m5 fails with a connection/dial error before any response bytes were written, and the alias has a Fallback, mark m5 offline and resend the request to the fallback model on rtx. The upstream request body must be rebuilt with the fallback model.",
    "Lower the default ProbeTimeoutMs from 2500 to 1000 and reduce the dial timeout used for the remote backend to about 1 second. Do not go below 1000 ms for probes.",
    "Avoid full JSON decode and re-encode on the hot path: validate the body once, extract only the top-level model value, and splice the new model string into the original bytes instead of re-marshalling the whole map. Fall back to the old path for unusual input (escaped keys, duplicate model keys).",
    "Tune the upstream transport: set MaxIdleConnsPerHost (default is only 2) to 64, give the ReverseProxy a sync.Pool-based BufferPool, and pre-size the request body buffer from Content-Length.",
    "Make per-request logging cheaper without removing it: build the line with fewer allocations or write it through a non-blocking buffered writer. Also replace fmt.Sprint for Content-Length with strconv.",
    "Detect a peer that went to sleep while a request waits for response headers: for alias requests with a Fallback sent to the remote backend, if no headers arrive after about 1 second, probe the peer's /v1/models. Only if that probe fails, cancel the attempt and resend to the fallback. If the probe succeeds, keep waiting. This is the sleep_immediate scenario.",
    "Deduplicate concurrent health probes (singleflight) so many simultaneous requests trigger only one probe round.",
    "Reduce allocations in route() and ServeHTTP: avoid repeated strings.ToLower, precompute decisions for aliases, and set response headers without extra copies.",
    "Look at the current measurements and pick the single most promising remaining improvement that has not been tried successfully.",
    "Revisit the most promising failed or discarded idea from the history and implement a simpler, correct version of it.",
]

def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def sh(*cmd, check=True):
    return subprocess.run(list(cmd), cwd=ROOT, capture_output=True, text=True, check=check)

def head():
    return sh("git", "rev-parse", "--short", "HEAD").stdout.strip()

def checks(out, ref=None, ref_metric=100.0, save=None, skip=False):
    env = dict(os.environ, BENCH_OUT=str(out), REF_METRIC=str(ref_metric), ABL_STATE=str(STATE))
    for k, v in (("REF_BIN", ref), ("SAVE_BIN", save), ("SKIP_GATES", "1" if skip else None)):
        env.pop(k, None)
        if v:
            env[k] = str(v)
    Path(out).unlink(missing_ok=True)
    p = subprocess.run([str(HERE / "checks.sh")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1500)
    data = json.loads(Path(out).read_text()) if p.returncode == 0 and Path(out).exists() else None
    return data, p.stdout + p.stderr

def row(commit, aid, status, metric, data, secs, summary):
    if not TSV.exists():
        TSV.write_text(COLS)
    s = " ".join(summary.split())[:240]
    if data:
        c = data["candidate"]
        nums = [f"{metric:.2f}", f"{data['ratio']:.4f}", f"{c['ttft_overhead_p50_us']:.0f}", f"{c['ttft_overhead_p99_us']:.0f}",
                f"{c['stream_events_per_s']/1000:.0f}", f"{c['concurrent_req_per_s']:.0f}", f"{c['failover_gmean_ms']:.0f}"]
    else:
        nums = ["fail"] + ["-"] * 6
    with TSV.open("a") as f:
        f.write("\t".join([commit, aid, status, *nums, str(int(secs)), s]) + "\n")

def rows():
    if not TSV.exists():
        return []
    return [l.split("\t") for l in TSV.read_text().splitlines()[1:] if l.strip()]

def build_head(dst):
    with tempfile.TemporaryDirectory(dir=STATE) as d:
        tar = subprocess.run(["git", "archive", "HEAD", MOD], cwd=ROOT, capture_output=True, check=True).stdout
        subprocess.run(["tar", "x", "-C", d], input=tar, check=True)
        subprocess.run([str(HERE / "sandbox.sh"), d, f"{d}/{MOD}", "env", "CGO_ENABLED=0", "go", "build", "-trimpath", "-o", f"{d}/bin", "./cmd/llm-router"], check=True)
        shutil.copy(f"{d}/bin", dst)

def sources():
    return {p.name: p.read_text() for p in (ROOT / PKG).glob("*.go") if not p.name.endswith("_test.go")}

def main():
    os.environ["ABL_STATE"] = str(STATE)
    RUNS.mkdir(exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    br = sh("git", "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if br != BRANCH:
        say(f"NOT STARTING: expected {BRANCH}, on {br}"); sys.exit(2)
    sh("git", "checkout", "HEAD", "--", PKG); sh("git", "clean", "-fdq", PKG)
    best_bin, cand_bin = STATE / "best.bin", STATE / "cand.bin"

    if not rows():
        t = time.time()
        data, log = checks(RUNS / "baseline_bench.json", save=STATE / "base.bin")
        (RUNS / "baseline_checks.log").write_text(log)
        if not data:
            say("Baseline failed\n" + log[-3000:]); sys.exit(1)
        row(head(), "baseline", "baseline", 100.0, data, time.time() - t, "Unmodified llm-router from feat/unified-tailscale-llm-router")
        sh("git", "add", "llm-router-abl"); sh("git", "commit", "-qm", "chore(llm-router-abl): record baseline")
        say("[baseline] metric=100", json.dumps(data["candidate"]))
    build_head(best_bin)

    kept = [r for r in rows() if r[2] in ("baseline", "keep")][-1]
    best = float(kept[3])
    best_data = json.loads((RUNS / f"{kept[1]}_bench.json").read_text())["candidate"]
    done = len([r for r in rows() if r[1].startswith("a")])
    program = (HERE / "program.md").read_text()
    errors = 0
    for idx in range(done + 1, ATTEMPTS + 1):
        aid, t = f"a{idx}", time.time()
        hint = HINTS[(idx - 1) % len(HINTS)]
        hist = "\n".join(f"{r[1]} [{r[2]}] ratio={r[4]}: {r[11]}" for r in rows()[1:]) or "(none yet)"
        prompt = (f"{program}\n## Current best measurements\n{json.dumps(best_data, indent=1)}\n\n## Previous attempts\n{hist}\n\n"
                  f"## YOUR TASK ({aid})\n{hint}\n")
        say(f"[{aid}] NemoChonk working: {hint[:90]}")
        before = sources()
        with tempfile.TemporaryDirectory(dir=STATE, prefix="agent.") as d:
            mod = Path(d) / "mod"
            (mod / "cmd/llm-router").mkdir(parents=True)
            shutil.copy(ROOT / MOD / "go.mod", mod / "go.mod")
            for p in (ROOT / PKG).glob("*.go"):
                shutil.copy(p, mod / "cmd/llm-router" / p.name)
            try:
                summary, ok, out = agent.run_agent(mod, prompt, RUNS / f"{aid}_agent.log", time.time() + AGENT_TIMEOUT)
                errors = 0
            except Exception as e:
                summary, ok, out = "", False, f"agent error: {e}"
                errors += 1
            after = {p.name: p.read_text() for p in (mod / "cmd/llm-router").glob("*.go") if p.is_file() and not p.is_symlink() and not p.name.endswith("_test.go")}
        summary = summary or hint[:150]
        data, status, metric = None, "fail", 0.0
        if not ok:
            summary = f"{summary} | {out.strip()[-120:]}"
        elif after == before:
            status, summary = "noop", "no change: " + summary
        else:
            for n, c in after.items():
                (ROOT / PKG / n).write_text(c)
            sh("git", "add", "-N", PKG)
            (RUNS / f"{aid}.diff").write_text(sh("git", "diff", "--", PKG).stdout)
            say(f"[{aid}] checking: {summary[:120]}")
            data, log = checks(RUNS / f"{aid}_bench.json", best_bin, best, cand_bin)
            (RUNS / f"{aid}_checks.log").write_text(log)
            if not data:
                summary = f"{summary} | {log.strip().splitlines()[-1][:120] if log.strip() else 'checks failed'}"
            else:
                ratio, status = data["ratio"], "discard"
                if ratio >= KEEP_MARGIN:
                    d2, _ = checks(RUNS / f"{aid}_confirm.json", best_bin, best, skip=True)
                    r2 = d2["ratio"] if d2 else 0.0
                    say(f"[{aid}] ratio {ratio:.4f}, confirmation {r2:.4f}")
                    if r2 >= KEEP_MARGIN - 0.01:
                        status = "keep"
                    ratio = math.sqrt(ratio * r2) if r2 else ratio
                    data["ratio"] = ratio
                metric = best * ratio
        if status == "keep":
            sh("git", "add", PKG)
            sh("git", "commit", "-qm", f"perf(router): {aid} metric={metric:.2f}\n\n{summary}")
            best, best_data = metric, data["candidate"]
            shutil.copy(cand_bin, best_bin)
            row(head(), aid, status, metric, data, time.time() - t, summary)
        else:
            sh("git", "reset", "-q", "--", PKG)
            sh("git", "checkout", "HEAD", "--", PKG); sh("git", "clean", "-fdq", PKG)
            row(head(), aid, status, metric, data, time.time() - t, summary)
        sh("git", "add", "llm-router-abl"); sh("git", "commit", "-qm", f"chore(llm-router-abl): {aid} {status}")
        say(f"[{aid}] {status} metric={metric:.2f} best={best:.2f} ({time.time()-t:.0f}s) {summary[:160]}")
        if errors >= 3:
            say("Stopping: model endpoint failed 3 times in a row"); sys.exit(3)

    if best > 100 and not (RUNS / "final_bench.json").exists():
        data, log = checks(RUNS / "final_bench.json", STATE / "base.bin", 100.0) if (STATE / "base.bin").exists() else (None, "")
        if data:
            row(head(), "final", "verify", 100 * data["ratio"], data, 0, "Final kept code measured directly against the original baseline")
            sh("git", "add", "llm-router-abl"); sh("git", "commit", "-qm", "chore(llm-router-abl): final verification")
            say(f"[final] metric vs original = {100*data['ratio']:.2f}")
    say("LOOP DONE")

if __name__ == "__main__":
    main()
