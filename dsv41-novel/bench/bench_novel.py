#!/usr/bin/env python3
"""Deterministic benchmark for dsv41-novel (ik_llama.cpp UD-IQ1_M) on rtx.

Measures steady-state warm decode & prefill across prose (B, C) and code (D_code),
plus peak VRAM and Linux major page faults (majflt).
METRIC = geomean(decode_tps_B, decode_tps_C, decode_tps_D_code, prefill_tps_B).
"""
import argparse, json, math, os, signal, subprocess, sys, threading, time, urllib.request

MODEL = "/models/deepseek-v4.1-flash/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf"

CODE_PROMPT = (
    "Refactor the following Rust ring-buffer staging allocator so it supports bounded zero-copy "
    "io_uring fixed buffers registered with cudaHostRegister, prevents slot aliasing across "
    "in-flight async H2D streams, and exposes clean acquire/release RAII guards. Output complete "
    "idiomatic Rust code with inline comments:\n\n"
    "pub struct StagingSlot {\n"
    "    pub ptr: *mut u8,\n"
    "    pub len: usize,\n"
    "    pub buf_index: u16,\n"
    "    pub in_flight: bool,\n"
    "}\n\n"
    "pub struct StagingRing {\n"
    "    slots: Vec<StagingSlot>,\n"
    "    head: usize,\n"
    "}\n"
)

def vram():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])

def proc_stats(pid):
    majflt, read_bytes = 0, 0
    try:
        majflt = int(open(f"/proc/{pid}/stat").read().split()[11])
    except Exception:
        pass
    try:
        for line in open(f"/proc/{pid}/io"):
            if line.startswith("read_bytes:"):
                read_bytes = int(line.split()[1])
    except Exception:
        pass
    return majflt, read_bytes

def req_one(port, prompt, n):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n,
        "stream": True,
        "temperature": 0,
        "seed": 1,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    timings, text = {}, []
    for raw in urllib.request.urlopen(req, timeout=900):
        l = raw.decode().strip()
        if not l.startswith("data:") or l.endswith("[DONE]"):
            continue
        j = json.loads(l[5:])
        if j.get("timings"):
            timings = j["timings"]
        for c in j.get("choices") or []:
            d = c.get("delta") or {}
            text.append((d.get("content") or "") + (d.get("reasoning_content") or ""))
    full = "".join(text)
    return {
        "prompt_n": timings.get("prompt_n"),
        "prefill_tps": round(timings.get("prompt_per_second", 0), 3),
        "pred_n": timings.get("predicted_n"),
        "decode_tps": round(timings.get("predicted_per_second", 0), 3),
        "draft_n": timings.get("draft_n"),
        "draft_ok": timings.get("draft_n_accepted"),
        "unique_chars": len(set(full)),
        "text_head": full[:240],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cand = json.load(open(a.candidate))
    P = json.load(open(a.prompts))
    log_path = os.path.join(os.path.dirname(a.out), "last_server.log")

    for _ in range(30):
        if vram() < 2000:
            break
        time.sleep(1)
    else:
        print(f"VRAM busy ({vram()} MiB)", file=sys.stderr)
        return 4

    base_args = [
        a.bin, "-m", MODEL,
        "--host", "127.0.0.1", "--port", str(a.port),
        "-cmoe", "-ngl", "99", "-dple", "--jinja",
        "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": 75}),
    ] + list(cand.get("args", []))

    if cand.get("taskset"):
        cmd = ["taskset", "-c", str(cand["taskset"])] + base_args
    else:
        cmd = base_args

    env = os.environ.copy()
    env.pop("GGML_CUDA_NO_PINNED", None)
    for k, v in cand.get("env", {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)

    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, cwd=os.path.dirname(a.out), stdout=logf, stderr=subprocess.STDOUT)
    peak_vram = [0]
    stop_mon = [False]
    def mon():
        while not stop_mon[0]:
            try:
                v = vram()
                if v > peak_vram[0]:
                    peak_vram[0] = v
            except Exception:
                pass
            time.sleep(0.25)
    t_mon = threading.Thread(target=mon, daemon=True)
    t_mon.start()

    res = {"candidate": cand, "steps": {}}
    rc = 0
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during load (rc={proc.returncode})")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
            if time.time() - t0 > 600:
                raise RuntimeError("load timeout")
        res["load_s"] = round(time.time() - t0, 1)
        res["idle_vram_mib"] = vram()

        res["steps"]["A_warm"] = req_one(a.port, P["A"], 32)
        m1, r1 = proc_stats(proc.pid)

        res["steps"]["B"] = req_one(a.port, P["B"], 64)
        res["steps"]["C"] = req_one(a.port, P["C"], 64)
        res["steps"]["D_code"] = req_one(a.port, CODE_PROMPT, 96)
        m2, r2 = proc_stats(proc.pid)

        res["peak_vram_mib"] = peak_vram[0]
        res["majflt_measured"] = m2 - m1
        res["read_mib_measured"] = round((r2 - r1) / (1024 * 1024), 1)

        b, c, d = res["steps"]["B"], res["steps"]["C"], res["steps"]["D_code"]
        vals = [b["decode_tps"], c["decode_tps"], d["decode_tps"], b["prefill_tps"]]
        if min(vals) <= 0:
            raise RuntimeError(f"invalid non-positive measurement: {vals}")
        for name, st in (("B", b), ("C", c), ("D_code", d)):
            if (st["pred_n"] or 0) < 32 or st["unique_chars"] < 15:
                raise RuntimeError(f"degenerate output in {name}")
        if res["peak_vram_mib"] > 24300:
            raise RuntimeError(f"VRAM ceiling exceeded: {res['peak_vram_mib']} MiB")
        res["metric"] = round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 4)
    except Exception as e:
        res["error"] = repr(e)
        print("benchmark error:", repr(e), file=sys.stderr)
        rc = 4
    finally:
        stop_mon[0] = True
        t_mon.join(timeout=2)
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(45)
        except Exception:
            proc.kill()
            proc.wait()
        logf.close()
        for _ in range(30):
            if vram() < 2000:
                break
            time.sleep(0.5)

    json.dump(res, open(a.out, "w"), indent=2)
    return rc

if __name__ == "__main__":
    sys.exit(main())
