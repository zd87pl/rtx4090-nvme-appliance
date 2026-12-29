#!/usr/bin/env python3
"""Minimal tool-calling coding agent for an OpenAI-compatible endpoint (NemoChonk via llama-swap).

It has no shell. It can only edit non-test *.go files in one directory and run
gofmt / go vet / go test inside the network-less sandbox.
"""
import json, os, re, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ.get("ABL_LLM_BASE", "http://127.0.0.1:8081")
MODEL = os.environ.get("ABL_MODEL", "nemochonk-nano")
EFFORT = os.environ.get("ABL_EFFORT", "low")
MAX_TURNS = int(os.environ.get("ABL_MAX_TURNS", "24"))
MAX_TOKENS = int(os.environ.get("ABL_MAX_TOKENS", "8000"))

def tool(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": req}}}

TOOLS = [
    tool("edit", "Replace one exact, unique snippet in a Go file.", {"file": "file name, e.g. main.go", "old": "existing snippet (must occur exactly once)", "new": "replacement text"}, ["file", "old", "new"]),
    tool("create_file", "Create (or overwrite a file you created) a new Go file in package main.", {"file": "new file name ending in .go", "content": "full file content"}, ["file", "content"]),
    tool("read_file", "Show the current content of a file.", {"file": "file name"}, ["file"]),
    tool("check", "Run gofmt, go vet and go test on your changes.", {}, []),
    tool("finish", "Finish the task. Changes must pass check.", {"summary": "one sentence: what you changed and why"}, ["summary"]),
]

def log(f, s):
    f.write(s + "\n"); f.flush()

def wait_for_gpu(f, limit=1800):
    """Do not evict another model someone is using; wait for it to go idle."""
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            running = json.load(urllib.request.urlopen(BASE + "/running", timeout=10))
        except Exception:
            return
        running = running.get("running") or [] if isinstance(running, dict) else running
        others = [m.get("model") for m in running if m.get("model") != MODEL]
        if not others:
            return
        log(f, f"[wait] other model loaded: {others}")
        time.sleep(60)

def chat(messages, f):
    body = {"model": MODEL, "messages": messages, "tools": TOOLS, "max_tokens": MAX_TOKENS,
            "reasoning_effort": EFFORT, "temperature": 0.7}
    err = None
    for i in range(3):
        wait_for_gpu(f)
        try:
            req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            t = time.time()
            d = json.load(urllib.request.urlopen(req, timeout=900))
            tm = d.get("timings", {})
            log(f, f"[llm] {time.time()-t:.0f}s prompt={tm.get('prompt_n')} cached={tm.get('cache_n')} gen={tm.get('predicted_n')} tg={tm.get('predicted_per_second', 0):.1f} finish={d['choices'][0].get('finish_reason')}")
            return d["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:500]!r}"
        except Exception as e:
            err = repr(e)
        log(f, "[llm error] " + err)
        time.sleep(10 * (i + 1))
    raise RuntimeError(err)

def replace_once(text, old, new):
    if not old.strip():
        return None, "ERROR: old is empty"
    n = text.count(old)
    if n == 1:
        return text.replace(old, new), "OK"
    if n > 1:
        return None, f"ERROR: old occurs {n} times; include more context"
    # tolerate indentation differences
    lines, ol = text.split("\n"), old.strip("\n").split("\n")
    key = [l.strip() for l in ol]
    hits = [i for i in range(len(lines) - len(ol) + 1) if [l.strip() for l in lines[i:i + len(ol)]] == key]
    if len(hits) == 1:
        i = hits[0]
        return "\n".join(lines[:i] + new.strip("\n").split("\n") + lines[i + len(ol):]), "OK"
    return None, "ERROR: old snippet not found. Copy it exactly from the source (use read_file if unsure)."

class Workspace:
    def __init__(self, mod):
        self.mod = Path(mod)
        self.pkg = self.mod / "cmd" / "llm-router"
        self.orig = {p.name for p in self.pkg.glob("*.go")}
        self.dirty = True
        self.ok = False
        self.last = ""

    def path(self, name, write=False):
        name = os.path.basename(name or "main.go")
        if not re.fullmatch(r"[a-z0-9_]+\.go", name):
            raise ValueError("invalid file name")
        if write and name.endswith("_test.go"):
            raise ValueError("test files are read-only")
        return self.pkg / name

    def check(self):
        if not self.dirty:
            return self.ok, self.last
        cmd = [str(HERE / "sandbox.sh"), str(self.mod), str(self.mod), "timeout", "120", "bash", "-c",
               "gofmt -w cmd/llm-router && go vet ./... && go test -count=1 ./..."]
        p = subprocess.run(cmd, capture_output=True, text=True)
        self.ok, self.last, self.dirty = p.returncode == 0, (p.stdout + p.stderr)[-3000:], False
        return self.ok, self.last

    def run(self, name, a):
        if name == "edit":
            p = self.path(a.get("file"), True)
            if not p.exists():
                return "ERROR: no such file"
            t, msg = replace_once(p.read_text(), a.get("old", ""), a.get("new", ""))
            if t is not None:
                p.write_text(t); self.dirty = True
            return msg
        if name == "create_file":
            p = self.path(a.get("file"), True)
            if p.name in self.orig:
                return "ERROR: use edit for existing files"
            p.write_text(a.get("content", "")); self.dirty = True
            return "OK"
        if name == "read_file":
            p = self.path(a.get("file"))
            return p.read_text() if p.exists() else "ERROR: no such file"
        if name == "check":
            ok, out = self.check()
            return ("PASS\n" if ok else "FAIL\n") + out
        return "ERROR: unknown tool"

SYSTEM = ("You are an expert Go performance engineer. Make one focused, correct change using the provided tools. "
          "Keep your reasoning brief. Prefer small edits. Prefer putting new helper code in a new file with create_file. "
          "When done, call finish.")

def run_agent(mod, prompt, logpath, deadline):
    ws = Workspace(mod)
    src = "\n\n".join(f"===== {p.name} =====\n{p.read_text()}" for p in sorted(ws.pkg.glob("*.go")) if not p.name.endswith("_test.go"))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"CURRENT SOURCE:\n{src}\n\n{prompt}"}]
    summary, nudges = "", 0
    with open(logpath, "w") as f:
        for turn in range(MAX_TURNS):
            if time.time() > deadline:
                log(f, "[deadline reached]"); break
            m = chat(msgs, f)
            content = m.get("content") or ""
            calls = m.get("tool_calls") or []
            log(f, f"--- turn {turn}\n[think] {(m.get('reasoning_content') or '')[:1500]}\n[say] {content[:2000]}")
            am = {"role": "assistant", "content": content}
            if m.get("reasoning_content"):
                am["reasoning_content"] = m["reasoning_content"]
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)
            if not calls:
                summary = content.strip().splitlines()[-1][:200] if content.strip() else summary
                nudges += 1
                ok, out = ws.check()
                if ok and nudges > 1:
                    break
                msgs.append({"role": "user", "content": ("Use the tools to make the change, then call finish." if ok else "The code fails checks. Fix it:\n" + out)})
                if nudges > 3:
                    break
                continue
            done = False
            for c in calls:
                fn = c["function"]["name"]
                try:
                    a = json.loads(c["function"].get("arguments") or "{}")
                    if fn == "finish":
                        summary = a.get("summary", "")
                        ok, out = ws.check()
                        res, done = ("OK", True) if ok else ("FAIL, fix these errors first:\n" + out, False)
                    else:
                        res = ws.run(fn, a)
                except Exception as e:
                    res = f"ERROR: {e}"
                log(f, f"[tool] {fn} {c['function'].get('arguments', '')[:4000]}\n[result] {res[:1500]}")
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": res})
            if done:
                break
        ok, out = ws.check()
        log(f, f"[final check] ok={ok}\n{out}")
    return summary, ok, out
