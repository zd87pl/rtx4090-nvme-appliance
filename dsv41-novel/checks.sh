#!/usr/bin/env bash
# Deterministic judge for dsv41-novel (ik_llama.cpp UD-IQ1_M) on rtx.
set -uo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
IK_SRC="${IK_SRC:-/home/saryd/code/builds/ik_llama.cpp}"
IK_WT="${IK_WT:-/home/saryd/code/builds/ik_llama.cpp-abl}"
PORT=18092
cd "$ROOT"
mkdir -p "$HERE/runs" "$HERE/src"

VRAM_USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d " ")"
if [ "${VRAM_USED:-0}" -gt 2000 ]; then
  echo "GPU_BUSY: VRAM in use (${VRAM_USED} MiB)"; exit 75
fi

PROTECTED_REGEX='^(dsv41-novel/(program\.md|checks\.sh|run_loop\.py|launch\.sh|bench/))|^(?!dsv41-novel/)'
CHANGED="$( { git diff --name-only HEAD; git ls-files --others --exclude-standard; } | sort -u )"
if echo "$CHANGED" | grep -P "$PROTECTED_REGEX" | grep -v "^$" >/dev/null 2>&1; then
  echo "ERROR: protected_file_touched:"
  echo "$CHANGED" | grep -P "$PROTECTED_REGEX"
  exit 2
fi

STOCK_CMAKE='["-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=89", "-DGGML_CUDA_FORCE_CUBLAS=ON", "-DGGML_LTO=OFF"]'
CAND_CMAKE="$(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])).get("cmake_args", [])))' "$HERE/candidate.json")"
HAS_SRC_FILES="$(find "$HERE/src" -type f ! -name '.gitkeep' | wc -l)"

BIN="$IK_SRC/build/bin/llama-server"
if [ "$HAS_SRC_FILES" -gt 0 ] || [ "$CAND_CMAKE" != "$STOCK_CMAKE" ]; then
  if [ ! -d "$IK_WT" ]; then
    git -C "$IK_SRC" worktree add --detach "$IK_WT" 34eb4f67 > "$HERE/runs/worktree.log" 2>&1 || { echo "ERROR: worktree failed"; exit 3; }
  fi
  git -C "$IK_WT" checkout -- . >/dev/null 2>&1 || true
  if [ "$HAS_SRC_FILES" -gt 0 ]; then
    (cd "$HERE/src" && find . -type f ! -name '.gitkeep' -print0 | xargs -0 -I{} cp --parents {} "$IK_WT/")
  fi
  CMAKE_SIG_FILE="$IK_WT/build/.abl_cmake_sig"
  PREV_SIG="$(cat "$CMAKE_SIG_FILE" 2>/dev/null || echo "")"
  if [ ! -f "$IK_WT/build/CMakeCache.txt" ] || [ "$PREV_SIG" != "$CAND_CMAKE" ]; then
    rm -rf "$IK_WT/build"
    readarray -t CMAKE_ARGS < <(python3 -c 'import json,sys; [print(x) for x in json.load(open(sys.argv[1])).get("cmake_args", [])]' "$HERE/candidate.json")
    if ! cmake -S "$IK_WT" -B "$IK_WT/build" -G Ninja "${CMAKE_ARGS[@]}" > "$HERE/runs/cmake.log" 2>&1; then
      echo "ERROR: cmake configure failed"; tail -n 30 "$HERE/runs/cmake.log"; exit 3
    fi
    echo "$CAND_CMAKE" > "$CMAKE_SIG_FILE"
  fi
  if ! cmake --build "$IK_WT/build" --target llama-server -j 16 > "$HERE/runs/build.log" 2>&1; then
    echo "ERROR: build failed"; grep -iE "error:" "$HERE/runs/build.log" | head -n 30; exit 3
  fi
  BIN="$IK_WT/build/bin/llama-server"
fi

PROMPTS="$ROOT/dsv41/bench/prompts.json"
if [ ! -f "$PROMPTS" ]; then PROMPTS="$HERE/bench/prompts.json"; fi
OUT="${BENCH_OUT:-$HERE/runs/last_bench.json}"
python3 "$HERE/bench/bench_novel.py" --bin "$BIN" --candidate "$HERE/candidate.json" --prompts "$PROMPTS" --port "$PORT" --out "$OUT"
rc=$?
if [ $rc -ne 0 ]; then echo "ERROR: benchmark failed (rc=$rc)"; exit 4; fi
METRIC="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["metric"])' "$OUT")"
echo "METRIC=$METRIC"
echo "checks passed"
