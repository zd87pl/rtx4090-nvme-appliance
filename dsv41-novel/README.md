# dsv41-novel: DeepSeek-V4.1-Flash on RTX 4090

This directory contains the final kept candidate, **a11**, from the `agent-build-loop` on `rtx` (RTX 4090 24 GB, i9-14900KF, 125 GiB RAM). It combines a3 and a11:

- **a3:** `ggml/src/ggml-cuda/mmq.cu` uses MMQ only when a tile fits in the device's shared-memory limit (99 KiB opt-in on Ada `sm_89`); otherwise the existing non-MMQ path is used. The build enables LTO and disables forced cuBLAS, and the MoE cache is raised from 7000 to 15000 MiB.
- **a11:** A dedicated Engram reader reads the per-layer embedding tables for layers 1 and 14 with `O_DIRECT`, batches missing reads through `io_uring`, and keeps rows in a bounded exact LRU cache (default 1024 MiB, `ENGRAM_LRU_MIB`). It falls back to `O_DIRECT` `pread` if `io_uring` is unavailable. Set `ENGRAM_DIRECT=0` to restore the original mmap path.

## Build

The files under [`src/`](src/) are complete overlay files for [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), at commit `34eb4f67b42ef7c61fdc10a561022788bc3c9191`. Copy them into a clean checkout of that commit, preserving relative paths. These files are derived from ik_llama.cpp; see [`LICENSE.ik_llama.cpp`](LICENSE.ik_llama.cpp) for its MIT license.

On Linux, install CMake, Ninja, a C/C++ compiler, CUDA, Python 3, and the liburing development files (Debian/Ubuntu: `liburing-dev`). The recorded build used CUDA 13.5 from `/usr/local/cuda`; adjust `-DCMAKE_CUDA_COMPILER` in a copy of the configuration if your CUDA installation is elsewhere.

Run from the root of this repository, choosing a new directory for the upstream checkout:

~~~bash
set -euo pipefail
APPLIANCE="$(pwd)"
IK="$HOME/ik_llama.cpp-dsv41-novel"
git clone https://github.com/ikawrakow/ik_llama.cpp "$IK"
git -C "$IK" checkout --detach 34eb4f67b42ef7c61fdc10a561022788bc3c9191
cp -a "$APPLIANCE/dsv41-novel/src/." "$IK/"
rm "$IK/.gitkeep"

mapfile -t CMAKE_ARGS < <(python3 -c 'import json,sys; [print(x) for x in json.load(open(sys.argv[1]))["cmake_args"]]' "$APPLIANCE/dsv41-novel/candidate.json")
cmake -S "$IK" -B "$IK/build" -G Ninja "${CMAKE_ARGS[@]}"
cmake --build "$IK/build" --target llama-server -j 16
~~~

Check that the CMake output includes `Found liburing` to use `io_uring`.

## Serve or benchmark

Make sure the GPU is otherwise idle. Place all five shards of DeepSeek-V4.1-Flash-1214 `UD-IQ1_M` at the path defined by `MODEL` in [`bench/bench_novel.py`](bench/bench_novel.py).

~~~bash
mapfile -t SERVER_ARGS < <(python3 -c 'import json,sys; [print(x) for x in json.load(open(sys.argv[1]))["args"]]' "$APPLIANCE/dsv41-novel/candidate.json")
GGML_CUDA_NO_PINNED=1 "$IK/build/bin/llama-server" \
  -m /models/deepseek-v4.1-flash/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf \
  --host 127.0.0.1 --port 18092 \
  -cmoe -ngl 99 -dple --jinja \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort": 75}' \
  "${SERVER_ARGS[@]}"
~~~

`GGML_CUDA_NO_PINNED=1` is retained because removing it caused ik_llama.cpp to try to pin the entire host model buffer during loading.

Stop that server before benchmarking, then run:

~~~bash
mkdir -p /tmp/dsv41-novel-bench
python3 "$APPLIANCE/dsv41-novel/bench/bench_novel.py" \
  --bin "$IK/build/bin/llama-server" \
  --candidate "$APPLIANCE/dsv41-novel/candidate.json" \
  --prompts "$APPLIANCE/dsv41-novel/bench/prompts.json" \
  --port 18092 \
  --out /tmp/dsv41-novel-bench/a11.json
~~~

The original baseline configuration and raw measurements are in [`runs/`](runs/). To reproduce the baseline, build the same upstream commit without copying the overlay, using the `cmake_args` from the `candidate` object in [`runs/baseline_bench.json`](runs/baseline_bench.json), and pass that `candidate` object as the candidate JSON.

[`checks.sh`](checks.sh) is the benchmark gate configured for `rtx`; override its engine paths with `IK_SRC` and `IK_WT`. It reads `dsv41/bench/prompts.json` if present and otherwise uses the copy in `dsv41-novel/bench/prompts.json`. It resets tracked files in `IK_WT` before copying the overlay, so use a dedicated checkout there. [`launch.sh`](launch.sh) and [`run_loop.py`](run_loop.py) start the automated loop; they are not needed to build or benchmark the final candidate.

## Results

[`results.tsv`](results.tsv) lists every attempt. Its commit hashes refer to the local `agent-build-loop` history on `rtx`, which is not part of this branch. The metric is the geometric mean of B decode, C decode, D_code decode, and B prefill throughput.

| Metric | Baseline | a3 (kept) | a11 (kept, includes a3) |
|---|---:|---:|---:|
| METRIC | 21.8138 | 22.7311 (+4.2%) | **24.2928 (+11.4%)** |
| B decode (tok/s) | 17.503 | 18.118 | **19.139 (+9.3%)** |
| C decode (tok/s) | 18.624 | 19.844 | **20.954 (+12.5%)** |
| D_code decode (tok/s) | 16.782 | 18.656 | **20.124 (+19.9%)** |
| B prefill (tok/s) | 41.390 | 39.804 | **43.153 (+4.3%)** |
| Peak VRAM (MiB) | 15,543 | 23,549 | 23,549 |
| Major page faults | 21,428 | 38,287 | 1,654 |
| NVMe read (MiB) | 2,498.9 | 5,623.4 | 140.2 |

See [`docs/DAY1_DIAGNOSTICS.md`](../docs/DAY1_DIAGNOSTICS.md) for the initial hardware diagnostics.

### Limitations

- Each loop candidate was measured once, with a single request at a time, short prompts (91–126 tokens), and 64–96 generated tokens per measured prompt. The page cache was not reset between runs, and other GPU workloads interrupted the loop. a11 ran later and likely benefited from a warmer page cache than the initial baseline, so part of the reduction in disk reads and faults may come from caching.
- a11 is 6.9% above a3 on the combined metric. a3 combines the MMQ guard, build flags, and larger MoE cache; their individual contributions were not isolated in the loop.
- Peak VRAM of 23,549 MiB leaves about 1 GiB of the 24,564 MiB GPU free. Longer contexts or concurrent requests may need more memory.
- All kept runs passed the benchmark's output sanity checks (minimum generated length and character diversity), but the recorded output prefixes for prose prompts B and C differ between the baseline and both a3 and a11. The recorded prefixes are identical between a3 and a11. Exact output equivalence or quality parity has not been established.
- Only `UD-IQ1_M` with ik_llama.cpp was benchmarked in this loop.
