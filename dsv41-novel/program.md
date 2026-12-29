# DeepSeek-V4.1-Flash Novel Speedups — `agent-build-loop` Program (`dsv41-novel`)

## Goal
Maximize steady-state serving speed of **DeepSeek-V4.1-Flash-1214 (`UD-IQ1_M`)** on `rtx` (RTX 4090 24 GB, i9-14900KF, 125 GiB DDR5, PNY CS2130 NVMe, kernel `7.0.0-56-generic`) using `ik_llama.cpp`, while keeping:
- Peak VRAM `<= 24,200 MiB` (zero OOM during `ub=512` prefill),
- Lossless / non-degenerate deterministic output (`temp=0, seed=1`) across prose and coding prompts.

## Metric
`METRIC = geomean(decode_tps_B, decode_tps_C, decode_tps_D_code, prefill_tps_B)`
Evaluated by `dsv41-novel/checks.sh` (protected).

## Ground-Truth Hardware Constraints (from `docs/DAY1_DIAGNOSTICS.md`)
- `B_cpu_solo = 49.05 GB/s` on 8 physical P-cores (`0,2,4,6,8,10,12,14`) — identical to 16 P+HT cores (`48.95 GB/s`).
- `H2D_pinned_solo = 18.07 GB/s`; concurrent 8P + H2D = `47.05 GB/s` (`eta = 0.9592`).
- **Split-expert rule:** ONLY attempt simultaneous GPU+CPU split-expert if `IQ1_M` CPU miss BW is LUT-capped below `45.1 GB/s`.
- Kernel `7.0.0-56-generic >= 6.12`: bounded pinned staging (`<= 256 MiB`) and `mlock -> IORING_REGISTER_BUFFERS -> cudaHostRegister` are safe.
- Warm `15000 MiB` still hits `1,814 majflt` over 128 tokens (`~14 NVMe faults/tok`) due to Engram `mmap` fighting MoE experts in the 125 GiB RAM page cache.

## Editable Files
- `dsv41-novel/candidate.json` (runtime args, env vars, `taskset` CPU affinity, and optional `cmake_args` for `ik_llama.cpp-abl`)
- `dsv41-novel/src/` (any C++/CUDA source files mirrored into `/home/saryd/code/builds/ik_llama.cpp-abl/` by relative path)

## Protected Files (NEVER edit)
- `dsv41-novel/program.md`, `dsv41-novel/checks.sh`, `dsv41-novel/run_loop.py`, `dsv41-novel/launch.sh`, `dsv41-novel/bench/`, everything outside `dsv41-novel/`.

## Priority Optimization Backlog (see `docs/NOVEL_RTX4090_SPEEDUPS.md`)
1. **VRAM reclaim + P-core pinning + `ngram-mod`:** `--moe-cache-mib 15000`, `taskset -c 0,2,4,6,8,10,12,14` with `-t 8` (sweep `8/12/16`), `--spec-type ngram-mod:n_max=6,n_min=2,ngram_size_n=8`, `--moe-cache-policy classlru`.
2. **Compiler & CUDA build fixes:** Enable `-DGGML_LTO=ON`, fix Ada `sm_89` `mmq.cuh` `smpbo <= 99 KiB` with graceful fallback so `-DGGML_CUDA_FORCE_CUBLAS=OFF` works cleanly (1.5-2.5x prefill!), and drop `GGML_CUDA_NO_PINNED=1` with a bounded pinned ring.
3. **Engram PLE `O_DIRECT` + token-start `io_uring` prefetch + bounded LRU:** Stop Engram `mmap` faults from evicting MoE experts out of Linux page cache; submit all 48 n-gram lookups in one `io_uring_submit` before Layer 0 starts.
4. **Zero-copy `READ_FIXED -> cudaHostRegister` + async `L/L+1` CUDA-stream DMA:** Overlap `L+1` expert H2D with Layer `L` compute.
5. **DSPARK `0%` acceptance fix + `IQ3_XXS` quantized DSPARK:** Fix `ik_llama.cpp` DSPARK verification mask / hidden-state tap and benchmark `B=5` MoE amortization.

## Rules
- Make **ONE** focused change per iteration.
- Do NOT run `checks.sh`, `llama-server`, benchmarks, `systemctl`, or `git commit`.
- You may compile-check in `/home/saryd/code/builds/ik_llama.cpp-abl/build` only.
- End with: `SUMMARY: <one concise sentence>`
