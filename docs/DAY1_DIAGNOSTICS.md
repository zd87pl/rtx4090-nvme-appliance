# Day-1 Ground-Truth Diagnostics (`rtx`)

Measured on `rtx` (`saryd@rtx.taila9f75f.ts.net`) on 2026-12-28 before launching `dsv41-novel` `agent-build-loop`.

## 1. Kernel, Memlock & NVMe State
- **Kernel:** `7.0.0-56-generic` (`>= 6.12` — clears the Linux 6.11 `mm/gup` >2 GiB pin leak; bounded `mlock -> IORING_REGISTER_BUFFERS -> cudaHostRegister` dual-pinning is **SAFE**).
- **Memlock:** `llama-swap.service` has `LimitMEMLOCK=infinity`, `LimitNOFILE=1048576`. Interactive shell `ulimit -l` is `8192` KiB (standalone ABL runs needing >8 MiB `mlock` should raise memlock or run under user systemd slice).
- **Host RAM:** `131,735,740 kB` (`125.63 GiB`) total, `123.4 GiB` page cache available.
- **NVMe (`nvme0n1`):** `scheduler=[none]`, `rq_affinity=1`, `read_ahead_kb=128` (no `/etc/udev/rules.d/60-nvme-scheduler.rules` present yet; recommend setting `read_ahead_kb=0` for random 4 KiB Engram lookups).

## 2. Live DDR5 Ceiling & IMC Contention (`STREAM` Triad + Concurrent Pinned H2D)
Compiled with `nvcc -O3 -Xcompiler "-fopenmp -march=native"` on 3 x 256 MiB arrays (768 MiB >> L3) + 64 MiB pinned `cudaMemcpyAsync` H2D loop:

| Measurement | Value |
|---|---:|
| `B_cpu_solo` (8 physical P-cores `0,2,4,6,8,10,12,14`) | **49.05 GB/s** |
| `B_cpu_solo` (16 P+HT logical cores `0-15`) | **48.95 GB/s** |
| `H2D_pinned_solo` (64 MiB pinned DMA) | **18.07 GB/s** |
| `B_cpu_conc` (8 P-cores during concurrent H2D) | **39.46 GB/s** |
| `H2D_pinned_conc` (during concurrent 8P STREAM) | **7.60 GB/s** |
| `B_combined_conc` (`B_cpu_conc + H2D_pinned_conc`) | **47.05 GB/s** |
| **IMC Contention Factor `eta = B_combined / B_cpu_solo`** | **0.9592** |

### Simultaneous GPU+CPU Split-Expert Verdict
- **DDR5-bound workloads (`UD-Q4_K_XL` / `MXFP4`):** **NO-GO.** 8 physical P-cores already 100% saturate dual-channel DDR5 at `49.05 GB/s`, and concurrent H2D drops combined bandwidth to `47.05 GB/s` (`eta = 0.9592 < 1.0`).
- **LUT-heavy `UD-IQ1_M` AVX-VNNI (`ik_llama.cpp`):** **CONDITIONAL GO ONLY** if measured `IQ1_M` CPU miss bandwidth is compute/LUT-capped below `0.92 * 49.05 = 45.1 GB/s`; combined ceiling is capped at `47.05 GB/s`.
- **P-core pinning:** 8 physical P-cores (`0,2,4,6,8,10,12,14`) match 16 P+HT cores (`49.05` vs `48.95 GB/s`) with zero HT contention, freeing E-cores (`16-31`) for NVMe/io_uring IRQs.

## 3. `ik_llama.cpp` (`UD-IQ1_M`) #1 Highest-ROI A/B: `--moe-cache-mib` & Page-Cache Eviction
Measured on `ik_llama.cpp @ 34eb4f67` (`GGML_CUDA_FORCE_CUBLAS=ON`, `GGML_LTO=OFF`, `GGML_CUDA_NO_PINNED=1`, `-t 16`, `-ub 512 -b 512`):

| `--moe-cache-mib` | Idle VRAM | Peak VRAM (`ub=512`) | B Decode | C Decode | B Prefill | C Prefill | `majflt` (B+C) | NVMe Read (B+C) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7000` (live baseline) | 15,177 MiB | 15,541 MiB | 16.36 t/s | 17.88 t/s | 38.56 t/s | 40.66 t/s | 21,156 | 1,587.1 MiB |
| `14500` (cold page cache) | 22,681 MiB | 23,047 MiB | 15.07 t/s | 15.71 t/s | 29.70 t/s | 33.84 t/s | **56,920** | **8,679.8 MiB** |
| **`15000` (warm)** | **23,181 MiB** | **23,547 MiB** | **18.70 t/s** | **20.17 t/s** | **43.13 t/s** | **43.58 t/s** | **1,814** | **155.5 MiB** |

- **Zero OOM** at `15000 MiB` (`23,547 / 24,564 MiB`, `1,017 MiB` headroom during `ub=512` prefill).
- **Direct proof of the `214 GiB > 125 GiB` Engram/expert page-cache eviction hazard:** Cold page-cache faults (`56,920 majflt`, `8.68 GiB` NVMe read during 128 tokens) crushed decode to `15.07–15.71 tok/s`, and even warm `15000 MiB` still incurred `1,814 majflt` (`~14 NVMe page faults/token`).

## 4. `llama.cpp-abl` (`UD-Q4_K_XL`) 7.34 GiB Non-Cache VRAM Gap — Resolved
From `dsv41/runs/last_server.log` (`-lv 4`):
- `CUDA0 model buffer`: `8,070.59 MiB`
- `CUDA0 KV + rotation`: `109.34 MiB`
- `CUDA0 MoE cache`: `9,359.30 MiB`
- `CUDA0 compute buffer`: `4,712.80 MiB` (`borrow_create` moved 13 layers / 247 slots into compute buffer for `ub <= 31`)
- Total projected: `22,252 MiB / 23,362 MiB free` (`1,110 MiB` margin). 100% accounted for.

## 5. On-Disk Shard Sizes
- `UD-IQ1_M`: 5 shards totaling `250,404,355,421 B` (`233.21 GiB`); shard 5 (Engram) = `110,595,290,592 B` (`103.00 GiB`).
- `UD-Q4_K_XL`: 9 shards totaling `506,851,761,158 B` (`472.04 GiB`); shard 8 (Engram) = `208,902,215,392 B` (`194.56 GiB`), shard 9 (DSPARK) = `9,165,923,392 B` (`8.54 GiB`).
