# Novel RTX 4090 Speedup Blueprints for `deepseek41` (`rtx`)

> **Scope & Epistemic Hygiene:** Single source-of-truth engineering blueprint for accelerating **DeepSeek-V4.1-Flash-1214 (`deepseek41`)** on **`rtx`** (RTX 4090 24 GB, i9-14900KF, 125 GiB DDR5, PNY CS2130 Gen3 NVMe, driver `580.196.11`). Every model/hardware claim separates **verified measurements**, **upstream facts**, **hypotheses to verify on `rtx`**, and **modeled bounds** (dual-channel DDR5 BW is *modeled at 55–75 GB/s* until `STREAM` triad executes on `rtx`). All static Zipf hit rates use **Efraimidis-Spirakis (ES) without-replacement `k=6` sampling** (never naive with-replacement Zipf, which overstates hits by `+1.4` to `+7.0 pp`). All adversarial roofline corrections supersede earlier intermediate estimates.

---

## 1. Executive Summary & #1 Highest-Leverage First Experiment

Live baselines on `rtx` sit far below their physical floors:

| Runtime / Quant | Live Decode (`tok/s` / `ms/tok`) | Live Prefill (`ub=512`) | Primary Verified Bottleneck |
|---|---|---|---|
| `ik_llama.cpp @ 34eb4f67` · `UD-IQ1_M` | `17.50–22.05` (`45.35–57.14 ms`) | `28.6–38.0 tok/s` (`13.47–17.90 s`) | `~7.8–8.5 GiB` idle VRAM, `214 GiB > 125 GiB` Engram+expert RAM eviction risk, `GGML_CUDA_NO_PINNED=1`, `GGML_CUDA_FORCE_CUBLAS=ON`, `mmq_x_best=0` abort, `-t 16` HT/E-core tail |
| `llama.cpp-abl` · `UD-Q4_K_XL` | `5.20–6.74` (`148.4–192.3 ms`; mid `6.00` / `166.7 ms`) | NVMe-limited (`6.2 tok/s` raw `MXFP4` ceiling) | `7.34 GiB` non-cache VRAM gap (`15.90` vs `8.56 GiB`), `BUFFERED=1` double-buffering + Engram page-cache eviction, `read_ahead_kb=256`, `rq_affinity=2`, CS2130 `3.47 GB/s` cold `MXFP4` misses (`5.42 ms/exp`) |

**Already-implemented / discarded work (NOT re-proposed here):**
- Done in `llama-moe-cache.cpp`: `a1` (`mincore` + `MADV_WILLNEED`), `a3` (`-ub 512 -b 512`), `a4` (decayed-CRF + hysteresis).
- Discarded on `rtx`: `a2`, `rtx` live `a5` (short `ngram-mod n=1..3` — *distinct* from repo `results.tsv` SLRU-ratchet `a5`!), `a6` (`8 MiB` staging slots smaller than `18.801 MB` `MXFP4` slabs).
- Already implemented in Rust/CUDA repo crates: logically exclusive tier cache (`engine/crates/emoe-cache/src/tiered.rs`), `IORING_OP_READ_FIXED` + `IORING_REGISTER_FILES` + `FixedSlotTable` (`engine/crates/emoe-io/src/linux_uring.rs`), `cudaEventDisableTiming` partitioned `sync_events` + `emoe_cuda_host_register` (`engine/cuda/src/emoe_cuda.cu:784,834-838`), `IntrusiveLru` (`engine/crates/emoe-cache/src/policy.rs`).

### #1 Highest-Leverage First Experiment (5 min, zero code risk, unlocks every downstream decision)

Raise `ik_llama.cpp` `--moe-cache-mib 7000 -> 14500 -> 15000` (monitor `nvidia-smi` peak during `ub=512` prefill) **together with** the Day-1 Ground-Truth Diagnostic Bundle (Section 8):
1. `STREAM` triad solo vs concurrent `cudaMemcpyAsync` H2D loop (locks `B_mem`, `B_cpu_solo`, IMC contention factor `eta`).
2. `uname -r`, `/proc/<pid>/io`, `majflt`, `Buffers/Cached` (checks Linux 6.11 `mm/gup` pin bug & Engram page-cache eviction).
3. `stat -c%s` + GGUF header dumps for shards `1..9` and DSPARK (resolves the `0.9918 B/param` Engram anomaly and `H1` vs `H2` `lm_head` sharing).
4. `nvidia-smi` peak + tensor placement dump on `llama.cpp-abl` (explains the `7.34 GiB` non-cache VRAM gap).

### Ranked Execution Roadmap (#1–#5)

| Rank | Experiment / Action | Time-to-Signal | Risk | Exact Pass / Fail Criteria |
|---:|---|---|---|---|
| **#1** | `ik_llama.cpp` `--moe-cache-mib 7000 -> 14500 -> 15000` + Ground-Truth Diagnostic Bundle | **5 min** | Zero | Decode **`>= 23.5 tok/s`** at `14500..15000 MiB`, zero OOM at `ub=512`; locks `B_mem`, `B_cpu_solo`, `majflt`, `uname -r`, shard 8 & DSPARK headers |
| **#2** | Enable `ngram-mod` (`n-match=8..12, n-max=5..8`) on `ik_llama.cpp` + `llama.cpp-abl` `7.34 GiB` VRAM dump / `BUFFERED=0` / `read_ahead_kb=0` / `rq_affinity=1` / `n-match=8..10` A/B + sync `llama-swap.rtx.yaml` | **15–30 min** | Low | Code `ngram-mod >= +15%` with prose `>= 0.99x`; `Q4_K_XL` `BUFFERED=0` drops RSS page-cache bloat & lifts decode **`>= 6.5 tok/s`**; VRAM dump accounts for `7.34 GiB` gap |
| **#3** | Patch `ik_llama.cpp` `mmq.cuh` (`smpbo <= 99 KiB`, graceful fallback) + drop `FORCE_CUBLAS=ON`; bound pinned ring `<= 256 MiB` (drop `NO_PINNED=1` **iff** `uname -r >= 6.12` or patched 6.11) | **30–60 min** | Medium | Zero `mmq_x_best=0` abort; `ub=512` prefill **`>= 60 tok/s`** (`>1.6x` live); decode neutral or better |
| **#4** | `HAVE_VNNI256` / `-march=raptorlake` audit + `-DGGML_LTO=ON` + 2-stage PGO + `-t 8` (`0,2..14`) vs `16/24` sweep + PR `#2819`/`#2840` + conditional `f_opt` split (**only if** `B_cpu_solo < 0.92 * B_mem`) | **1–2 hr** | Low–Med | Net decode **`>= +8–15%`** vs #3; zero logit regression vs baseline (`cos > 0.999`) |
| **#5** | 5-min DSPARK logit/tap isolation harness at `34eb4f67` (`mask -> tap/mHC -> -rtr OFF -> Engram -> markov`) -> `IQ3_XXS` DSPARK (CPU on `Q4_K_XL`; VRAM `10.5–11.0 GiB` cache on `IQ1_M` iff `h2=0`) + CS2130-calibrated `SpeculativeGate` + lossless `h_20` Stage A truncation | **2–4 hr** | Medium | Greedy code draft acceptance **`> 50%`** (`h_{37,38,39}` `cos > 0.999`); code speedup **`>= 1.15x` (`Q4`) / `>= 1.30x` (`IQ1`)**; non-code **`>= 0.98x`** |

---

## 2. Hardware / Model Roofline & Exact Byte Reconciliation

### 2.1 Measured & Modeled Hardware Ceilings (`rtx`)

| Subsystem | Value | Status |
|---|---:|---|
| GPU VRAM (RTX 4090) | `24,564 MiB` (`23.988 GiB` / `25.757 GB`) | Verified |
| GPU HBM Bandwidth | `1,008 GB/s` peak (`~800–850 GB/s` eff GEMV) | Verified spec / eff modeled |
| PCIe Gen4 x16 H2D (pinned) | `22.94 GB/s` (`~10–12 GB/s` modeled pageable) | Measured (pinned) |
| NVMe (PNY CS2130 Gen3, `O_DIRECT`) | `3.47 GB/s` seq (`40–100 µs` random 4 KiB modeled) | Measured seq / random pending `fio` |
| Host RAM | `125 GiB` usable total (`~105–115 GiB` after OS/runtime) | Verified |
| CPU (i9-14900KF) | `8P` (CPUs `0–15` w/ HT) + `16E` (CPUs `16–31`); **AVX2 + AVX-VNNI, NO AVX-512** | Verified |
| Dual-Channel DDR5 Sustained | **`55–75 GB/s`** (sweep below) | **MODELED — unmeasured until `STREAM`** |

### 2.2 Model Geometry & Exact Per-Expert Byte Matrix

`deepseek41` has **`40` layers** (`20L` encoder + `20L` decoder CED, KV source layers `[2,8,14,20]`, decoder sparse-indexer source layers `[24,28,32,36]`), **`384` routed experts/layer** (`15,360` total routed experts), **`k=6` active/layer** (`240` active/tok at `B=1`).

- `params_per_expert = 3 * 5120 * 2304 = 35,389,440`
- Total routed params: `15,360 * 35,389,440 = 543.582B` (`8.493B` active routed/tok)
- Engram PLE (`per_layer_token_embd`, layers `[1,14]`): `2 * 16,000,000 * 24 * 256 = 196.608B` params (`206.158B` if `2^24` table size)

| Quant | `ggml_id` | B/blk (blk) | `bpw` | B/param | `MB`/exp (`10^6`) | `MiB`/exp (`2^20`) | `15,360E` (`GB` / `GiB`) | `240`/tok (`GB` / `GiB`) | `@7000 MiB` | `@14800 MiB` | `@7.2 GiB` | `@110 GiB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IQ1_S` | `19` | `50` (`256`) | `1.562` | `0.19531` | `6.912` | `6.592` | `106.17 / 98.88` | `1.659 / 1.545` | `1,061` | `2,245` | `1,118` | `17,087` |
| **`IQ1_M`** | **`29`** | **`56` (`256`)** | **`1.750`** | **`0.21875`** | **`7.741`** | **`7.383`** | **`118.91 / 110.74`** | **`1.858 / 1.730`** | **`948`** | **`2,004`** | **`998`** | **`15,257`** |
| `IQ2_XXS` | `16` | `66` (`256`) | `2.062` | `0.25781` | `9.124` | `8.701` | `140.14 / 130.52` | `2.190 / 2.039` | `804` | `1,700` | `847` | `12,945` |
| `Q2_K` | `10` | `84` (`256`) | `2.625` | `0.32812` | `11.612` | `11.074` | `178.36 / 166.11` | `2.787 / 2.596` | `632` | `1,336` | `665` | `10,171` |
| `IQ3_XXS` | `18` | `98` (`256`) | `3.062` | `0.38281` | `13.548` | `12.920` | `208.09 / 193.80` | `3.251 / 3.028` | `541` | `1,145` | `570` | `8,718` |
| `IQ4_XS` | `23` | `136` (`256`) | `4.250` | `0.53125` | `18.801` | `17.930` | `288.78 / 268.95` | `4.512 / 4.202` | `390` | `825` | `411` | `6,282` |
| **`MXFP4`** | **`39`** | **`17` (`32`)** | **`4.250`** | **`0.53125`** | **`18.801`** | **`17.930`** | **`288.78 / 268.95`** | **`4.512 / 4.202`** | **`390`** | **`825`** | **`411`** | **`6,282`** |
| `IQ4_NL` | `20` | `18` (`32`) | `4.500` | `0.56250` | `19.907` | `18.984` | `305.76 / 284.77` | `4.778 / 4.449` | `368` | `779` | `388` | `5,933` |
| `Q4_K` | `12` | `144` (`256`) | `4.500` | `0.56250` | `19.907` | `18.984` | `305.76 / 284.77` | `4.778 / 4.449` | `368` | `779` | `388` | `5,933` |
| `Q4_K_M` (`down=Q5_K`) | mix | `154.67` | `4.833` | `0.60417` | `21.381` | `20.391` | `328.41 / 305.86` | `5.131 / 4.779` | `343` | `725` | `361` | `5,524` |
| `Q4_K_M` (`down=Q6_K`) | mix | `166.00` | `5.188` | `0.64844` | `22.948` | `21.885` | `352.48 / 328.27` | `5.507 / 5.129` | `319` | `676` | `336` | `5,146` |
| `Q5_K` | `13` | `176` (`256`) | `5.500` | `0.68750` | `24.330` | `23.203` | `373.71 / 348.05` | `5.839 / 5.438` | `301` | `637` | `317` | `4,854` |
| `Q6_K` | `14` | `210` (`256`) | `6.562` | `0.82031` | `29.030` | `27.686` | `445.91 / 415.28` | `6.967 / 6.489` | `252` | `534` | `266` | `4,068` |
| `Q8_0` | `8` | `34` (`32`) | `8.500` | `1.06250` | `37.601` | `35.859` | `577.56 / 537.89` | `9.024 / 8.405` | `195` | `412` | `205` | `3,141` |

*Exact equalities:* `MXFP4 == IQ4_XS` (`18,800,640 B`) and `IQ4_NL == Q4_K` (`19,906,560 B`) byte-for-byte. `UD-Q4_K_XL` routed experts use native `MXFP4` (`4.25 bpw`).

### 2.3 Disk Reconciliation, `0.9918 B/param` Engram Anomaly & `214 GiB` RAM Hazard

- **`UD-IQ1_M` (`250.46 GB` decimal):** `118.91 GB` (`IQ1_M` routed) + `110.59 GB` (`IQ4_NL` Engram, exact `18/32 * 196.608B = 110.592 GB` / `103.00 GiB`) + `20.96 GB` residual (`12.99 GB` dense + `7.98 GB` `Q8_0` DSPARK). Consistent with `8.56 GiB` non-cache VRAM when Engram and DSPARK stay off VRAM.
- **`UD-Q4_K_XL` (`506.85 GB` reported — ANOMALY, UNVERIFIED ON `rtx`):**
  - `195.00 GB / 196.608B = 0.9918 B/param` — **no standard `ggml` quant sits at `0.992 B/param`.**
  - Under **decimal** `506.85 GB`: `MXFP4 (288.78) + 195.00 = 483.78 GB` leaves `23.07 GB` (`15.09 GB` dense + `7.98 GB` DSPARK — plausible). Both `Q4_K (305.76) + 195.00` (leaves `6.09 GB < 7.98 GB` DSPARK) and `MXFP4 + pure Q8_0 Engram (208.90 GB)` (leaves `9.18 GB`, i.e., `1.20 GB` dense) are **impossible** in decimal GB.
  - Note the unit-mixup clue: **`Q8_0` Engram = `208.896 GB` = `194.55 GiB` (`~195 GiB`!)**. Under **binary** `506.85 GiB = 544.23 GB`, `MXFP4 + Q8_0` leaves `46.55 GB` and `Q4_K + Q8_0` leaves `29.57 GB`. Other decimal candidates: custom `FP8 E4M3` (`1.000 B/p = 196.61 GB`), 256-elem Q8 (`258/256`), or mixed `Q8_0/Q6_K`.
  - **Mandatory check on `rtx`:** run `stat -c%s` + GGUF tensor header dump on shards `1..9` before hardcoding Engram row stride (`272 B` vs mixed vs `144 B`).

> [!WARNING]
> **Critical `UD-IQ1_M` RAM Eviction Hazard (`214 GiB > 125 GiB`):** `IQ1_M` experts (`110.74 GiB`) + `IQ4_NL` Engram (`103.00 GiB`) = **`213.74 GiB`**, which exceeds `125 GiB` host RAM by **`88.7 GiB`**. With `--load-mode mmap` and no Engram page-cache isolation, random 4 KiB Engram faults evict warm `IQ1_M` expert pages from the Linux page cache, silently injecting CS2130 NVMe reads (`2.23 ms/exp`) into a model that **fits 100% in `RAM + 14.5 GiB VRAM`**!

### 2.4 Dual-Channel DDR5 Ceiling (Modeled) & Shared IMC Contention

| Speed | Theoretical (`16 B/beat`) | Sustained `70%` / `75%` / `80%` (MODELED) |
|---|---:|---:|
| DDR5-4400 | `70.4 GB/s` | `49.3 / 52.8 / 56.3 GB/s` |
| DDR5-4800 | `76.8 GB/s` | `53.8 / 57.6 / 61.4 GB/s` |
| DDR5-5200 | `83.2 GB/s` | `58.2 / 62.4 / 66.6 GB/s` |
| DDR5-5600 | `89.6 GB/s` | `62.7 / 67.2 / 71.7 GB/s` |
| DDR5-6000 | `96.0 GB/s` | `67.2 / 72.0 / 76.8 GB/s` |
| DDR5-6400 | `102.4 GB/s` | `71.7 / 76.8 / 81.9 GB/s` |

**Shared IMC conservation law (enforced throughout this document):**
- **Zero-copy PCIe H2D DMA** steals **`1x B_pcie`** from `B_mem`: full `22.94 GB/s` H2D leaves `42.06 GB/s` for CPU AVX-VNNI at `B_mem=65` (`32.06` at `55`, `52.06` at `75`).
- **`1x` CPU `memcpy` staging into pinned RAM** consumes **`3x B_pcie`** (`R + W + DMA R`): at `22.94 GB/s`, that burns **`68.82 GB/s`**, saturating the *entire* dual-channel IMC (`0 GB/s` left at `B_mem=55/65`, `6.18 GB/s` at `75`).
- **NVMe DMA on `UD-Q4_K_XL` (`3.47 GB/s`):** direct-to-RAM `O_DIRECT` costs `1x W = 3.47 GB/s`; `BUFFERED=1` (page cache write + CPU read + buffer write) costs **`3x = 10.41 GB/s`** (**`14–19%`** of `55–75 GB/s` DDR5).

### 2.5 Physical Lower Bounds & Efraimidis-Spirakis Zipf Hit Rates

**Pure-tier MoE-only `B=1` decode bounds (zero dense/attention/Engram overhead):**

| Model (`240`/tok) | Per-miss (NVMe / PCIe / DDR5-65) | 100% VRAM (`1008 / 800 GB/s`) | 100% DDR5 (`75 / 65 / 55 GB/s`) | 100% PCIe (`22.94 GB/s`) | 100% NVMe (`3.47 GB/s`) |
|---|---|---|---|---|---|
| `UD-IQ1_M` (`1.858 GB`) | `2.231 / 0.337 / 0.119 ms` | `1.84 / 2.32 ms` (`542.5 / 430.6 t/s`) | `24.77 / 28.58 / 33.78 ms` (`40.37 / 34.98 / 29.60 t/s`) | `80.99 ms` (`12.35 t/s`) | `535.43 ms` (`1.87 t/s`) |
| `UD-Q4_K_XL` `MXFP4` (`4.512 GB`) | `5.418 / 0.820 / 0.289 ms` | `4.48 / 5.64 ms` (`223.4 / 177.3 t/s`) | `60.16 / 69.42 / 82.04 ms` (`16.62 / 14.41 / 12.19 t/s`) | `196.69 ms` (`5.08 t/s`) | `1300.33 ms` (`0.77 t/s`) |

> [!CAUTION]
> **Why Naive With-Replacement Zipf Is Banned:** Sampling `k=6` without replacement from `E=384` flattens top-`C` capture whenever heavy-hitter experts collide within a token. Naive with-replacement overestimates hit rates by **`+4.29 pp` (`IQ1_M 948E, α=1.0`)**, **`+6.60 pp` (`948E, α=1.2`)**, **`+7.00 pp` (`Var A 828E, α=1.2`)**, and **`+1.44–1.76 pp` (`Q4_K_XL 6407E`)**. All tables below use **Efraimidis-Spirakis (ES) `k=6` MC (`80,000` trials, uniform across 40L, linear interpolation for fractional `slots/40`)**. Real LRU/ClassLRU trails static top-`C` by another `~3–8 pp` depending on temporal burstiness.

| Configuration (total slots across 40L) | `α=0.8` | `α=1.0` | `α=1.2` | Note |
|---|---:|---:|---:|---|
| `IQ1_M` `7000 MiB` (`948E`, `23.70/L`) | `39.81%` | `53.36%` | `65.81%` | Live VRAM cache |
| `IQ1_M` `14500 MiB` (`1,964E`, `49.10/L`) | `52.30%` | `65.37%` | `76.51%` | `+12.01 pp` vs `7000` at `α=1.0` |
| `IQ1_M` `14800 MiB` (`2,004E`, `50.10/L`) | `52.67%` | `65.70%` | `76.79%` | `+12.34 pp` (`54.55 t/s` floor @ `7 ms` dense + DDR5-65) |
| `IQ1_M` `15000 MiB` (`2,031E`, `50.77/L`) | `52.92%` | `65.92%` | `76.96%` | `+12.56 pp` |
| `IQ1_M` `15200 MiB` (`2,058E`, `51.45/L`) | `53.15%` | `66.14%` | `77.14%` | `+12.78 pp` |
| `Q4_K_XL` `7.2 GiB` VRAM (`411E`, `10.28/L`) | `27.86%` | `40.13%` | `51.92%` | Live VRAM tier |
| `Q4_K_XL` `7.2+105 GiB` excl (`6,407E`) | `77.31%` | `85.20%` | `91.12%` | `hN = 22.69 / 14.80 / 8.88%` (`295.1 / 192.4 / 115.5 ms` NVMe) |
| `Q4_K_XL` `7.2+110 GiB` excl (`6,693E`) | `78.38%` | `85.92%` | `91.60%` | `hN = 21.62 / 14.08 / 8.40%` |

**Lossless `ub=512` Prefill Floor — MUST be `40L` (NOT `20L` CED-only!):**
Coupon-collector distinct-expert fraction per layer at `ub=512`: `1 - (1 - 6/384)^512 = 99.969%` (**`383.88 / 384` experts touched/L**). Because decoder sparse-indexer source layers **`[24,28,32,36]` reside in `L20..39`**, skipping the decoder loses indexer state for subsequent decode — **the true lossless prefill ceiling is `40L`**, never `20L`. (`8.70 TFLOPs` routed MoE = `52.6 ms` @ `165.2 TFLOPS` FP32-acc.)

| Model (`ub=512`, `40L` lossless) | VRAM (`100%`) | DDR5-75 | **DDR5-65** | DDR5-55 | **PCIe `22.94`** | NVMe `3.47` |
|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_M` (`118.91 GB`) | `4,340 t/s` | `322.9 t/s` | **`279.9 t/s`** (`321.7` w/ `13.0%` VRAM) | `236.8 t/s` | **`98.8 t/s`** (`113.5` w/ `13.0%` VRAM) | `14.9 t/s` |
| `UD-Q4_K_XL` (`288.78 GB`) | `1,787 t/s` | — | `115.2 t/s` | — | `40.7 t/s` | `6.2 t/s` |

### 2.6 Gap Attribution vs Live Baselines

- **`UD-IQ1_M` decode (`17.50–22.05 tok/s = 45.35–57.14 ms/tok`):** `1.59–2.00x` slower than raw DDR5-65 MoE floor (`28.58 ms`), and **`2.10–2.65x` slower than ES `α=1.0` CPU+`7000 MiB` (`21.57 ms` w/ `7 ms` dense)**. Implied total eff BW = `32.5–41.0 GB/s`. Crucially, if RAM misses go over PCIe `22.94 GB/s`, modeled latency is `45.8 ms (21.8 t/s)` — matching live almost identically. Top suspects: (1) `214 > 125 GiB` Engram page-cache eviction (`10.7–16.0` NVMe-miss-equiv accounts for the entire `23.8–35.6 ms` gap), (2) `NO_PINNED=1` / `FORCE_CUBLAS=ON` / pageable H2D if misses touch PCIe, (3) `-t 16` HT/E-core stragglers on LUT-heavy `IQ1_M` CPU kernels, (4) `7.8 GiB` idle VRAM.
- **`UD-IQ1_M` prefill (`28.6–38.0 tok/s = 13.47–17.90 s / 512 tok`):** Effective `40L` BW is only **`6.64–8.83 GB/s`** — **`2.60–3.45x` below PCIe (`98.8 t/s`)** and **`7.37–9.79x` below DDR5-65 (`279.9 t/s`)**. Notice `8.70 TFLOPs / (0.50–0.65 eff TFLOPS) = 13.4–17.4 s` matches live `28.6–38.0 t/s` almost verbatim — indicating routed `IQ1_M` experts running on CPU (LUT-bound) or token-major cache thrashing / pageable H2D.
- **`UD-Q4_K_XL` decode (`5.20–6.74 tok/s = 148.4–192.3 ms/tok`, mid `166.7 ms`):** After `~39.6–56.1 ms` (dense + VRAM + DDR5), residual `110.5–127.1 ms` corresponds to **`~20.4–23.5` NVMe misses/tok (`8.5–9.8%` miss rate @ `3.47 GB/s`)** — consistent with ES `α≈1.2` (`8.88%`) + temporal reuse + `BUFFERED=1` overhead.

---

## 3. Part 1A — Untapped Build/Runtime/Kernel Audit: `ik_llama.cpp` (`34eb4f67`, `UD-IQ1_M`)

### 3.1 `sm_89` `mmq_x_best=0` Abort & Dropping `GGML_CUDA_FORCE_CUBLAS=ON`

- **Verified upstream fact:** `ggml-cuda/mmq.cuh` aborts with `mmq_x_best=0 -> GGML_ABORT` when every candidate `mmq_x` tile exceeds the block shared-memory cap (`48 KiB` static; **`sm_89` Ada max opt-in = `99 KiB` / `101,376 B`** vs `sm_80` A100 `163 KiB`).
- **Hypothesis to verify at `34eb4f67`:** inspect `ggml/src/ggml-cuda/mmq.cuh` and `ggml_cuda_should_use_mmq()` for `IQ1_M` + `cc=890` + `ub`. Likely causes: (a) tile SMEM (LUT/grid or 2-stage `cp.async`) > `101,376 B`, (b) static `sharedMemPerBlock` (`48 KiB`) checked instead of `smpbo` (`99 KiB`), or (c) skipped min-tile for specific `ub`.
- **Bandwidth math & honest prefill caveat:** `FORCE_CUBLAS=ON` expands `IQ1_M` `1.75 -> 16 bpw` (`9.14x`; 1 expert = `67.50 MiB` FP16, `384 = 25.31 GiB`), and dense `20.96 GB` FP16 dequant+read costs `~148 ms` — **`<1%` of `13.5–17.9 s` prefill!** Therefore, dropping `FORCE_CUBLAS=ON` only unlocks **`1.5–2.5x` prefill** (toward `98.8–113.5 tok/s` PCIe ceiling) if **routed `IQ1_M` experts** move off CPU LUT-bound execution onto GPU MMQ (plus `0.3–1.5 GiB` VRAM scratch saved). At `B=1`, `mmvq` (`__dp4a`) is normally retained even with `FORCE_CUBLAS=ON` — verify whether `B<=8` or `mul_mat_id` falls into cuBLAS dequant at `34eb4f67`.
- **Immediate `-ub` bypass (no recompile):** sweep `-ub 64, 128, 256, 512`.
- **Patch blueprint (`ggml/src/ggml-cuda/mmq.cuh`):**

```cpp
// Adapt symbol names to ik_llama.cpp @ 34eb4f67
const int dev = ggml_cuda_get_device();
const size_t shmem_optin = std::min<size_t>(
    ggml_cuda_info().devices[dev].smpbo, 99u * 1024u); // guard sm_89 driver cap/bug

if (mmq_x_best == 0) {
    // 1) Fall back to minimal legal tile (e.g. mmq_x=8/16/32) if it fits 48 KiB;
    // 2) Otherwise return false from ggml_cuda_should_use_mmq(...) -> graceful cuBLAS
    //    fallback instead of GGML_ABORT (log type, ne00..ne11, cc, smpbo, req_shmem once).
}
```

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_NATIVE=ON -DGGML_LTO=ON -DGGML_CUDA_FORCE_CUBLAS=OFF \
  -DGGML_CUDA_FUSION=1 -DGGML_IQK_FA_ALL_QUANTS=ON \
  -DGGML_IQK_FLASH_ATTENTION=ON -DGGML_IQK_MUL_MAT=ON
```

*Difficulty:* Medium. *Gain:* Prefill **`1.5–2.5x`** (to `~43–95 tok/s`, capped by `98.8–113.5 t/s` PCIe unless layer-major DDR5 is added); decode `0–+8%` (`+15–30%` on `B=5` verify if `mul_mat_id` hit cuBLAS).

### 3.2 `GGML_CUDA_NO_PINNED=1` Root Cause & Fix

Verified repo + upstream facts:
1. **`llama-swap.service` is NOT missing `MEMLOCK`:** `appliance/router/systemd/llama-swap.service:15-17` **already sets** `LimitMEMLOCK=infinity`, `LimitNOFILE=1048576`, `Nice=-5`. `appliance/config/99-emoe-limits.conf:5-15` omits `saryd` (lists only `emoe` and `@video`), which only affects **interactive SSH/CLI** runs if `saryd` is not in `@video`.
2. **Linux 6.11 `mm/gup` regression (verified upstream):** fixed in commit `94efde1d1539` (cleanup `a1268be280d8`, Linux `6.12/6.13+`). `pin_user_pages()` / `cudaHostRegister()` fails with `EINVAL` on single allocations **`>2 GiB`** and **leaks `FOLL_PIN` pages** until reboot.
3. **Full-mmap pinning anti-pattern:** pinning `110.7 GiB` `IQ1_M` or `250 GB` shards exceeds memlock/RAM/`6.11` cap. Pin **only a bounded `64–256 MiB` staging ring** (matching `emoe_cuda.cu`), or chunk `cudaHostRegister` to `<= 1920 MiB`.

**Conditional decode gain warning:** `1 IQ1_M` H2D drops from `0.645–0.774 ms` (modeled pageable `10–12 GB/s`) to **`0.337 ms`** (measured pinned `22.94 GB/s`). Saving `25.8–36.7 ms` at `84` misses/tok (`+5–25%` decode) happens **only if `ik_llama.cpp` ignores `--moe-cache-cpu-share 1.0` and ships misses over pageable PCIe** (or on promotions/prefill). Verify on `rtx` first (`uname -r`, `ulimit -l`, `/proc/meminfo` `Mlocked`/`Unevictable`, and `grep -rn NO_PINNED`).

### 3.3 Reclaiming `~8.5 GiB` Idle VRAM (`--moe-cache-mib 7000 -> 14500..15200`)

Non-cache footprint = `15.4 GiB - 7000 MiB = 8,770 MiB (8.564 GiB)`. RTX 4090 = `24,564 MiB` (`23.988 GiB`). Leaving `1,300 / 1,000 / 794 / 600 MiB` safety margin gives `14500 / 14800 / 15000 / 15200 MiB`.

| `--moe-cache-mib` | `IQ1_M` Slots (`%` / per-L) | ES `α=0.8` | ES `α=1.0` (`Δ` vs `7000`) | ES `α=1.2` | `Δ` MB/tok (`α=1.0`) | DDR5 `55/65/75` Saved | Live `22.05` -> New (`DDR5-65` / `PCIe`) | Live `17.50` -> New (`DDR5-65` / `PCIe`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7000` (live) | `948` (`6.17%` / `23.70`) | `39.81%` | `53.36%` (`—`) | `65.81%` | `—` | `—` | `22.05` | `17.50` |
| `14500` | `1,964` (`12.79%` / `49.10`) | `52.30%` | `65.37%` (`+12.01 pp`) | `76.51%` | `223.1 MB` | `3.78 / 3.15 / 2.70 ms` | **`23.70` (`+7.5%`) / `27.85` (`+26.3%`)** | **`18.52` (`+5.8%`) / `20.97` (`+19.8%`)** |
| `14800` | `2,004` (`13.05%` / `50.10`) | `52.67%` | `65.70%` (`+12.34 pp`) | `76.79%` | `229.3 MB` | `3.88 / 3.24 / 2.77 ms` | **`23.75` (`+7.7%`) / `28.06` (`+27.2%`)** | **`18.55` (`+6.0%`) / `21.08` (`+20.5%`)** |
| `15000` | `2,031` (`13.22%` / `50.77`) | `52.92%` | `65.92%` (`+12.56 pp`) | `76.96%` | `233.4 MB` | `3.95 / 3.30 / 2.82 ms` | **`23.78` (`+7.8%`) / `28.19` (`+27.9%`)** | **`18.57` (`+6.1%`) / `21.16` (`+20.9%`)** |
| `15200` | `2,058` (`13.40%` / `51.45`) | `53.15%` | `66.14%` (`+12.78 pp`) | `77.14%` | `237.4 MB` | `4.02 / 3.36 / 2.87 ms` | **`23.81` (`+8.0%`) / `28.33` (`+28.5%`)** | **`18.59` (`+6.2%`) / `21.24` (`+21.4%`)** |

*Difficulty:* Trivial (single CLI flag). Highest guaranteed ROI. (Subtracting GPU HBM read at `800 GB/s`.)

### 3.4 Flags, Compiler Options & Upstream PRs

| Item | Status (Upstream vs Hypothesis @ `34eb4f67`) | Action & Expected Gain |
|---|---|---|
| `-rtr` (`--run-time-repack`) | **Verified upstream warning:** causes **output corruption on `deepseek41` / hybrid CPU+GPU MoE** (and breaks `-dple` / `dspark` / GPU DMA promotion) | **HARD-BLOCKED on `deepseek41`.** Never apply to `-dple`, `dspark`, or cached MoE until a logit-parity test passes (`cos > 0.999` vs baseline) |
| `-sas` (`--scheduler-async`) | Verified upstream | A/B test (`0–+8%` hybrid TG; Easy) |
| `-ser K_min,t` (PR `#239`) | Verified upstream — **QUALITY-LOSSY** REAP-style pruning | `k_eff=5` (`1.548 GB/tok`, saves `~2.3–2.7 ms` over `27.2 ms`), `k_eff=4` (`1.239 GB/tok`). **Mandatory PPL + coding pass@1 eval gate before keeping** |
| `--moe-cache-policy classlru` (PR `#2861`) | Verified upstream (`--moe-cache-cpu-share` = PR `#2883`, live `1.0`) | A/B `lru` vs `classlru` (`+0–5%`; Easy) |
| `-cuda graphs=0` vs `max-graphs=N` | Verified upstream | Disable only if graph capture breaks dynamic MoE pointers or bloats VRAM; else sweep `max-graphs=4..16` (Easy) |
| `--decode-overlap` / `--decode-boundary-overlap` | **Hypothesis** — check `--help`/src at `34eb4f67` | Test after removing `NO_PINNED=1` |
| Rank preload | **Hypothesis / custom warmup** | Seeds top-`K` router frequencies into VRAM at startup (`+0–3%` steady-state, smooths TTFT) |
| `HAVE_VNNI256` / `-march=raptorlake` | Verified upstream (`vpdpbusd` on `__AVXVNNI__`; both P & E Gracemont cores have AVX-VNNI, neither has AVX-512) | Verify `#define HAVE_VNNI256 1` in `iqk_config.h` and flags in `CMakeCache.txt` |
| `-DGGML_LTO=ON` | Verified upstream | Cross-TU inlining across `iqk` / `ggml-cuda` (`+2–6%` CPU-bound TG; Easy) |
| 2-stage PGO | Standard GCC/Clang (`-fprofile-generate=/tmp/pgo` -> rep workload -> `-fprofile-use -fprofile-correction`) | Pass on `CMAKE_C_FLAGS`/`CMAKE_CXX_FLAGS` ONLY — keep `CUDAFLAGS` clean! (`+4–10%` CPU-bound TG; Medium) |
| Upstream PR **`#2819`** & **`#2840`** | Verified upstream (`#2819`: fuse candidate pool block/pos selection; `#2840`: reuse selected rows) | Run `git log --oneline 34eb4f67..origin/main` on `rtx`; cherry-pick if missing (`+2–8%` MLA/indexer overhead) |

### 3.5 Hadamard KV Cache — Brutally Honest Audit (`c=32,768`)

`ik_llama.cpp` supports `--k-cache-hadamard` (`-khad`) / `--v-cache-hadamard` (`-vhad`); mainline `llama.cpp` has PR `#23615`. Exact byte math:

| KV Allocation | `F16` | `Q8_0` | `Q6_0` | `Q4_0` | `Q8_0 -> Q4_0` Saving | Equivalent Experts (`IQ1_M`) |
|---|---:|---:|---:|---:|---:|---:|
| `4L MLA c_KV=512 @32K` | `128.00 MiB` | `68.00 MiB` | `52.00 MiB` | `36.00 MiB` | **`32.00 MiB`** | `4.3` |
| `4L MLA 512+64 @32K` | `144.00 MiB` | `76.50 MiB` | `58.50 MiB` | `40.50 MiB` | `36.00 MiB` | `4.9` |
| `4L split K+V=1024 @32K` | `256.00 MiB` | `136.00 MiB` | `104.00 MiB` | `72.00 MiB` | `64.00 MiB` | `8.7` |
| `8L indexer 1x128 @32K` | `64.00 MiB` | `34.00 MiB` | `26.00 MiB` | `18.00 MiB` | `16.00 MiB` | `2.2` |
| `8L indexer 32x128 @32K` *(if unshared!)* | `2,048.00 MiB` | `1,088.00 MiB` | `832.00 MiB` | `576.00 MiB` | **`512.00 MiB`** | **`69.4`** |
| `36L SW=128 (512) @32K` | `4.50 MiB` | `2.39 MiB` | `1.83 MiB` | `1.27 MiB` | `1.12 MiB` | `0.2` |
| `4L MLA c_KV=512 @128K` | `512.00 MiB` | `272.00 MiB` | `208.00 MiB` | `144.00 MiB` | `128.00 MiB` | `17.3` |
| `40L dup 512+512 @32K` *(bug case!)* | `2,560.00 MiB` | `1,360.00 MiB` | `1,040.00 MiB` | `720.00 MiB` | **`640.00 MiB`** | **`86.7`** |

*Verdict:* `FWHT(512)` is only `4,608` adds/subs (`4L = 18,432` ops), but unfused launch adds `~8–20 µs/tok` while `68 MiB` `Q8_0` KV reads in `~69 µs` (`1.1 µs` with DSA `top_k=512`). **SKIP Hadamard KV at `c=32K`** unless the `rtx` KV dump reveals `40L` duplication (`1,360 MiB`) or unshared `32x128` indexer (`1,088 MiB`). Keep `q8_0`.

---

## 4. Part 1B — Untapped Build/Runtime/Kernel Audit: `llama.cpp-abl` (`UD-Q4_K_XL`)

1. **The `7.34 GiB` Non-Cache VRAM Gap (`15.90` vs `8.56 GiB`):**
   - `23.1 - 7.2 = 15.90 GiB` non-cache vs `ik_llama.cpp` `8.56 GiB` (`7.34 GiB` delta), while disk dense delta is only `23.07 - 20.96 = 2.11 GB (1.97 GiB)`.
   - **Striking match:** **`DSPARK Q8_0` = `7.98 GB = 7.43 GiB`!** Dump `--verbose` buffer sizes on `rtx` immediately to check: (a) implicit/unused DSPARK resident on GPU, (b) `token_embd`/output/shared experts on GPU vs CPU, (c) duplicated `40L` KV or unshared `32x128` indexer (`1.06 GiB`), or (d) giant FP16 cuBLAS scratch at `-ub 512`. Reclaiming `4.5 GiB` adds **`+257` `MXFP4` slots**.
2. **`LLAMA_MOE_CACHE_BUFFERED=0 vs 1`:** Pairing `DIRECT_IO=1` with `BUFFERED=1` double-buffers cold `MXFP4` experts in Linux page cache + heap, stealing `~10–20 GiB+` from warm RAM experts and burning `10.41 GB/s` DDR5 (at `3.47 GB/s` NVMe). Test `BUFFERED=0` (confirm `O_DIRECT` alignment first to avoid `EINVAL`) and sweep `IO_THREADS=8, 16, 24`.
3. **`GGML_CUDA_FORCE_MMQ=ON` A/B:** Currently `OFF`. `MXFP4` (`4.25 bpw`) -> `FP16` (`16 bpw`) expands `3.76x` in cuBLAS (`67.50 MiB`/exp). Native FP4 `mma` block-scale is **`sm_120+` (Blackwell) ONLY** — `sm_89` uses DP4A/dequant MMQ. Test whether `llama.cpp-abl` exposes an `sm_89` `MXFP4` MMQ kernel to save `0–1.5 GiB` FP16 scratch (`+0–85 MXFP4` slots).
4. **`read_ahead_kb=0` & `rq_affinity=1`:** `appliance/config/60-nvme-scheduler.rules:8-9` currently sets `rq_affinity="2"` and `read_ahead_kb="256"`. Change `read_ahead_kb` -> **`"0"`** (eliminates `64x` speculative readahead on random `mmap` Engram faults without affecting `O_DIRECT` or `a1`'s explicit `WILLNEED`). Change `rq_affinity` **`"2"` -> `"1"`** (or submit IO only from E-cores `16–23` with NVMe IRQ affinity pinned there) so completion IRQs never interrupt P-cores mid-AVX-VNNI.
5. **P-core vs E-core `-t` Sweep:** i9-14900KF has `8` physical P-cores (`0,2,4,6,8,10,12,14`, HT siblings `1,3,5,7,9,11,13,15`) + `16` E-cores (`16–31`). Sweep `-t 8` (`taskset -c 0,2,4,6,8,10,12,14`) vs `-t 16` vs `-t 24` for `L0..L39` (barrier stalls occur when slower E-cores or HT siblings lag on L1/L2-sensitive LUTs). Keep E-cores reserved for async IO; wake E-cores **only** for the post-`L39` synchronous CPU-DSPARK phase (Section 5.5). Expected: **`+3–12%`** on CPU-bound layers.
6. **`ngram-mod` Middle Band (`n-match=8..10`):** Live uses `n-match=12, n-min=2, n-max=7` (after live `a5` `n=1..3` failed from false-positive `B=5` bloat). Sweep `n-match=8, 9, 10` with `n-min=3..4, n-max=5..7` (`+0–8%` code, `1.00x` prose). Also sync stale `appliance/config/live/llama-swap.rtx.yaml`.

---

## 5. Part 2 — Five Novel `deepseek41`-Specific C++/CUDA/Systems Breakthroughs

### 5.1 Breakthrough #1: Simultaneous Same-Layer GPU+CPU Split-Expert Execution + P-Core AVX-VNNI Pinning

`ik_llama.cpp` **already** overlaps GPU hits and CPU misses via `--moe-cache-cpu-share` (currently `1.0`, sending 100% of VRAM misses to CPU). The actual bottleneck is: (a) static `1.0` leaves PCIe Gen4 (`22.94 GB/s`) idle whenever LUT-heavy `IQ1_M` AVX-VNNI decode fails to saturate DDR5 alone, (b) HT/E-core straggler tails under `-t 16`, and (c) `cudaStreamSynchronize` barriers (`40L`) instead of a `~1 µs` mapped doorbell.

```mermaid
flowchart LR
  R["GPU Stream 0: Router top-k (k=6)"] --> S["Split Selector (M misses vs f_opt)"]
  S -->|"VRAM hits + (M - m_cpu) H2D misses"| G["GPU MMVQ / DMA (PCIe <= 22.94 GB/s)"]
  S -->|"m_cpu misses (mapped doorbell seq)"| C["CPUs 0,2..14 (8P AVX-VNNI, zero HT)"]
  C -->|"partial_out[5120] (20 KiB, zero H2D copy)"| E["UVA Epilogue (bounded timeout + host fallback)"]
  G --> E
  IO["E-cores 16-23 (io_uring + Engram + IRQ)"] -. "isolated, zero P-core preemption" .-> C
```

**Fair Shared-IMC Contention Rule (eliminates asymmetric `eta` inflation artifact):**
Apply `eta = 0.92` bus turnaround penalty **symmetrically** to the split bus: `B_shared = 0.92 * B_mem`.

- `B_pcie_co = min(22.94, 0.40 * B_shared)`
- `r_gpu = 1 / (1 / B_pcie_co + 1 / 1008)`
- `B_cpu_co = min(B_cpu_solo, B_shared - B_pcie_co)`
- **CPU share (`--moe-cache-cpu-share`):** `f_opt = B_cpu_co / (B_cpu_co + r_gpu)` (**NOTE:** `f_opt` is the *CPU* share, not GPU share!)

> **Strict Necessary Condition:** Splitting beats solo CPU (`cpu_share=1.0`) **ONLY when `B_cpu_solo < 0.92 * B_mem`** (e.g., if `IQ1_M` LUTs cap 8 P-cores at `25–40 GB/s`). If `STREAM` + CPU benchmark shows 8 P-cores already hit `>= 0.92 * B_mem`, split gain is **`~0%`** — keep `--moe-cache-cpu-share 1.0`.

| `B_mem` (`B_shared`) | `B_cpu_solo = 25 GB/s` | `B_cpu_solo = 35 GB/s` | `B_cpu_solo = 45 GB/s` | `B_cpu_solo >= B_shared` |
|---|---|---|---|---|
| `55` (`50.6`) | `f_opt=0.558`, `44.8 GB/s` (`1.79x`) | `f_opt=0.605`, `50.2 GB/s` (`1.43x`) | `f_opt=0.605`, `50.2 GB/s` (`1.12x`) | **`cpu_share=1.0` (split `<= 0%`)** |
| `65` (`59.8`) | `f_opt=0.527`, `47.4 GB/s` (`1.90x`) | `f_opt=0.609`, `57.4 GB/s` (`1.64x`) | `f_opt=0.622`, `59.3 GB/s` (`1.32x`) | **`cpu_share=1.0` (split `<= 0%`)** |
| `75` (`69.0`) | `f_opt=0.527`, `47.4 GB/s` (`1.90x`) | `f_opt=0.609`, `57.4 GB/s` (`1.64x`) | `f_opt=0.667`, `67.4 GB/s` (`1.50x`) | **`cpu_share=1.0` (split `<= 0%`)** |

**Discrete Two-Phase Exact Makespan (`IQ1_M`, `B_mem=65`, `B_shared=59.8`, `B_cpu_solo=35 GB/s` LUT-capped, `t_db=2 µs`):**
- `M=1`: `(m_cpu=1, m_gpu=0)` `0.221 ms` (`1.00x` — never split `M=1`)
- `M=2`: `(1, 1)` `0.347 ms` vs `0.442 ms` (**`1.27x`**, incl. `t_db=2 µs`) *(only `(2,0)` if `B_cpu_solo >= ~44 GB/s`)*
- `M=3`: `(2, 1)` `0.444 ms` vs `0.664 ms` (**`1.49x`**)
- `M=4`: `(3, 1)` `0.666 ms` vs `0.885 ms` (**`1.33x`**)
- `M=5`: `(3, 2)` `0.690 ms` vs `1.106 ms` (**`1.60x`**)
- `M=6`: `(4, 2)` `0.887 ms` vs `1.327 ms` (**`1.50x`**)

*(For `UD-Q4_K_XL` cold NVMe misses using `READ_FIXED`, the miss source is NVMe rather than DDR5, giving free overlap with CPU RAM-hit misses.)*

**i9-14900KF Core-Role Partitioning:**
- **CPUs `0,2,4,6,8,10,12,14` (8 physical P-cores, HT siblings parked):** AVX-VNNI MoE miss pool (`sched_setaffinity`, `OMP_PROC_BIND=close`).
- **CPUs `16–19`:** `io_uring` SQ/CQ poll + NVMe `READ_FIXED` completions (`irqaffinity=16-23`, `rq_affinity=1`).
- **CPUs `20–23`:** Engram `O_DIRECT` prefetch + exact-LRU cache.
- **CPUs `24–31`:** HTTP / `llama-swap` / telemetry / CUDA host dispatch.

**C++/CUDA Blueprint (`cudaHostAllocMapped` Doorbell w/ Bounded Timeout + Fallback):**

```cpp
// Init: replace cudaHostRegisterDefault (emoe_cuda.cu:838) with Mapped for doorbell page only
struct alignas(64) MoeDoorbell {
    volatile uint32_t seq;           // GPU publishes step when router top-k is ready
    volatile uint32_t abort_flag;    // set on timeout -> host fallback path takes over
    uint32_t n_cpu, ids[6];
    float weights[6];
    volatile uint32_t cpu_done_seq;  // CPU releases after writing partial_out
    float partial_out[5120];         // 20 KiB (~0.9 us UVA read @ 22.94 GB/s), zero H2D memcpy!
};

// GPU Stream 0 epilogue: bounded spin prevents PCIe reverse-read hang / TDR reset!
__global__ void moe_uva_epilogue(float *__restrict__ y_gpu, MoeDoorbell *db,
                                 uint32_t seq, uint32_t d, uint64_t max_cycles) {
    __shared__ uint32_t timed_out;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint64_t t0 = clock64();
        timed_out = 0;
        while (__ld_volatile_u32(&db->cpu_done_seq) != seq) {
            if (clock64() - t0 > max_cycles) { // e.g. ~2-5 ms cap
                db->abort_flag = seq;
                timed_out = 1;
                break;
            }
            __nanosleep(250); // throttle PCIe reverse-read traffic!
        }
        __threadfence_system();
    }
    __syncthreads();
    if (timed_out) return; // host cudaLaunchHostFunc fallback completes reduction safely
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < d; i += gridDim.x * blockDim.x)
        y_gpu[i] += db->partial_out[i];
}
```

- **Failure modes & guards:** (1) Busy-poll generates reverse PCIe reads, blocks Stream 0 (stalling `L+1` H2D overlap), and hangs if CPU preempted -> `__nanosleep(250)` + `max_cycles` abort + `cudaLaunchHostFunc` fallback. (2) Keep `M <= 1` (or `M <= 2` when `B_cpu_solo >= 44 GB/s`) unsplit.
- **Difficulty / Realistic Gain:** Medium. **`+0%` if `B_cpu_solo >= 0.92*B_mem`**; **`+5–15%` (`+1.0–2.5 tok/s` on `IQ1_M`)** if LUT decode caps CPU below `0.92*B_mem` (plus `0.6–0.8 ms/tok` saved vs `40x cudaStreamSynchronize`).

---

### 5.2 Breakthrough #2: Dual-Quant Shadow-Tier / Cross-Tier Heterogeneous-Precision Expert Caching

**Why `UD-Q4_K_XL` Backbone OOMs (exact proof):**
`UD-Q4_K_XL` non-cache backbone = `15.90 GiB`. Adding a `14.5 GiB` expert cache needs `30.40 GiB > 23.988 GiB` (**OOM by `6.41 GiB`**; max cache `8.09 GiB` before driver ctx, live `7.20 GiB`). **All dual-quant configs MUST anchor on the `8.56 GiB` `UD-IQ1_M` backbone** (`8.56 + 14.50 = 23.06 GiB`, leaving `0.93 GiB`).

> [!IMPORTANT]
> **Pareto Positioning (Do NOT Stack with `IQ1_M` Max-Speed Track):** `Var A` is a **quality-per-GB mode**, NOT a `tok/s` win over reclaimed pure `IQ1_M`: at ES `α=1.0` (`7 ms` dense, VRAM `800`, DDR5 `65`), `Var A2` (`41.94 t/s` floor) and `Var A3` (`40.31 t/s` floor) are **`23.1%–26.1%` slower** than pure `IQ1_M 14800 MiB` (`54.55 t/s` floor), because `MXFP4` consumes `2.43x` more VRAM per slot (`828` vs `2,004`). It requires **both models on disk (`757 GB`)** and verified scale compatibility. Conversely, `Var C` is a **quality/speed hybrid** that beats `UD-Q4_K_XL` NVMe stalls by **`3.26–3.32x`**.

**Corrected Variant Capacity & ES (`80k` trials) Matrix (`14.5 GiB` VRAM, DDR5-65, NVMe `3.47`, `7 ms` dense):**

| Variant | VRAM (`14.5 GiB`) | RAM (of `125 GiB`) | True Free Margin* | NVMe Cold | ES `α=0.8 / 1.0 / 1.2` VRAM Hit | Exp+`7 ms` Floor (`α=1.0`) | Role |
|---|---|---|---|---:|---|---:|---|
| Live `IQ1_M` `7000 MiB` | `948` `IQ1_M` | `14,412` `IQ1_M` (**`103.91 GiB`**) | `~8.9–10.9 GiB` | `0` | `39.81 / 53.36 / 65.81%` | `21.57 ms` (`46.36 t/s`) | Baseline (`1.75 bpw`) |
| Reclaimed `IQ1_M` `14800 MiB` | `2,004` `IQ1_M` | `13,356` `IQ1_M` (`96.29 GiB`) | `~16.5–18.5 GiB` | `0` | `52.67 / 65.70 / 76.79%` | **`18.33 ms` (`54.55 t/s`)** | **Max-Speed `1.75 bpw`** |
| **Var A2 (2-tier)** | `828` `MXFP4` (`14.50 GiB`) | `14,532` `IQ1_M` (`104.77 GiB`) | **`~8.0–10.0 GiB`** | `0` | `37.73 / 51.16 / 63.67%` | `23.85 ms` (`41.94 t/s`) | `51–64%` act. @ `4.25 bpw`, 0 NVMe |
| **Var A3 (3-tier)** | `828` `MXFP4` (`14.50 GiB`) | `1,765` `IQ2_XXS` (`15.00`) + `12,767` `IQ1_M` (`92.05`) = `107.05 GiB` | **`~5.7–7.7 GiB`** | `0` | `37.73/51.16/63.67%` V; `57.65/69.95/80.24%` V+R2 | `24.81 ms` (`40.31 t/s`) | `70–80%` act. @ `>=2.06 bpw`, 0 NVMe |
| **Var B** | `2,031` `IQ1_M` (`14.64 GiB`) | `13,329` `MXFP4` = **`233.38 GiB` -> OOMs!** (partial `5,996` = `104.99 GiB`) | `~7.8–9.8 GiB` (partial) | `7,333` `IQ1_M` (`56.77 GB`) | `52.92 / 65.92 / 76.96%` | NVMe-dominated if cold | Not recommended |
| **Var C (excl.)** | `2,010` `IQ1_M` (`14.49 GiB`) | `5,996` `MXFP4` (`104.99 GiB`) | `~7.8–9.8 GiB` | `7,354` `IQ1_M` (`56.93 GB`) | `hV=65.75%`, `hR=23.21%`, **`hN=11.04%`** (`α=1.0`) | **`59.1 ms` NVMe** / `83.8 ms` tot (`11.94 t/s`) | **`3.26x` smaller NVMe** vs `Q4_K_XL` (`192.4 ms`)! |

*\*True Free Margin = `125 GiB - RAM_experts - ~8 GiB (OS/runtime) - 2..4 GiB (Engram LRU) - 0.24 GiB (staging)`. Note: `14,412 IQ1_M = 103.91 GiB` (NOT `96.8 GiB`).*

```mermaid
flowchart TB
  subgraph VRAM["VRAM 23.06 GiB (8.56 GiB IQ1_M backbone + 14.50 GiB cache)"]
    V["Var A: 828 MXFP4 | Var C: 2,010 IQ1_M"]
  end
  subgraph RAM["Host RAM (~105-107 GiB of 125 GiB)"]
    R["Var A2: 14,532 IQ1_M | Var A3: 1,765 IQ2_XXS + 12,767 IQ1_M | Var C: 5,996 MXFP4"]
  end
  subgraph NVME["NVMe CS2130 (3.47 GB/s)"]
    N["Var A: 0 cold | Var C: 7,354 IQ1_M shadow (3.26x smaller misses)"]
  end
  D["d_expert_desc[40*384] (480 KiB): atomic {ptr, ggml_type} bucketed dispatch"]
  V --> D
  R --> D
  N -->|"READ_FIXED staging"| R
```

**Repo Mapping (`emoe-format` / `emoe-cache`) & `mul_mat_id` Dispatch Blueprint:**
1. `engine/crates/emoe-format/src/header.rs:46` & `gguf.rs:104-141`: currently stop at `Iq4Xs = 12` (`ggml_id 23`). Add `Iq4Nl = 13` (`bs=32, bpb=18`, `ggml 20`), `Iq1M = 14` (`bs=256, bpb=56`, `ggml 29`), `Mxfp4 = 15` (`bs=32, bpb=17`, `ggml 39`), and `Iq1S = 16` (`bs=256, bpb=50`, `ggml 19`).
2. `engine/crates/emoe-format/src/slab.rs:16,29`: reuse `SLAB_FLAG_MIXED_QUANT` (`1 << 3`) and `encode_slab_role_quants` / `decode_slab_role_quants`; add a shadow side-table `(layer, expert, tier_id) -> {file_offset, payload_bytes, quant_type}` so `tiered.rs` tracks **per-tier `size_bytes`**.
3. Bucket active `top-k` by `ggml_type` — **never mix E8M0 `MXFP4` and 256-blk `IQ1_M` inside one warp tile:**

```cpp
struct alignas(16) ExpertDispatchDesc {
    const void *gate_ptr, *up_ptr, *down_ptr;
    uint8_t gate_qt, up_qt, down_qt, tier; // 29=IQ1_M, 16=IQ2_XXS, 39=MXFP4
};
// Static VRAM table: 40 * 384 * 32 B = 480 KiB.
// All buckets dequantize weights into common float / Q8_1 activation space and emit
// exact f32 partial sums into d_final_out. Rank static placement via activation-weighted
// Hessian/KL sensitivity: S(l,e) = freq(l,e) * mean(||y_MXFP4 - y_IQ1M||^2).
```

- **Failure modes & guards:** (1) Mixing formats in one warp tile -> silent garbage (`assert(desc.qt == bucket_qt)`). (2) Promoting `IQ1_M` over `MXFP4` without atomic 64-bit `(ptr, qt)` update -> crash/garbage. (3) Never load `Q8_0` Engram + `MXFP4` experts + `14.5 GiB` cache together.
- **Difficulty / Realistic Gain:** High (pack tool + bucketed `mul_mat_id` + ~2-min 100-prompt KL calibration). `Var A`: quality-up (`51–64%` at `4.25 bpw`, `0` NVMe); `Var C`: **`~106 ms` (`9.4 tok/s`, `+57%` vs live `6.00 t/s` `Q4_K_XL`)**, cutting `α=1.0` ES NVMe stalls `192.4 -> 59.1 ms` (`3.26x`) at `1.75 bpw` cold quality.

---

### 5.3 Breakthrough #3: Async CUDA-Stream `L/L+1` DMA Pipelining + Zero-Copy `READ_FIXED -> cudaHostRegister` + Exclusive Cache + `mHC` `W=1..3` Lookahead & `40L` Prefill

1. **Right-sized Bounded `StagingRing` + Dual-Pin Gate:**
   - Replace `a6`'s undersized `8 MiB` slots (`< 18.801 MB` `MXFP4`):
     - `UD-Q4_K_XL`: **`12 x 20 MiB = 240 MiB`** (or `8 x 20 MiB = 160 MiB`), `2.07 MiB` spare/slot.
     - `UD-IQ1_M`: **`16 x 8 MiB = 128 MiB`**, `0.62 MiB` spare/slot.
   - Register the *same* `4 KiB`-aligned, `mlock`'d ring (`<= 256 MiB << 2 GiB`) with `IORING_REGISTER_BUFFERS` (`linux_uring.rs`) **and** `emoe_cuda_host_register` (`emoe_cuda.cu:834`). **Gate on `uname -r >= 6.12` + live `rtx` coexistence test** (Linux 6.11 `mm/gup` refcount/`EINVAL` hazard). Register in order `mlock -> IORING_REGISTER_BUFFERS -> cudaHostRegister`; unregister in reverse order; keep `IORING_OP_READ` fallback.
   - **Corrected live `memcpy` saving (`UD-Q4_K_XL`):** At live **`6.00 tok/s` (`~8.5%` miss = `20.4` `MXFP4`/tok = `0.384 GB/tok` NVMe)**, buffered page-cache `memcpy` burns `2 * 0.384 = 0.767 GB/tok` DDR5 = **`11.80 ms/tok` (`+7.1%`)** at `65 GB/s` *(NOT `27.8 ms/tok`, which assumed a `20%` miss rate = `3.85 t/s`!)*.
   - **True exclusive cache:** `emoe-cache/src/tiered.rs` is already logically exclusive; turning off `BUFFERED=1` eliminates the **physical** page-cache + heap duplication in `llama.cpp-abl`.

```mermaid
sequenceDiagram
  participant E as E-cores 16-23 (io_uring)
  participant R as StagingRing (<=256 MiB, dual-pinned)
  participant S1 as CUDA Stream 1 (H2D / Promo)
  participant S0 as CUDA Stream 0 (Compute)
  Note over E,S0: Gate: uname -r >= 6.12 + rtx coexistence pass
  E->>R: IORING_OP_READ_FIXED (zero CPU memcpy)
  R->>S1: cudaMemcpyAsync(d_slot, staging[s], H2D)
  S1->>S1: cudaEventRecord(sync_events[s]) [DisableTiming]
  S0->>S0: Layer L compute
  S0-->>S1: cudaStreamWaitEvent(s0, sync_events[s], 0)
  S0->>S0: Layer L+1 reads d_slot
```

2. **Honest `B=1` vs `B=5` Stream-1 Overlap Law:**
   - `IQ1_M`: 1 H2D = `0.337 ms` (`NVMe = 2.23 ms`) vs `~0.30 ms`/layer compute -> `H2D/L = 1.12x`, `NVMe/L = 7.4x`.
   - `MXFP4`: 1 H2D = `0.820 ms` (`NVMe = 5.42 ms`) -> `H2D/L = 2.73x`, `NVMe/L = 18.1x`.
   - **Rule:** At `B=1`, `L -> L+1` H2D **cannot fully hide even 1 `MXFP4` miss** behind 1 layer; use Stream 1 for **multi-token background hot-promotion**, **`W=2..3` NVMe->RAM lookahead** (`IQ1_M`), or **`B=5` verify** (where per-layer compute grows `3–5x`).

3. **4-Stream `mHC` Online Ridge-Regression Shadow-Gate (`W=1..3`) & Lossless `40L` Layer-Major Prefill:**
   - Extend `emoe-prefetch/src/predictor.rs` (`MAX_LOOKAHEAD_WINDOW = 3` in `prefetcher.rs`): pool the 4 `mHC` streams (`4*5120 -> 5120`) -> fixed Rademacher/PCA projection `d=128` -> `E=384` logits per layer: `40 * (5120*128 + 128*384) * 2 B = 56.36 MB` (`fp16`), `56.4 MFLOP/tok` (`<0.1 ms`). Online diagonal ridge update `W <- W + eta*(y - Wx)x^T` tracks prompt domain shifts. Cap `max_nvme_inflight=4` and drop stale predictions (`is_stale_entry`).
   - **Lossless `40L` layer-major `ub=512` prefill sweep** (processes `L0..L19` then **`L20..L39`** strictly once across all 512 tokens, loading each expert once per chunk instead of `~10–40x` in token-major thrash — *retains decoder indexer `[24,28,32,36]`!*):
     - `UD-IQ1_M`: **`~279.9 tok/s`** pure DDR5-65 / **`~296.1 tok/s`** hybrid (`2,004` VRAM + `13,356` RAM split `36.86 + 22.94 = 59.8 GB/s`) vs live `28.6–38.0 tok/s` (`~7–10x` ceiling gap; PCIe-only = `98.8–113.5 t/s`).
     - `UD-Q4_K_XL`: NVMe ceiling `6.15 tok/s` (`83.2 s / 512 tok`).
- **Difficulty / Realistic Gain:** Medium-High. `~11.8 ms/tok` (`+7.1%`) on live `Q4_K_XL` from `O_DIRECT`/`READ_FIXED` copy elimination; unlocks **`~265 tok/s` lossless `40L` prefill ceiling** on `UD-IQ1_M` once paired with layer-major scheduling.

---

### 5.4 Breakthrough #4: Engram PLE Page-Cache Isolation + Token-Start Deterministic Prefetch + Bounded LRU

`per_layer_token_embd` (layers `[1,14]`, `24` heads/layer = `48` `256`-elem rows/tok) is **`110.59 GB` (`UD-IQ1_M`)** or **`195 GB` (`UD-Q4_K_XL` shard 8)**. Random `4 KiB` `mmap` faults evict warm expert pages (`213.74 > 125 GiB` on `IQ1_M`; double-buffered eviction storm with `BUFFERED=1` on `Q4_K_XL`).

**Exact `4 KiB` Read-Amplification Math (`(row_bytes - 1) / 4096` exact cross-page probability!):**

| Engram Quant | Row Stride | Logical / tok (`48` heads) | Exact Cross-Page Prob | Avg `4 KiB` Pages (`KiB`) | Read Amp (Min / Avg incl. cross-page) | BW Floor @ `3.47 GB/s` | Random IOPS Floor (`40–100 µs`: `QD=1` / `QD=32`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `IQ4_NL` (`110.59 GB`) | `144 B` | `6,912 B` (`6.75 KiB`) | **`3.49%`** (`143/4096`) | `49.68` (`198.7 KiB`) | `28.44x` / **`29.44x`** *(halved w/ 2-head coal.)* | `0.0567 ms` (`0.059 ms` avg) | `1.92–4.80 ms` (`QD=1`) / **`0.060–0.150 ms`** (`QD=32`) |
| `Q8_0` (`208.90 GB` pure*) | `272 B` | `13,056 B` (`12.75 KiB`) | **`6.62%`** (`271/4096`) | `51.18` (`204.7 KiB`) | `15.06x` / **`16.06x`** | `0.0567 ms` (`0.060 ms` avg) | same IOPS-bound regime |

*\*Verify shard 8 exact per-tensor `ggml_type` on `rtx` before hardcoding `272 B` stride.*

**Three-Layer Isolation Blueprint:**
1. **Kernel / udev / cgroup v2:** `60-nvme-scheduler.rules` -> `read_ahead_kb="0"`, `rq_affinity="1"`, `scheduler="none"`, `nomerges="1"`, NVMe IRQs pinned to E-cores `16–23`. Dedicated **`O_DIRECT` + `io_uring` (`QD=64`, `IORING_REGISTER_FILES`)** fd — never `mmap`. (If mmap fallback runs: `MADV_RANDOM` + `POSIX_FADV_DONTNEED`, accepting minor TLB shootdowns.) Wrap service in cgroup v2 (`memory.high=112G`, `memory.max=118G`, `io.weight=100` for Engram reader vs `1000` for demand MoE misses).
2. **Token-Start Deterministic Prefetch (L1 AND L14 before Layer 0):** Engram hashes depend *only* on `[t_{i-3}, t_{i-2}, t_{i-1}, t_i]`. Submit all `48` `O_DIRECT` reads in **1 `io_uring_submit` syscall** on E-core `20` before Layer 0 starts — completely hides `0.06–0.64 ms` behind `L0` (`~0.4–1.2 ms` `IQ1_M`, `~1.5–4 ms` `Q4_K_XL`) and `14` layers of slack for `L14`.
   *(Critical `B=5` caveat: tokens `t_1..t_4` are unknown until DSPARK finishes — see Section 5.5 for the `5x` verify read cost!)*
3. **Bounded `2–4 GiB` Exact-LRU Hot N-Gram Cache** (reuses `IntrusiveLru` from `emoe-cache/src/policy.rs`): `2 GiB` holds `12.20M` `IQ4_NL` (`1.59%`) or `7.06M` `Q8_0` (`0.92%`) rows; `4 GiB` holds `24.40M` (`3.18%`) or `14.13M` (`1.84%`) rows (`+32 B` meta/row).

```cpp
// Runs on E-core 20 before Layer 0; rd_len MUST round up to 8192 on cross-page rows!
void engram_prefetch_token(EngramReader *er, const uint32_t *ctx4, uint32_t step) {
    int queued = 0;
    for (int li = 0; li < 2; ++li) {                 // layers [1, 14]
        for (int h = 0; h < 24; ++h) {
            uint64_t row = engram_hash(li, h, ctx4);
            if (er->lru_lookup(li, h, row, er->out_buf[step & 1][li][h])) continue;
            uint64_t byte_off    = er->table_off[li][h] + row * er->row_bytes;
            uint64_t aligned_off = byte_off & ~4095ULL;
            uint32_t rd_len      = ((byte_off + er->row_bytes + 4095ULL) & ~4095ULL) - aligned_off;
            // rd_len == 4096 (96.51% IQ4_NL / 93.38% Q8_0) or 8192 (3.49% / 6.62%)!
            struct io_uring_sqe *sqe = io_uring_get_sqe(&er->ring);
            io_uring_prep_read(sqe, 0, er->scratch[li][h], rd_len, aligned_off);
            sqe->flags |= IOSQE_FIXED_FILE;
            io_uring_sqe_set_data64(sqe, (uint64_t)((li << 8) | h));
            queued++;
        }
    }
    if (queued) io_uring_submit(&er->ring); // single syscall for BOTH layers 1 & 14
}
```

- **Failure modes & guards:** Forgetting `8192` round-up silently truncates `3.49%` (`IQ4_NL`) / `6.62%` (`Q8_0`) of rows under `O_DIRECT`. Check `O_DIRECT` buffer alignment before turning off `BUFFERED=1`.
- **Difficulty / Realistic Gain:** Low-Medium (highest robustness/p99 win per LOC). Eliminates multi-second `kswapd` eviction stalls (`214 > 125 GiB` fix on `IQ1_M`!) + **`0.6–4.8 ms/tok` tail** (`+1–3 tok/s` `IQ1_M`, **`+0.5–1.5 tok/s` + p99 fix** `Q4_K_XL` w/ `BUFFERED=0`).

---

### 5.5 Breakthrough #5: DSPARK `B=5` Amortization, VRAM Cannibalization Fix, `0%` Acceptance Fix, `MoE-Spec`, `ngram-mod` & CED `h_20`

#### A. Coupon-Collector Amortization (`E=384, k=6, B=5 / K=4`, ES MC `10k` i.i.d. / `5k` Markov)

| Distribution | `B=2` (`M`) | `B=3` (`M`) | `B=4` (`M`) | `B=5` (`M(B=5)`) |
|---|---:|---:|---:|---:|
| Uniform (closed form) | `11.906` (`1.984x`) | `17.720` (`2.953x`) | `23.443` (`3.907x`) | `29.077` (`4.846x`) |
| `Zipf α=0.8` | `11.530` (`1.922x`) | `16.708` (`2.785x`) | `21.631` (`3.605x`) | `26.321` (`4.387x`) |
| `Zipf α=1.0` | `11.074` (`1.846x`) | `15.585` (`2.598x`) | `19.800` (`3.300x`) | `23.726` (`3.954x`) |
| `Zipf α=1.2` | `10.456` (`1.743x`) | `14.330` (`2.388x`) | `17.739` (`2.956x`) | `20.976` (`3.496x`) |
| Markov `Zipf(1.0)+γ=0.25` | `9.90` (`1.65x`) | `13.49` (`2.25x`) | `16.84` (`2.81x`) | `19.94` (`3.324x`) |
| Markov `Zipf(1.0)+γ=0.35` | `9.43` (`1.57x`) | `12.56` (`2.09x`) | `15.53` (`2.59x`) | `18.34` (`3.056x`) |
| Markov `Zipf(1.0)+γ=0.55` | `8.42` (`1.40x`) | `10.71` (`1.79x`) | `12.90` (`2.15x`) | `15.00` (`2.499x`) |
| Markov `Zipf(1.0)+γ=0.75` | `7.38` (`1.23x`) | `8.72` (`1.45x`) | `10.00` (`1.67x`) | `11.24` (`1.874x`) |
| **DSPARK draft (`E=128, k=3`, `B=5`)** | — | — | — | `Unif 14.30 (4.77x)` · `Z0.8 13.07 (4.36x)` · **`Z1.0 11.97 (3.99x)`** |

- **Acceptance mapping (geometric `E[acc] = (1 - τ^5) / (1 - τ)`):** `3.42 tok/step <-> τ=0.8088` (live `τ=0.806 -> 3.401`, **NOT** linear `1 + 4*0.806 = 4.224`!); `2.20 <-> τ=0.5737`; `1.50 <-> τ=0.3362`.
- **Fundamental Law (`M_max = (E[acc]*T(1) - T_dense(5) - T_draft) / T_moe(1)`):** On NVMe/PCIe-dominated steps, **`M(B=5) < E[acc]`** is mandatory — i.i.d. `Zipf α<=1.0` (`M=3.95–4.85x`) *always loses* unless cross-token correlation pushes `γ >= 0.30` (`M <= 3.06x`).
- **Live `Q4_K_XL 4.80 -> 4.91 tok/s` reconciliation:** `T(1) = 208.3 ms`, `T(5) = 696.5 ms (3.34x)`. Dropping cache `7.2 -> 0.8 GiB` (`411 -> 45.7` slots) drops ES `α=1.0` hit rate `40.13% -> 11.86% (-28.3 pp)`, adding `~20 ms/tok` DDR5 spill (`T_draft=8 ms`), implying `M(B=5) = 3.11x` (`Zipf1.0 + γ ≈ 0.35`). Preserving `7.2 GiB` + CPU `IQ3_XXS` lifts that exact workload `4.91 -> 5.33 t/s` (`6.53 t/s` if `M=2.50`).
- **Missing `5x` Engram Verify Cost (MUST subtract!):** `B=5` executes `5 * 48 = 240` Engram lookups (`~960 KiB` @ 4 KiB/page = **`0.30–0.75 ms` @ `QD=32`**, or **`9.6–24.0 ms` if unbatched `QD=1`!!**), and `t_1..t_4` are unknown until DSPARK finishes (shrinking L1 prefetch slack to L0 only). Subtracting `~1.5 ms` trims `IQ1_M` VRAM-DSPARK code projection from `47.37 -> 46.41 tok/s`.
- **Modeled `IQ1_M 14.5 GiB` `K=0` reconciliation:** `33.21 ms (30.11 t/s)` assumes **`T_dense(1) = 18.0 ms`** (`18.0 + 240*(0.5*0.00768 + 0.5*0.1191) = 33.21 ms`, matching `IQ1_M 7000 MiB`: `18.0 + 33.09 = 51.09 ms`). At `T_dense(1) = 12.0 ms`, exact Python gives **`27.45 ms (36.43 t/s)`** at DDR5-65 (`30.05 ms` at DDR5-55). Re-baseline `T_dense(1)` after `STREAM`!

#### B. Solving the `Q8_0` DSPARK VRAM Cannibalization Trap

`Q8_0` DSPARK = `7.98 GB (7.43 GiB)`. Keep `dspark.markov.*`, norms, biases, `fuse_alpha`, `mask_embed` (and `lm_head` if present) at `Q8_0/F16`; quantize routed experts only (`H1`: shared `lm_head`, `f_dense=7.4%=0.55 GiB`; `H2`: own `lm_head`, `f_dense=18.2%=1.35 GiB` — **verify `H1/H2` via GGUF header dump on `rtx`!**):

| DSPARK Quant (`bpw`) | `H1` / `H2` Size (`GB` / `GiB`) | Saved vs `Q8_0` | `Q4_K_XL` Max Cache (no reserve) | `IQ1_M` Safe Cache (`0.8 GiB` res.) | ES `α=1.0` Hit (`Q4` H1 / `IQ1` H1) | CPU `H1` Read `Z1.0` (`11.97/128`) `@55/65/75` |
|---|---|---|---|---|---|---|
| `Q8_0` (`8.50`) | `7.98` / `7.43` | `0.00 GiB` | `0.66 GiB` (`46E` live `0.8`) | `7.20 GiB` (`986E`) | `11.86% / 53.99%` | `1,282 MB` (`23.3/19.7/17.1 ms`) |
| `Q4_K_M` (`4.833`) | `4.79/4.46` · `5.16/4.81` | `2.62–2.97 GiB` | `3.28–3.63 GiB` (`136E` H1*) | `9.82–10.17 GiB` (`1,348E`*) | `24.08% / 59.17%` | `985 MB` (`17.9/15.2/13.1 ms`) |
| `IQ4_XS` (`4.25`) | `4.29/3.99` · `4.72/4.39` | `3.04–3.44 GiB` | `3.70–4.10 GiB` (`160E` H1*) | `10.24–10.64 GiB` (`1,407E`*) | `26.36% / 59.89%` | `936 MB` (`17.0/14.4/12.5 ms`) |
| **`IQ3_XXS` (`3.06`)** | **`3.25/3.03` · `3.80/3.54`** | **`3.89–4.40 GiB`** | `4.55–5.06 GiB` (`209E` H1*) | **`10.5–11.0 GiB` clamped!** (`1,525E`*) | `30.04% / 61.21%` | **`839 MB` (`15.3/12.9/11.2 ms`)** |
| `IQ2_XXS` (`2.06`) | `2.38/2.22` · `3.04/2.83` | `4.60–5.21 GiB` | `5.26–5.87 GiB` (`250E` H1*) | `11.80–12.41 GiB` (`1,624E`*) | `32.67% / 62.26%` | `758 MB` (`13.8/11.7/10.1 ms`) |

*\*Slot counts match conservative driver/scratch reserve (`Q4`: `0.8 GiB + saved`, `IQ1`: `~1.6 GiB` reserve).*

> [!WARNING]
> **Hard OOM Guards:**
> 1. **VRAM `IQ3_XXS` DSPARK on `UD-IQ1_M`:** `8.56 + 11.51 + 3.03 (H1) = 23.10 GiB` (`0.89 GiB` left before KV + draft scratch). **Clamp `IQ1_M` cache to `10.5–11.0 GiB`!**
> 2. **CPU `IQ3_XXS` DSPARK on `UD-Q4_K_XL`:** `105 (RAM cache) + 3.03 (H1) + 2–4 (Engram LRU) + 8 (OS/rt) = 118.0–120.0 GiB` (**`120.8 GiB` under `H2`** of `125 GiB`!). **OOMs if `BUFFERED=1`** — requires `BUFFERED=0` + `O_DIRECT` Engram (and check `H1/H2`: `H2` adds `+0.80 GB` = `+10.7–14.5 ms` CPU draft read!).

**Asymmetric Deployment Verdict:**
- **`UD-Q4_K_XL` -> 0-GiB CPU-offloaded `IQ3_XXS`** (wake `P+E` cores sequentially *after* `L39` for full DDR5 BW — never confine sync draft to E-cores alone!).
- **`UD-IQ1_M` -> VRAM `IQ3_XXS` (`10.5–11.0 GiB` cache) iff `h2=0`**, otherwise CPU-offloaded.

#### C. Root-Causing `ik_llama.cpp` (`34eb4f67`) `0%` DSPARK Acceptance (5-Min Harness)

Ranked hypotheses: (1) **bidirectional vs causal/`sw=128` draft mask** (`[anchor, M, M, M, M]` must attend bidirectionally inside the 5-token block); (2) **0-indexed `[37,38,39]` tap & post-Sinkhorn `mHC` collapse** (`5120`, NOT un-collapsed `4x5120`); (3) **`-rtr` enabled** (confirmed upstream corruption — force OFF!); (4) **`-dple` Engram `[1,14]` parity**; (5) **RoPE `pos_0`, `mask_embed` ID, `dspark.markov` transpose/sign, `fuse_alpha`, chat-template, `--temp 0` parity**.

**5-minute isolation harness** (`llama.cpp-pcache` vs `ik_llama.cpp@34eb4f67`, fixed prompt, `--temp 0 --seed 1 -n 8`):
1. Dump target top-5 logits at `pos=0..4` (if diverged, bug is target/Engram/mHC, not DSPARK).
2. Dump `L2(h_tap[l])` & cosine similarity at `[37,38,39]` (require **`cos > 0.999`**).
3. Dump pre-Markov vs post-Markov draft top-5 logits (isolates draft attn/tap vs `dspark.markov`).
4. Print draft `kv_pos`, `attn_mask[0..4, 0..4]`, `draft_ids[0..4]` vs `target_argmax[0..4]`.

#### D. `MoE-Spec` Verification, `ngram-mod` Cascade & CED `h_20` Hooks

**`emoe-speculative` calibration defects to fix:** `cost_model.rs:27-38` still hardcodes `7 GB/s NVMe`, `25 GB/s PCIe`, `~10 MB` slab (`t_nvme_expert_ms=1.60` underestimates CS2130 `MXFP4` `5.42 ms` by **`3.39x`**!), linear `expected_distinct_experts`, and `gate.rs` uses mean `h0, h1` instead of worst-layer `max_L(miss_L)`. Extend `tools/capture_router_trace.py` (`compute_trace_stats`) with `union_distinct_by_B`, `layer_worst_miss`, `zipf_alpha` (log-log OLS), and `consecutive_gamma`.

```cpp
// Stage A (100% LOSSLESS): h_20 & per-layer prefix truncation before catastrophic cold miss
// Caveat: Stage A at h_20 sees L0..19 misses only (cannot see oracle L20..39 misses ahead of L20).
int k_keep = B - 1, nvme_misses = 0;
for (int t = 1; t < B; ++t) {
    int t_cold = count_unseen_nvme_misses(layer, topk_ids[t], seen_mask);
    if (nvme_misses + t_cold > c_miss_layer_budget) { k_keep = t - 1; break; }
    nvme_misses += t_cold;
    mark_seen(seen_mask, topk_ids[t]);
}
// Stage B (MoE-Spec, arXiv:2602.16052 — LOSSY / EVAL-GATED!): tail-ranked cold-expert cap C_miss.
// Dropping experts alters logits p_tilde != p (breaks exact rejection sampling unless rejected
// tokens re-verify at B=1, which pays the cold miss anyway!). Keep t=0 pinned; gate behind PPL/coding eval.
```

- **CED `h_20` (`KV sources [2,8,14,20]`, decoder indexer `[24,28,32,36]`):** Decode/verify cannot skip `L0..19`. Two real hooks: (1) cheap KV rollback on `[2,8,14,20]` (still roll back decoder indexer `[24,28,32,36]`!); (2) **mid-layer prefix truncation at `h_20`**: dropping 1 bad draft token at `h_20` saves `70–110` expert evals = **`45.8–71.2 ms` on `Q4_K_XL`** (`5.7–8.2 ms` on `IQ1_M`), and avoiding 3 cold NVMe misses saves `16.25 ms` (`Q4`) / `6.69 ms` (`IQ1`).
- **`ngram-mod` Cascade & `a5` Disambiguation:** Live `llama.cpp-abl` `a5` (`n=1..3` false-positive spam -> `T=471.7 ms`, **`2.65 t/s` = `0.44x`**!) is *distinct* from repo `results.tsv` SLRU-ratchet `a5`. Enable `ngram-mod` FIRST (`0 VRAM`, `~10 µs` lookup): `n-match=8..10, n-min=3..4, n-max=5..7` (`Q4_K_XL`) or `n-match=8..12, n-min=2..3, n-max=5..8` (`IQ1_M`). Fall through to DSPARK only when `match_len < n_match_hi` AND `SpeculativeGate` allows `K* >= 1`; else `K=0` (`1.00x`).
- **Calibrated Gated Modeled Results (`min_speedup=1.03`, subtracting `~1.5 ms` `5x` Engram verify where noted):**
  - `Q4_K_XL 7.2 GiB + CPU IQ3_XXS (13.1 ms)`: `K=0: 6.00 t/s` | Code-High (`γ=0.55`): Gate `K*=3 -> ~8.25 t/s (1.37x)` | Code-Mod (`γ=0.35`): Gate `K*=2 -> ~7.00 t/s (1.17x)` | Non-code (`Z1.0, acc=2.20`): Always `B=5` `3.43 (0.57x)` -> **Gate `K*=0: 6.00 (1.00x)`**.
  - `IQ1_M 10.8 GiB + VRAM IQ3_XXS (3.5 ms, iff h2=0)`: Code-High `~46.4 t/s` (after `1.5 ms` `5x` Engram verify!) | Non-code -> **Gate `K*=0 (1.00x)`**.

---

## 6. Non-Double-Counted Stacked Projections

*No naive multiplication:* raising `IQ1_M` VRAM `7000 -> 14800 MiB` shrinks miss fraction `46.6% -> 34.3%`, cutting remaining payoff of CPU/PCIe/pin fixes by `~26–27%`. `ngram-mod` and `DSPARK` are mutually exclusive cascade branches. `Var A`, `-ser`, and `MoE-Spec Stage B` are separate quality/lossy tracks.

### A. `ik_llama.cpp` (`UD-IQ1_M`) — Live: `17.50–22.05 t/s` (`45.35–57.14 ms`), Prefill `28.6–38.0 t/s`

| Stage | Lossless / Lossy | Workload | Realistic Step / `tok/s` | Confidence |
|---|---|---|---|---|
| Baseline live | Lossless | All | `45.35–57.14 ms` (`17.50–22.05 t/s`) | Verified |
| + `--moe-cache-mib 14500..15000` | Lossless | All | `41.8–42.1 ms` (`23.7–23.9 t/s` DDR5) / `35.4–35.6 ms` (`28.1–28.2 t/s` PCIe) | Modeled (`ES α=1.0`) |
| + Engram `O_DIRECT` + bounded pin ring + `-t` P-core + `LTO`/`PGO` | Lossless | All | **`22.9–27.2 ms` (`36.8–43.7 t/s`)** *(`39–46 GB/s` eff conservative)* | Modeled (needs `STREAM` + `majflt`) |
| + `mmq.cuh` patch, `FORCE_CUBLAS=OFF` | Lossless | Prefill `ub=512` | **`43–95 t/s`** (`1.5–2.5x`; PCIe cap `98.8–113.5`, **`~265 t/s`** w/ layer-major DDR5 `40L`) | Modeled |
| + `ngram-mod` (`n-match=8..12, n-max=5..8`) | Lossless | Code / Non-code | **`~47–55 t/s`** code (`1.2–1.4x`, no DSPARK) / **`1.00x`** non-code | Modeled |
| *Alt branch:* + VRAM `IQ3_XXS` DSPARK (`10.5–11.0 GiB` cache) + Gate | Lossless | Code / Non-code | **`~46–50 t/s`** code (`1.35–1.55x` over `~31 ms`, iff `h2=0`) / **`1.00x`** non-code | Modeled (needs `0%` fix + `5x` Engram) |
| *Lossy alt:* + `-ser k_eff=5` | **Lossy (eval-gated)** | All | Saves `~2.3–2.7 ms` (`~40.8 t/s` over `27.2 ms`) | Modeled |
| *Quality alt:* `Var A2/A3` (`828 MXFP4` VRAM) | Quality-up | All | `40.3–41.9 t/s` floor (slower than `54.55 t/s` `IQ1_M` floor; `0` NVMe, `4.25 bpw` hot) | Modeled (do not stack) |

### B. `llama.cpp-abl` (`UD-Q4_K_XL`) — Live: `5.20–6.74 t/s` (`148.4–192.3 ms`, mid `6.00` / `166.7 ms`)

| Stage | Lossless / Lossy | Workload | Realistic Step / `tok/s` | Confidence |
|---|---|---|---|---|
| Baseline live (`7.2 GiB`, `n-match=12`) | Lossless | All | `166.7 ms` (`6.00 t/s`, range `5.20–6.74`) | Verified |
| + `BUFFERED=0` + `READ_FIXED` + `read_ahead_kb=0` + `rq_affinity=1` + Engram `O_DIRECT` | Lossless | All | **`~145–152 ms` (`6.6–6.9 t/s`)** *(saves `11.8 ms` copy + `3–10 ms` Engram)* | Modeled |
| + **IF** `7.34 GiB` dump reclaims `~4.5 GiB` (`+257E`) | Lossless | All | **`~138–144 ms` (`6.9–7.2 t/s`)** | Hypothesis |
| + `ngram-mod` (`n-match=8..10`) | Lossless | Code / Non-code | **`~8.5–9.5 t/s`** code / **`~7.0 t/s` (`1.00x`)** non-code | Modeled |
| *Alt branch:* + CPU `IQ3_XXS` DSPARK (`0 GiB` VRAM, `BUFFERED=0`!) + Gate | Lossless | Code / Non-code | **`~8.0–9.0 t/s`** code (`1.17–1.37x`, `~118 ms`) / **`1.00x`** non-code | Modeled (needs `H1/H2` check; watch `118–120.8 GiB` RAM!) |
| *Quality/speed alt:* `Var C` (`IQ1_M` cold shadow, `8,006E`) | Quality trade | All | **`~91–106 ms` (`9.4–11.0 t/s`)** *(cuts ES NVMe `192.4 -> 59.1 ms`, `1.75 bpw` cold)* | Modeled |

---

## 7. Stale Repo Assumptions to Clean Up (separate commit; NOT used above)

| File & Lines | Stale / Missing Assumption |
|---|---|
| `engine/crates/emoe-speculative/src/cost_model.rs:27-38` | Hardcodes `7 GB/s` NVMe, `25 GB/s` PCIe, `~10 MB` slab, `t_nvme_expert_ms=1.60`, `gamma=0.72` |
| `engine/crates/emoe-sim/src/{hw_profile.rs:55-60,config.rs:108-109,lib.rs:103-104,simulator.rs:846-879}` | Defaults to `7.0 GB/s` NVMe, `25.0 GB/s` PCIe, `gamma=0.72`, bogus `prefill_tok_s = decode_tok_s * 3.5` |
| `results.tsv:1-11` | `a0..a7` (`25.35 -> 25.63`) are invalidated pre-reset v1 numbers (`MiB/s` mislabeled `MB/s`); `v2-baseline`/`v2-tuned` still use `7 GB/s` / `8 MiB` / `32Lx64E` |
| `docs/PLAN_T_MINUS_2.md` | Stale snapshot at `5924d02` (pre-v2 reset, pre-`emoe-kv`, says NVMe/DDR unknown) |
| `engine/crates/emoe-format/src/{gguf.rs:102-120,header.rs:33-48}` | Missing `ggml_type` mappings for `IQ1_S (19)`, `IQ4_NL (20)`, `IQ1_M (29)`, `MXFP4 (39)` |
| `appliance/config/99-emoe-limits.conf:5-15` | Lists `emoe` and `@video`, omits `saryd` (interactive SSH/CLI only; `llama-swap.service:15` already sets `LimitMEMLOCK=infinity`) |
| `appliance/config/60-nvme-scheduler.rules:8-9` | Sets `rq_affinity="2"` and `read_ahead_kb="256"` (should be `"1"` and `"0"`) |
| `README.md:55-57,248` & `GOAL.md:4-6` | Cite `7–14 GB/s` NVMe, `25 GB/s` PCIe, v1 `TTFT 139.50 ms` |
| `appliance/config/live/llama-swap.rtx.yaml:39-67` | Stale vs live (`-c 16384`, missing `-cmoe`, `--moe-cache-cpu-share 1.0`, `-t`, `-ub 512`, `ngram-mod`, `ik_llama.cpp` profile) |

---

## 8. Runnable `rtx` Day-1 Diagnostic & Validation Checklist

```bash
# 1) Kernel, memlock, page-cache eviction & disk reconciliation (5 min, read-only)
uname -r                                            # >= 6.12 clears Linux 6.11 mm/gup >2 GiB pin leak
ulimit -l; groups saryd
systemctl --user show llama-swap.service -p LimitMEMLOCK -p LimitNOFILE
grep -iE "Mlocked|Unevictable|Buffers|Cached" /proc/meminfo
stat -c '%s %n' /models/UD-Q4_K_XL/*.gguf /models/UD-IQ1_M/*.gguf   # check decimal vs binary + shard 8
# Dump shard 8 Engram tensor ggml_type + DSPARK n_draft_layers, d_ff, lm_head sharing (H1 vs H2)

# 2) Measure live DDR5 ceiling (solo vs concurrent cudaMemcpyAsync H2D -> locks B_mem, B_cpu_solo, eta)
./stream_triad_bench                                # solo DDR5 GB/s, then co-run w/ pinned H2D loop
fio --direct=1 --ioengine=io_uring --rw=randread --bs=4k --iodepth=32 --filename=/models/test.bin --runtime=10

# 3) #1 Highest-ROI A/B: ik_llama.cpp VRAM reclaim (monitor nvidia-smi peak during ub=512 prefill!)
for M in 7000 14500 14800 15000 15200; do
  echo "=== moe-cache-mib=$M ==="
  # launch w/ --moe-cache-mib $M (NO -rtr!); record decode t/s, prefill t/s, peak VRAM, majflt (/proc/pid/io)
done

# 4) Verify ik_llama.cpp @ 34eb4f67 flags & CUDA pin/MMQ sources
grep -rn "NO_PINNED\|cudaHostAlloc\|cudaHostRegister\|ggml_cuda_host_malloc" ~/ik_llama.cpp/ggml/src/ggml-cuda/
grep -rn "mmq_x_best\|smpbo\|sharedMemPerBlock" ~/ik_llama.cpp/ggml/src/ggml-cuda/mmq.cuh
grep -E "HAVE_VNNI256|LTO|MARCH|FORCE_CUBLAS" ~/ik_llama.cpp/build/CMakeCache.txt ~/ik_llama.cpp/build/*/iqk_config.h 2>/dev/null
git -C ~/ik_llama.cpp log --oneline 34eb4f67..origin/main | grep -E "2819|2840|deepseek41|dspark"

# 5) Test dual-pin staging coexistence (240 MiB = 12x20 MiB; ONLY if uname -r >= 6.12!)
# Verify mlock -> IORING_REGISTER_BUFFERS -> cudaHostRegister succeeds w/ zero EINVAL/ENOMEM

# 6) llama.cpp-abl 7.34 GiB VRAM dump + BUFFERED=0 + udev + P-core -t sweep
# Run --verbose to list buffer sizes (GPU/CPU/KV/DSPARK/scratch)
# Test BUFFERED=0 w/ DIRECT_IO=1; set read_ahead_kb=0, rq_affinity=1; compare vmstat/page cache RSS
for T in 8 16 24; do echo "=== -t $T ==="; taskset -c 0,2,4,6,8,10,12,14 echo "pin check for -t 8"; done

# 7) 5-min DSPARK 0% isolation harness (fixed prompt, --temp 0 --seed 1 -n 8)
# Compare llama.cpp-pcache vs ik_llama.cpp@34eb4f67: target top-5 logits -> L2/cos(h_37,38,39) > 0.999
# -> pre-Markov vs post-Markov draft top-5 -> attn_mask[0..4,0..4] & kv_pos & -rtr OFF!
```
