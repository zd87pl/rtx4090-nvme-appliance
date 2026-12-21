# T-2 Days Audit & Execution Plan (`rtx4090-nvme-appliance` @ `5924d02`)

## Goal Description

Concrete, prioritized architectural and Day-1 execution plan covering the entire `rtx4090-nvme-appliance` repository (`appliance/`, `engine/`, `docs/`, `tools/`) at HEAD `5924d02f640f35b26dc652d62a0e269edd25b4d2` ahead of RTX 4090 hardware arrival (RTX 4090 24 GB VRAM Ada `sm_89`, 128 GB RAM, 2 TB NVMe SSD, headless Omarchy Arch Linux over Tailscale).

### Verified Baseline at HEAD `5924d02`

- **Git state:** `5924d02f640f35b26dc652d62a0e269edd25b4d2` (`chore(ratchet): record follow-up iterations a6-a7`), clean working tree.
- **Passing host checks (macOS M5 Max, verified):**
  - `cargo test --manifest-path engine/Cargo.toml --workspace --quiet` (all unit/integration tests pass)
  - `EMOE_CUDA_BUILD_DIR="$PWD/engine/cuda/build" cargo test --manifest-path engine/Cargo.toml -p emoe-cuda-ffi --features cuda-ref --quiet` (3 passed)
  - `ctest --test-dir engine/cuda/build --output-on-failure` (`test_cuda_abi` passed)
  - `pytest -q appliance/tests` (33 passed)
  - `bash -n appliance/install.sh appliance/lib/*.sh appliance/scripts/*.sh docs/demo.sh` (exit 0)
- **Ratchet state ([a7_metrics.json](../runs/a7_metrics.json) vs [a6.json](../runs/a6.json)):**
  - `a0` baseline `25.3518` -> `a3` kept `25.4991` -> `a7` kept `25.6276` (`+1.09%`).
  - `zipf-markov`: `pin_promotions=10705`, `pin_evictions=10672` (thrashing every 8 tokens).
  - `phase-shift`: `pin_promotions=9369`, `pin_evictions=9350`, `prefetch_accuracy=0.500566`, `prefetch_wasted=11906`.
  - `uniform-adversarial`: `prefetch_wasted=40279` (`6.40%` accuracy), `bytes_read_nvme=233.72 GB`, `nvme_throughput_mb_s=6675.720215` (exact `7e9 / 1048576` MiB/s ceiling).
  - **Root cause of `a6` discard:** `a6` (circuit breaker, compared against `a3`'s `25.4991` bar) slashed `uniform-adversarial` `prefetch_wasted` down to `689` and `bytes_read_nvme` to `179.16 GB` (`decode_tok_s=15.62`), yet `composite_geomean_tok_s` dropped to `25.2280` because (1) `phase-shift` tripped `<18%` during transition (`vram_hit_rate=0.606201` vs `a7` `0.625916`) and (2) [simulator.rs](../engine/crates/emoe-sim/src/simulator.rs#L244) defines `nvme_queue_pressure = tok_nvme / tot` (ignoring prefetch reads!), so [compare.rs](../engine/crates/emoe-speculative/src/compare.rs#L73) gave **zero credit** for saved NVMe bandwidth while penalizing lower `prefetch_coverage`.

---

## Governance & Safety Notes

> [!WARNING]
> **Protected ratchet files require explicit human approval to edit:** [checks.sh](../checks.sh#L8) protects `emoe-sim`, `emoe-cli`, `appliance`, and `tools` from autonomous ratchet changes. Fixing `emoe-sim` physics (removing the bogus token-0 15% discount, adding PCIe H2D cap, including prefetch reads in `nvme_queue_pressure`, standardizing `MB/s` vs `MiB/s`) will change baseline scores and must be done as an explicit human-approved baseline reset outside the ratchet loop. In addition, `engine/cuda/**` and `engine/crates/emoe-cuda-ffi/**` are currently unlisted in both Editable and Protected in [program.md](../program.md) and [checks.sh](../checks.sh) and should be explicitly classified.

> [!CAUTION]
> **Destructive Day-1 ops guarded in P0:** At `5924d02`, [02-storage-io.sh](../appliance/scripts/02-storage-io.sh#L155-L170) overwrote `/etc/mdadm.conf` (`>`), lacked unmounted/non-boot device checks before `mdadm --create` / `mkfs.*`, and [nftables.conf](../appliance/config/nftables.conf#L6) ran `flush ruleset` without a rollback timer or LAN SSH fallback. Do not run unhardened revisions live on hardware.

---

## Open Decisions to Confirm on Arrival

> [!NOTE]
> These items cannot be resolved from the repo alone and should be confirmed on Day 0 / Day 1:
> 1. **Storage layout on arrival:** Single 2 TB NVMe SSD (btrfs `chattr +C` vs dedicated XFS partition), or dual-NVMe `mdadm` RAID0 (`512K` chunk, `-d su=512k,sw=2`).
> 2. **LAN SSH fallback during bringup:** Whether to pass `--allow-lan-ssh <cidr>` to `04-tailscale-systemd.sh` until `tailscale serve` is verified from a peer device.
> 3. **Target Day-1 GGUF models for `.emoe` repacking:** Exact Hugging Face model shards (e.g., `qwen4-35b-a3b-Q4_K_M`, `deepseek-v4.1-flash-IQ2_XXS`, `glm-5.2-744b`, `kimi-1t-moe`) so `emoe-format/src/gguf.rs` (`Q5_K`/`Q6_K`/`IQ2_XS`/`IQ3_XXS`/`IQ4_XS` + multi-shard) and `engine/cuda/` kernels prioritize the exact mixed quant formats packed first.
> 4. **Target NVMe/DDR specs:** Exact NVMe model (Gen4 vs Gen5, controller/SLC cliff) and RAM speed (DDR4 vs DDR5) are unknown until arrival.

---

## Execution Timeline

```mermaid
flowchart LR
    T2["T-2 (Today): P0 #1-#5 + CRC32C / bench-io / bench-pcie"]
    T1["T-1: P1 #7, #9-#12 + P2 gguf multi-shard/Q6_K"]
    D0["Day-0 Arrival: BIOS + 00..04 hardened bringup"]
    CAL["Day-1 Calibration: NVMe QD/p99, PCIe H2D, real router traces"]
    RST["Human-Approved emoe-sim Reset + Ratchet Loop"]
    M2["Day-1..Day-3: emoe-kv 4 KiB tiering + sm_89 dp4a kernels"]
    T2 --> T1 --> D0 --> CAL --> RST --> M2
```

---

## MFlashKV (`arXiv:2612.09588`) Adaptation Matrix

*Provenance note:* Verified from public metadata/summaries (`arXiv:2612.09588`, *"MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving"*, MiniMax: 2-layer lookahead, 4 KiB page-aligned KV blocks, shared exact-LRU HBM pool, GPU-driven async NVMe transport reporting 1.5–1.8x throughput and 48–52% TPOT reduction vs Janus on MiniMax-M4). Full PDF body was not fetched; adaptations below target consumer RTX 4090 + 128 GB host DRAM without retraining or GeForce GDS.

| Principle | MFlashKV Concept | RTX 4090 `rtx4090-nvme-appliance` Adaptation | Target Crates / Files |
|---|---|---|---|
| **1. Global shared cross-layer cache pool minimizing worst-layer miss spikes** | Single exact-LRU HBM pool across layers/requests | Keep one global pool across layers; replace O(N)/O(KxN) scans with O(1) intrusive exact-LRU/SLRU lists; add `layer_hits[L]`, `layer_misses[L]`, `worst_layer_miss_rate`, `p99_layer_stall_us`; apply soft eviction bias shielding spiking layers; gate speculative `K` on `max_L(miss_L)` instead of mean hit rate | `emoe-cache`, `emoe-speculative` |
| **2. Strict split issue / finish non-polling async I/O** | Async NVMe submit/complete bypassing per-I/O CPU spin | Split `IoBackend` into `queue_read()` -> batched `flush_submit()` (1 `io_uring_enter` per wave) -> `finish_ready()` / `wait_with_timeout()` (`IORING_ENTER_EXT_ARG`); wire `IORING_REGISTER_BUFFERS` (`READ_FIXED`) + `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`) + `cudaHostRegister`; pair with partitioned CUDA sync-only events (`cudaEventDisableTiming`), `cudaStreamWaitEvent`, `cudaEventQuery` | `emoe-io`, `engine/cuda/`, `emoe-cuda-ffi` |
| **3. Prefill-warmed exact-LRU KV cache tiering (100K+)** | Cold/warm KV paged from SSD, hot blocks in HBM | **Day 1:** Add 100K+ `llama-swap.yaml` profile (`-ctk q8_0 -ctv q8_0`, verified prompt-cache flags). **Engine (`emoe-kv`):** Dynamically partition 24 GB VRAM + **128 GB RAM** (Tier-1 warm buffer absent in HBM-SSD-only MFlashKV) between MoE slabs and exact-LRU KV pages pre-warmed from prefill selections; keep KV indices resident in VRAM | `llama-swap.yaml`, new `emoe-kv` crate |
| **4. 4 KiB page-aligned layout** | 16-token KV chunk = 1 x 4 KiB SSD read | `.emoe` already aligns slabs to 4096 B; introduce 4096 B-aligned `.ekv` KV-page store (zero `O_DIRECT` read amplification); consider SoA 16-byte-aligned Q4_0/Q8_0 repacking for coalesced `uint4`/`__dp4a` reads on `sm_89` | `emoe-format`, `emoe-kv`, `engine/cuda/` |

---

## Full Repository Audit & Prioritized Roadmap (P0 -> P3)

### P0 — Day-1 Blockers, Anti-Lockout & Correctness (T-2 -> T-1)

1. **Tailscale + `nftables` anti-lockout** ([nftables.conf](../appliance/config/nftables.conf), [04-tailscale-systemd.sh](../appliance/scripts/04-tailscale-systemd.sh#L135-L167)):
   - Remove `flush ruleset` (keep rules scoped inside `table inet emoe_filter` so Tailscale chains survive).
   - Allow DHCPv6 (`udp sport 547 udp dport 546`), ICMPv6 PMTUD (`packet-too-big`, `destination-unreachable`, `time-exceeded`), and LAN ICMPv6 ND/RA (`nd-neighbor-solicit`, `nd-neighbor-advert`, `nd-router-advert` not restricted to `tailscale0`).
   - Add optional `--allow-lan-ssh <cidr>`; assert `tailscale status` reports `Running` before enabling firewall; run `systemctl reload-or-restart nftables.service` (not `enable --now`, which skips reload when active) under a `systemd-run --on-active=120` auto-rollback guard.
2. **Storage & RAID0 safety** ([02-storage-io.sh](../appliance/scripts/02-storage-io.sh#L120-L196)):
   - Fix `mdadm --detail --scan > /etc/mdadm.conf` -> append deduplicated (`>>`), align `--chunk` and `mkfs.xfs -d su=...,sw=...` with [RUNBOOK.md](RUNBOOK.md) (`512K` recommended).
   - Replace `ext4` `data=writeback` with `data=ordered`.
   - Verify target/RAID devices are unmounted and non-boot via `findmnt`/`lsblk` before `mdadm --create` or `mkfs.*`.
   - In `configure_btrfs_nocow`, stop running `chattr +C` when `fs_type` is empty; check `btrfs property get /models compression` and `lsattr` on existing files.
   - Default `vm.nr_hugepages = 0` until `MAP_HUGETLB` staging is wired (opt-in via `--hugepages 2048`).
3. **Arch Linux CUDA `-lcudart` link failure, build pinning & service permissions** ([build.rs](../engine/crates/emoe-cuda-ffi/build.rs#L28-L31), [03-engines.sh](../appliance/scripts/03-engines.sh), [04-tailscale-systemd.sh](../appliance/scripts/04-tailscale-systemd.sh#L98-L111), [llama-swap.service](../appliance/systemd/llama-swap.service), [emoe-benchmark.service](../appliance/systemd/emoe-benchmark.service)):
   - Add `CUDA_PATH`, `CUDA_HOME`, `/opt/cuda/lib64`, and `/usr/local/cuda/lib64` search paths in [build.rs](../engine/crates/emoe-cuda-ffi/build.rs).
   - Prepend `/opt/cuda/bin` and invoking user `$HOME/.cargo/bin` (handling `SUDO_USER`) in [03-engines.sh](../appliance/scripts/03-engines.sh) / [00-preflight.sh](../appliance/scripts/00-preflight.sh); export `CUDA_PATH`/`CUDACXX`/`CMAKE_CUDA_COMPILER`.
   - Support raw commit SHAs (`git init && git fetch --depth 1 origin "$ref" && git checkout FETCH_HEAD`); replace `ln -sf ... 2>/dev/null || true` and hardcoded `"planned_or_built"` with verified `built`/`failed`/`skipped` status.
   - Fix ownership & permissions for `User=emoe`: `chown`/`chgrp emoe` on `/models`, `/var/lib/emoe-appliance/benchmarks`, `/var/lib/emoe-appliance/cuda-cache`, and `/etc/emoe/models.env` (`0640 root:emoe`); set `CUDA_CACHE_PATH=/var/lib/emoe-appliance/cuda-cache` in [llama-swap.service](../appliance/systemd/llama-swap.service); add `SupplementaryGroups=video render` and `--emoe-bin` (plus `EMOE_BIN` env fallback in [__main__.py](../appliance/bench/__main__.py)) in [emoe-benchmark.service](../appliance/systemd/emoe-benchmark.service); exclude `__pycache__` when copying `telemetry`/`bench`.
4. **`emoe-io` correctness & safety** ([linux_uring.rs](../engine/crates/emoe-io/src/linux_uring.rs#L285-L327), [staging.rs](../engine/crates/emoe-io/src/staging.rs#L96-L227), [linux_direct.rs](../engine/crates/emoe-io/src/linux_direct.rs#L248), [posix.rs](../engine/crates/emoe-io/src/posix.rs#L156), [emoe-cli/src/lib.rs](../engine/crates/emoe-cli/src/lib.rs#L494-L522)):
   - Fix `queue_depth` double-counting (`linux_direct.rs:248`, `posix.rs:156`).
   - In `linux_uring.rs`: fail or re-issue on short read (`(cqe.res as usize) < meta.req.read_len`, which currently returns `Ok(())` when `verify_crc32c` is `None`); check `cq_off.overflow` and verify `IORING_SETUP_CQSIZE`; implement `IORING_ENTER_EXT_ARG` timeout in `wait_one`; add `O_DIRECT` `EINVAL` probe read; move CRC32C calculation outside mutex.
   - In `staging.rs`: release mutex after `ReadyForH2D -> UploadingH2D` before calling closure `f(&[u8])` (currently held across DMA submission); size `default_64mib` so slot size never drops below max slab bytes.
   - In `emoe-cli/src/lib.rs`: remove `.clamp(2, 16)` on `slot_count`, surface `submit_read` errors instead of breaking to a 2s timeout, add `--pin` / `--no-direct`, unify `MiB/s` vs `MB/s` units.
5. **Pin thrashing & prefetch bookkeeping** (`emoe-cache`, `emoe-prefetch`, `emoe-sim`):
   - Move `decay_interval` to per-token scale (e.g., 64–256 tokens) and separate `pin_min_hits` / `unpin_threshold` hysteresis (targeting >10x drop in `pin_promotions`/`pin_evictions`).
   - Stop `prefetch_nvme_to_ram` from promoting speculative RAM hits to `Protected` ([tiered.rs](../engine/crates/emoe-cache/src/tiered.rs#L449-L459)); split demand vs prefetch NVMe read accounting.
   - Prune tiny decayed entries in `predictor.rs:41-52`, fix `seed_priors` `(*tot).max(10.0)` clobbering smaller live counts, and expire stale inflight entries on skipped/rolled-back layers.
6. **Day-1 silicon calibration & real router-trace capture**:
   - Extend `emoe bench-io` with p50/p95/p99/p99.9 histograms from `elapsed_ns`, random/Zipf/4 KiB read modes, QD sweep (`16, 32, 64, 128, 256`), and `pin=true`.
   - Accelerate [checksum.rs](../engine/crates/emoe-format/src/checksum.rs#L48-L55) CRC32C (runtime-dispatched SSE4.2 `_mm_crc32_u64` / ARMv8 `__crc32cd` or slicing-by-8) — byte-at-a-time loop caps at ~400–600 MB/s (>10x slower than Gen4 NVMe) and invalidates `--verify-crc` NVMe benchmarks.
   - Add `emoe bench-pcie` (64 KiB–64 MiB: pageable vs `mlock` vs `cudaHostAlloc` vs `cudaHostRegister` with timing events).
   - Add a Day-1 router-trace capture script logging `(token, layer, expert_ids)` from real `llama.cpp`/`Xolotl`/`colibri` prompts and `--trace <path>` ingestion in `emoe-sim`.
   - Expand [00-preflight.sh](../appliance/scripts/00-preflight.sh) checks: `pcie.link.gen.max`/`width.max`, `kernel.io_uring_disabled`, `ulimit -l`, btrfs compression/CoW, `/opt/cuda/bin/nvcc`, `/opt/cuda/lib64`, `CUDA_PATH`.

### P1 — High-Impact Performance, MFlashKV Core & Dual-Mode Serving (T-1 -> Day-1)

7. **Dual-mode `llama-swap.yaml` + `models.env` wiring + 100K+ KV profile**: Template budgets from `/etc/emoe/models.env`; cleanly separate fast VRAM-resident daily driver (`open-jet` / `qwen4-35b-a3b` + `qwen4-35b-a3b-128k` with `-ctk q8_0 -ctv q8_0`) vs 3-tier NVMe MoE streaming (`xolotl`/`colibri`/`llama.cpp -lm dio`); tighten [launch-backend.sh](../appliance/scripts/launch-backend.sh#L172) regex (`(-lm|--load-mode).*(dio|direct)|--load-mode` passed without `dio`) and add flag probes for `colibri`/`open-jet`/`xolotl`.
8. **Split `submit`/`finish` batched `io_uring` + fixed buffers/files** (`emoe-io`): Wave-batched single `io_uring_enter`, `IORING_REGISTER_BUFFERS` (`READ_FIXED`), `IORING_REGISTER_FILES` (`IOSQE_FIXED_FILE`), fixed slot array instead of `HashMap`, Day-1 `SQPOLL` A/B benchmark, wire `MAP_HUGETLB` or keep `vm.nr_hugepages=0`.
9. **CUDA `sm_89` async transport & double-buffering** ([emoe_cuda.cu](../engine/cuda/src/emoe_cuda.cu), `emoe-cuda-ffi`):
   - Add `cudaSetDevice(ctx->device_id)` to `memcpy_h2d_async`, `memcpy_d2h_async`, `record_event`, `event_elapsed_ms`, and `stream_sync`.
   - **Partition event slots** (timing vs `cudaEventDisableTiming` sync-only) — do **not** apply `cudaEventDisableTiming` globally or `emoe_cuda_event_elapsed_ms` breaks with `cudaErrorInvalidResourceHandle`.
   - Add `emoe_cuda_stream_wait_event`, `emoe_cuda_event_query`, `emoe_cuda_host_register` (tracking alloc vs register in `emoe_cuda_free_pinned`).
   - Bind fused single-kernel `emoe_cuda_moe_dispatch_batch`; double-buffer pinned `StagingRing` slots across streams 1–2 overlapped with stream 0 compute.
   - Remove hardcoded `compute_major == 8 && compute_minor == 9` test assertions (warn or parameterize instead).
10. **O(1) exact-LRU + worst-layer miss protection** (`emoe-cache`): Intrusive doubly-linked LRU/SLRU lists replacing O(N) victim scans and O(KxN) `demote_ram_protected_if_over` ([tiered.rs](../engine/crates/emoe-cache/src/tiered.rs#L140-L155)); per-layer `layer_hits[L]`/`layer_misses[L]`/`worst_layer_miss_rate`/`p99_layer_stall_us`; soft eviction bias shielding spiking layers; avoid locking global mutex per `SlotGuard::drop`.
11. **Multi-layer lookahead `W = 2..3` + calibrated accuracy circuit breaker** (`emoe-prefetch`): Extend lookahead `L -> L+1, L+2` to hide Gen4 NVMe tail latency > RTX 4090 layer compute; lazy per-layer decay; enable circuit breaker **only after** `emoe-sim` queue pressure fix (#14).
12. **Telemetry, observability & thermal safety**: Background cached sampler thread for `nvidia-smi` + `dmon` (eliminating ~1 s blocking `/metrics` scrapes); expand `ALLOWED_INGEST_FIELDS` with worst-layer miss, KV-tier, NVMe latency quantiles, prefetch stats, queue depth, `speculative_avg_k`; verify `dmon` MB/s vs MiB/s units on target driver; add `"stream_options": {"include_usage": True}` in [adapters.py](../appliance/bench/adapters.py#L172); ship real `emoe-thermal-watchdog.service`/`.timer` replacing static `thermal-watchdog.txt`; run `mkinitcpio -P` when `nouveau` blacklist changes.

### P2 — Deeper Architecture & Post-Silicon Ratchet Upgrades (Day-1 -> Day-3)

13. **Prefill-warmed 4 KiB KV page tiering (`emoe-kv`)**: 4096 B-aligned `.ekv` KV-page store (16-token FP8/Q8_0 blocks = 1 x 4 KiB `O_DIRECT` read) dynamically sharing 24 GB VRAM + 128 GB RAM with MoE slabs under exact-LRU pre-warmed by prefill selections.
14. **Fix `emoe-sim` physics & human-approved ratchet baseline reset** (`emoe-sim`, [gpu.rs](../engine/crates/emoe-io/src/gpu.rs), `emoe-speculative`, [program.md](../program.md), [checks.sh](../checks.sh)): Remove bogus token-0 `0.85`/`0.72` discount (`ttft_ms = 139.502936` identical across all 3 workloads) & unconditional `mark_inflight_ready(true)`; serialize `SimulatedGpuTransfer` on the PCIe link; enforce PCIe Gen4 H2D ceiling; include prefetch reads in `nvme_queue_pressure` ([simulator.rs](../engine/crates/emoe-sim/src/simulator.rs#L244)); remove `dummy_slab_slice = [0u8; 64]`; add `L31 -> L0` transition; model `max(compute, io)` + `max_L(miss_L)` tail stall; wire `LinuxIoUringBackend` on Linux; unify `MB/s` (`1e6`) vs `MiB/s` (`1024^2`) across `simulator.rs`, `emoe-cli`, and [runner.py](../appliance/bench/runner.py#L135); explicitly classify `engine/cuda/**` and `emoe-cuda-ffi/**` in [program.md](../program.md)/[checks.sh](../checks.sh).
15. **`.emoe` & GGUF real-model readiness** ([gguf.rs](../engine/crates/emoe-format/src/gguf.rs#L60-L74), [L300-L345](../engine/crates/emoe-format/src/gguf.rs#L300-L345)): Add **multi-shard GGUF** support, `Q5_K` (13), `Q6_K` (14), `IQ2_XS` (17), `IQ3_XXS` (18), `IQ4_XS` (23) mappings, per-tensor quant handling (stop assuming `tensors[0].quant_type()`), `total_bytes % n_exp == 0` check, dense/shared/attention tensor section (or sidecar spec), `slab_table_crc32c`, trailer router stats (eliminating `shift_region_forward`), reusable 4 KiB zero pad buffer ([writer.rs](../engine/crates/emoe-format/src/writer.rs#L116)).
16. **`sm_89` MoE kernel optimization** ([emoe_cuda.cu](../engine/cuda/src/emoe_cuda.cu#L67-L116)): Eliminate 4-/16-byte odd-block misalignment (18 B / 34 B structs are `2 mod 4`) and per-lane full-struct copies (`const emoe_q*_block_t blk = row_ptr[b]`, 18x–34x register/L1 inflation); add `__dp4a` + `uint4` loads + shared-memory `x` caching; add `Q4_K`/`Q6_K`/`IQ2_XXS` kernels.

### P3 — Optional / Post-Day-1

17. Dual-NVMe `mdadm` RAID0 (~14 GB/s) when adding a second Gen4/Gen5 SSD.
18. Standalone `emoe` OpenAI-compatible HTTP server mode.
19. Multi-file `IORING_REGISTER_FILES` across sharded GGUF + KV files.

---

## T-2 -> Day-0 / Day-1 Execution Checklist & Verification Plan

### Automated Host Checks (T-2 -> T-1, macOS)
```bash
cargo test --manifest-path engine/Cargo.toml --workspace --quiet
EMOE_CUDA_BUILD_DIR="$PWD/engine/cuda/build" cargo test --manifest-path engine/Cargo.toml -p emoe-cuda-ffi --features cuda-ref --quiet
ctest --test-dir engine/cuda/build --output-on-failure
pytest -q appliance/tests
bash -n appliance/install.sh appliance/lib/*.sh appliance/scripts/*.sh docs/demo.sh
```

### Day-0 / Day-1 Live Hardware Bringup (RTX 4090 Omarchy Arch Host)
1. **BIOS check:** Above 4G Decoding ON, Resizable BAR ON, PCIe Gen4 x16, CPU-attached M.2 NVMe.
2. **Preflight & GPU:** Run hardened [00-preflight.sh](../appliance/scripts/00-preflight.sh) and [01-headless-gpu.sh](../appliance/scripts/01-headless-gpu.sh); confirm `emoe-thermal-watchdog.timer` active and `mkinitcpio -P` completed if `nouveau` blacklist changed.
3. **Storage:** Run [02-storage-io.sh](../appliance/scripts/02-storage-io.sh); check `lsattr -d /models`, `btrfs property get /models compression`, `sysctl vm.nr_hugepages kernel.io_uring_disabled`.
4. **Engines & CUDA:** Run [03-engines.sh](../appliance/scripts/03-engines.sh); inspect `/opt/emoe/manifest.json` (`built`/`failed`/`skipped`), run `ctest` (`test_cuda_gpu`), `cargo test --features cuda`, and verify `ldd` resolves `/opt/cuda/lib64`.
5. **Firewall & Services:** Run [04-tailscale-systemd.sh](../appliance/scripts/04-tailscale-systemd.sh) (with `--allow-lan-ssh <cidr>` if desired), verify Tailscale/LAN connectivity, **disarm** `emoe-nft-rollback.timer`, check `nft list ruleset` and `ss -tulpn`, verify `emoe` user ownership with zero `EACCES` errors across `/var/lib/emoe-appliance/benchmarks`, `/var/lib/emoe-appliance/cuda-cache`, and `/models`.
6. **Silicon Calibration:** Run `emoe bench-io` (QD `16, 32, 64, 128, 256`, `--pin`, `--verify-crc`), `emoe bench-pcie` (64 KiB–64 MiB), `tools/calibrate_silicon.py`, `llama-swap` dual-mode smoke test (VRAM-resident daily driver + 100K+ `-ctk q8_0 -ctv q8_0` + 3-tier MoE streaming), and real router-trace capture (`tools/capture_router_trace.py`) before resetting `emoe-sim` baseline and running [bench_ratchet.py](../tools/bench_ratchet.py).

---

## Remaining T-2 Days Readiness Gaps (Cannot Verify Until Hardware Arrival)

- Full MFlashKV PDF body (`arXiv:2612.09588`) internal eviction equation / worst-layer stall formulation / split-I/O API details (only public summary/abstract retrieved).
- Upstream CLI flag drift & build layouts for `open-jet`, `colibri`, `xolotl`, and `llama.cpp` (`--moe-cache-fit` with `-ngl 99`, `-lm dio`, `--direct-io`, `--lookahead-prefetch`, `--ram-budget-gb`, `--vram-budget-gb`, `--cuda-arch`, `/health`).
- Linux/`sm_89`-only paths untestable on macOS M5 Max: `LinuxIoUringBackend`, `LinuxDirectIoBackend`, `nvcc -arch=sm_89`, `test_cuda_gpu`, `nft -c -f /etc/nftables.conf`, `emoe-telemetry.service` sandbox compatibility with `nvidia-smi dmon`, and `dmon` MB/s vs MiB/s units.
- Target hardware unknowns: NVMe SSD controller/SLC cache cliff/random 4 KiB IOPS/Gen4 vs Gen5/M.2 slot topology, DDR4 vs DDR5 bandwidth, Omarchy default btrfs mount options (`compress=zstd`?).
- Exact tensor names and mixed-quant schemas inside the chosen Day-1 Hugging Face GGUF shards.
- Whether `git fetch --depth 1 origin <sha>` works on every external engine git host (works on GitHub for reachable SHAs; may vary elsewhere).
