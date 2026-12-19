# RTX 4090 + 128 GB RAM + 2 TB NVMe Frontier MoE Inference Appliance & Custom Engine

## Target Hardware & OS
- **GPU:** NVIDIA GeForce RTX 4090 (24 GB VRAM, Ada Lovelace `sm_89`, ~1,008 GB/s VRAM bandwidth, PCIe 4.0 x16 ~25 GB/s)
- **Host RAM:** 128 GB DDR4/DDR5 (~50-90 GB/s)
- **Storage:** 2 TB NVMe SSD (~7-14 GB/s sequential / direct reads; optional dual-NVMe RAID0/striping support)
- **OS:** Omarchy (Arch Linux) dedicated headless inference appliance
- **Access:** Private HTTPS over Tailscale (`tailscale serve` + MagicDNS, zero public ports open)
- **Dev/Test Machine:** Apple M5 Max MacBook Pro (macOS) — all unit tests, Python/Rust/C++ host logic tests, shellcheck/syntax checks, and CPU/POSIX fallback paths MUST build and pass locally on macOS, while Linux-only features (`io_uring`, `O_DIRECT`, CUDA `sm_89`, `systemd`) are cleanly abstracted with compile-time/runtime backends and Linux build scripts.

## Repository Structure (Single Monorepo)

### Part 1: Deployable Omarchy Appliance (`appliance/`)
1. **Bare-Metal Provisioning & OS Tuning (`appliance/scripts/`):**
   - Idempotent, modular Arch/Omarchy setup scripts with `--dry-run` support:
     - `00-preflight.sh`: verifies Arch/Omarchy, RTX 4090 presence, RAM, NVMe, and Tailscale.
     - `01-headless-gpu.sh`: switches to headless `multi-user.target` (keeps Hyprland/compositor completely off the 4090 so 100% of 24 GB VRAM is free), enables `nvidia-persistenced`, configures power/clock locking & fan/thermal safety for 4090.
     - `02-storage-io.sh`: configures dedicated `XFS` or `ext4` (`noatime`) model partition OR disables btrfs CoW (`chattr +C /models`) if on Omarchy's default btrfs, sets NVMe I/O scheduler to `none` via udev rule, raises `io_uring` and `memlock` limits (`/etc/security/limits.d/`), configures `sysctl` tuning, `performance` CPU governor, and hugepages for pinned host staging buffers.
     - `03-engines.sh`: builds/installs inference backends for `sm_89`:
       - Stock `llama.cpp` with built-in MoE cache (`--moe-cache-fit`, `-lm dio`)
       - `Xolotl` (patched `llama.cpp` / Strata-derived 3-tier MoE engine)
       - `colibri` (3-tier VRAM/RAM/NVMe engine with `O_DIRECT` + lookahead prefetch)
       - `open-jet` / Qwen3.8-27B CUDA megakernel build helper targeting `sm_89` (24 GB VRAM-resident daily driver)
       - `llama-swap` for on-demand hot model switching
     - `04-tailscale-systemd.sh`: installs `systemd` unit files, configures `tailscale serve` private HTTPS over MagicDNS (no public ports, firewall hardening), and enables the telemetry daemon.
   - Top-level `appliance/install.sh` orchestrator.
2. **Model Switching & Orchestration (`appliance/config/`, `appliance/systemd/`):**
   - `llama-swap` YAML config switching cleanly between:
     - Fast VRAM-resident daily driver: Qwen3.8-27B CUDA megakernel (`sm_89`) or Qwen4-35B-A3B
     - Frontier 3-tier MoE models: DeepSeek-V4.1-Flash (552B, 16B active), GLM-5.2/5.3, Kimi-class ~1T MoE via Xolotl, colibri, and stock `llama.cpp --moe-cache-fit -lm dio`
   - `systemd` unit files with `LimitMEMLOCK=infinity`, `CPUSchedulingPolicy`, restart policies, and clean GPU memory teardown on swap.
3. **Telemetry & Health Service (`appliance/telemetry/`):**
   - Lightweight Python/FastAPI or stdlib HTTP service exposing `/health`, `/metrics` (Prometheus-compatible + JSON), tracking:
     - Active model & backend
     - Decode/prefill tok/s and TTFT
     - 3-tier VRAM/RAM/NVMe cache hit rates & NVMe read throughput
     - RTX 4090 VRAM usage, temperature, power draw, PCIe throughput (via `nvidia-smi` with mock/stub fallback for macOS tests)
4. **Automated Benchmark Harness (`appliance/bench/`):**
   - CLI harness comparing tok/s, TTFT, cache hit rates, and NVMe throughput across `llama.cpp`, `Xolotl`, `colibri`, megakernel, and our custom engine prototype, outputting Markdown + JSON reports.

### Part 2: Custom Tiered MoE Engine Prototype (`engine/`)
Build a clean, high-performance prototype (Rust or C++20 — pick the cleanest language that compiles natively on this macOS M5 with zero broken deps AND includes Linux `io_uring` + CUDA `sm_89` kernel/transfer backends):
1. **Expert-Major NVMe Storage Format & Packer CLI (`engine/packer` / `engine/storage`):**
   - Binary format (`.emoe`) storing header metadata (model config, layer count, expert count, quantization metadata, slab table) followed by 4096-byte aligned contiguous expert slabs for single-read `O_DIRECT` fetches.
   - Packer CLI tool that packs synthetic or GGUF-like tensors into `.emoe` format and verifies integrity/alignment with checksums.
2. **Async I/O & Staging Layer (`engine/io`):**
   - Backend trait/interface with:
     - Linux `O_DIRECT` + `io_uring` deep-queue async reader (feature-gated / `#[cfg(target_os = "linux")]` or `#ifdef __linux__`)
     - Portable POSIX `pread` / thread-pool async reader fallback (so full integration tests run on macOS M5)
   - Pinned double-buffered host staging ring (64 MiB default, configurable) with overlapped async H2D upload abstraction (`cudaMemcpyAsync` on dedicated CUDA streams on Linux/CUDA, simulated timed async transfer on CPU/macOS).
3. **Adaptive 3-Tier Expert Cache (`engine/cache`):**
   - Tier 0: Hot experts in 24 GB VRAM (LRU + frequency/recency hybrid pinning for consistently hot experts)
   - Tier 1: Warm experts in 128 GB RAM
   - Tier 2: Cold experts on 2 TB NVMe (`.emoe` slabs)
   - Full hit/miss/promotion/eviction accounting and zero-copy/pinned buffer lifecycle.
4. **Next-Layer Routing Lookahead Prefetcher (`engine/prefetch`):**
   - Predicts layer `L+1` active experts from layer `L` router activations / transition statistics (inspired by colibri's ~71.6% predictability) and issues async NVMe->RAM and RAM->VRAM prefetches overlapped with current layer compute.
5. **Cache-Aware Speculative Decoding Prototype (`engine/speculative`):**
   - Dynamically gates speculative draft length `K` (including falling back to `K=0` / standard decode) based on predicted expert cache hit rate and cold-miss latency cost, preventing the naive MTP ~32% slowdown when cold experts miss to NVMe.
6. **CUDA `sm_89` Backend & Build Scripts (`engine/cuda/`):**
   - Real CUDA C++ (`.cu` / `.cuh`) pinned-memory staging + async stream transfer + quantized MoE expert GEMV/dispatch kernel scaffold targeting `-arch=sm_89` with CMake/Makefile build scripts for the Linux 4090 box.
7. **End-to-End Simulator & Verification Suite:**
   - CLI runner that packs a synthetic MoE model, runs multi-layer token decode through the 3-tier cache + lookahead prefetcher + cache-aware speculative decoder, and prints a full telemetry report (tok/s model, tier hit rates, prefetch accuracy, speculative speedup vs naive MTP).

## Quality Bar & Verification
- Every component must have real unit & integration tests that **actually execute and pass** on this macOS M5 machine.
- All bash scripts in `appliance/` must pass `bash -n` (and `shellcheck` if installed).
- Root `README.md` must give clear day-one Omarchy deployment steps, architecture diagram, Tailscale access instructions, and benchmark/engine usage.
- Clean git history committed and pushed to `origin main` (`zd87pl/rtx4090-nvme-appliance`).
