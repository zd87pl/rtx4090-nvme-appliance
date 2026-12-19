# Implementation Plan: RTX 4090 + 128 GB RAM + 2 TB NVMe Frontier MoE Inference Appliance & Custom Engine

## 1. Goal Description

Build a single monorepo (`zd87pl/rtx4090-nvme-appliance`) delivering two tightly integrated deliverables specified in [GOAL.md](file:///Users/0x7d0/code/rtx4090-nvme-appliance/GOAL.md):

1. **Part 1 — Deployable Omarchy (Arch Linux) Appliance (`appliance/`):** Idempotent, `--dry-run`-capable bare-metal provisioning scripts, `systemd` units, `llama-swap` hot model switching across daily-driver VRAM-resident and frontier 3-tier MoE engines, private HTTPS via `tailscale serve` (zero public ports), a lightweight telemetry/health daemon (`/health`, `/metrics`), and an automated benchmark harness comparing backends.
2. **Part 2 — Custom Tiered MoE Engine Prototype (`engine/`):** A clean, high-performance prototype implementing an expert-major 4096-byte-aligned `.emoe` binary format + packer/verifier CLI, async `O_DIRECT`/`io_uring` + POSIX `pread` I/O layer with a pinned double-buffered host staging ring, adaptive 3-tier VRAM/RAM/NVMe expert cache with hybrid frequency/recency pinning, next-layer routing lookahead prefetcher, cache-aware speculative decoding gate, a CUDA `sm_89` backend (with a C11 CPU reference library tested locally via CMake/CTest), and an end-to-end simulator & CLI telemetry report.

Every host-side component, unit/integration test, config validator, and dry-run path **must build and pass locally on the Apple M5 Max dev machine (macOS 26.7.1, 128 GB RAM, 18 cores, `arm64`)**, while Linux/NVIDIA features (`io_uring`, `O_DIRECT`, CUDA `sm_89`, `systemd`, `nvidia-smi`, `tailscale`) are cleanly abstracted behind compile-time/runtime backends and verified through ABI/layout/mock tests locally and Linux build scripts on target hardware.

---

## 2. Host Toolchain Audit & Language Decisions

### 2.1 Measured M5 Max Dev Environment

| Category | Tool / Package | Status | Version / Details |
|---|---|---|---|
| Hardware | Apple M5 Max (`arm64`) | Present | 18 cores, 128 GB RAM (`137,438,953,472` bytes), macOS 26.7.1 |
| Rust | `cargo`, `rustc`, `rustup` | Present | `1.94.1` (`clippy`, `rustfmt`, `rust-analyzer`, target `aarch64-apple-darwin`) |
| C / C++ | `clang`, `clang++`, `cmake`, `ctest`, `make` | Present | Apple Clang `21.0.0`, CMake `4.3.2`, CTest `4.3.2`, GNU Make `3.81` |
| C / C++ extras | `ninja`, `nvcc`, `clang-format`, `clang-tidy`, `pkg-config` | **Absent** | No CUDA compiler on macOS; no Ninja or C++ linters |
| Python | `python3`, `uv`, `pytest`, `ruff`, `mypy` | Present | Python `3.14.6`, `uv 0.13.5`, `pytest 9.0.2`, `ruff 0.15.9`, `mypy 1.20.1` |
| Python libs | `PyYAML`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `numpy` | Present | `yaml 6.0.3`, `fastapi 0.135.3`, `uvicorn 0.44.0`, `numpy 2.4.4` (`prometheus_client` absent) |
| Shell / CLI | `bash`, `jq`, `git`, `docker` | Present | GNU Bash `5.3.20`, `jq 1.7.1`, `git 2.54.0`, Docker `29.7.2` |
| Shell / YAML lint | `shellcheck`, `shfmt`, `yamllint`, `yq` | **Absent** | Validation falls back to `bash -n`, structural checks, and Python `yaml.safe_load` |
| Other languages | `go`, `zig`, `node`/`npm`/`bun` | Mixed | `go`/`zig` absent; Node `22.22.2` / Bun `1.3.11` present (not needed here) |

### 2.2 Language Choice for `engine/`

> [!IMPORTANT]
> **Decision: Rust `1.94` (Edition 2021, zero external crates for the default workspace) + C11/CUDA `sm_89` backend (`engine/cuda/`) built via CMake.**

| Criterion | Rust (`cargo` 1.94.1) — **Chosen** | C++20 (`clang++` 21 + CMake 4.3) |
|---|---|---|
| Local M5 DX & tooling | Built-in `cargo test`, `clippy`, `rustfmt`, `rust-analyzer`, unified workspace | No `ninja`, `clang-format`, `clang-tidy`, `gtest`, or `catch2` installed |
| Offline / zero-dep build | 100% `std` core builds in ~1–2 s with **zero** crates.io fetches or version drift | Possible, but requires hand-rolled test harness, CLI parser, and UB/leak tracking |
| Concurrency & memory safety | Ownership + `Send`/`Sync` guard double-buffered staging ring, async worker pool, and cache slot lifetimes (`SlotGuard`) | Manual lifetime and data-race risk across ring buffers and eviction threads |
| Linux `O_DIRECT` + `io_uring` | Clean `IoBackend` trait: `#[cfg(target_os = "linux")]` `O_DIRECT`+`pread` and direct zero-dep `io_uring` syscall ring backend (ABI layout verified on macOS too!) | Requires `#ifdef __linux__` + optional `liburing` package |
| CUDA `sm_89` interop | Crisp `extern "C"` ABI (`engine/cuda/include/emoe_cuda.h`) compiled as `libemoe_cuda.a` via `nvcc -arch=sm_89` on Linux, paired with `libemoe_cuda_cpu_ref.a` compiled & verified locally via CMake/CTest on macOS | Simpler direct `nvcc` call site, but still needs `#ifdef` CPU stub on macOS |
| Edition portability | Edition `2021` compiles on both modern Arch/Omarchy and macOS (`rustc 1.94.1`) with no instability | GNU Make 3.81 on macOS requires careful CMake compatibility |

**Why zero external crates in default builds?**
1. Reproducible offline compilation on both macOS M5 and air-gapped/fresh Arch boxes.
2. Small, auditable implementations of CRC32C, SHA-256, 4096-byte aligned buffers, bounded queues, CLI parsing, JSON serialization, and the Linux `io_uring` UAPI structs.
3. Optional Cargo features (`cuda`, `cuda-ref`) isolate native static-library linking strictly to Linux/CMake opt-in builds without slowing or breaking `cargo test --workspace`.

### 2.3 Language Choice for `appliance/telemetry/` and `appliance/bench/`

- **Python 3 stdlib** (`http.server.ThreadingHTTPServer`, `json`, `subprocess`, `threading`, `dataclasses`, `urllib.request`, `argparse`, `statistics`).
- Rationale: Zero `pip install`/virtualenv setup required inside Omarchy `systemd` services (`prometheus_client` is not even installed locally), while staying strictly typed and tested locally with `pytest`, `ruff`, and `mypy`.

---

## 3. User Review Required & Open Questions

> [!IMPORTANT]
> **Key Design Decisions (defaults assumed unless you request changes before execution):**
> 1. **`engine/` language:** Rust (Edition 2021, zero external crates in default build) + C11/CUDA `sm_89` backend (`engine/cuda/`).
> 2. **Storage setup default (`02-storage-io.sh`):** Default to non-destructive `--storage-mode btrfs-nocow` (`chattr +C /models`, matching Omarchy's default btrfs). Formatting a dedicated `XFS`/`ext4` partition or dual-NVMe `mdadm` RAID0 requires explicit `--storage-mode dedicated-fs --device ... --confirm-format` and is **never** executed in `--dry-run`.
> 3. **Telemetry daemon runtime:** Python 3 stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1:9108` (exposed only via `tailscale serve`).
> 4. **Upstream engine flag safety:** Upstream repositories (`ggml-org/llama.cpp`, `Indras-Mirror/Xolotl`, `JustVugg/colibri`, `L-Forster/open-jet`, `mostlygeek/llama-swap`) evolve quickly. In `llama.cpp`, `--moe-cache-fit` (PR #34318) and `-lm dio` / `LLAMA_MOE_CACHE_DIRECT_IO=1` exist today, and our `launch-backend.sh` wrapper probes `--help` at runtime so flag drift fails loudly with clear diagnostics rather than silently misconfiguring direct I/O.
> 5. **Linux/CUDA verification boundary:** On macOS M5, `emoe_cuda.cu` cannot be compiled (no `nvcc`), and `io_uring`/`O_DIRECT`/`systemd`/`nvidia-smi` syscalls cannot run live. We mitigate this via: (a) `emoe_cuda_cpu_ref.c` tested with CMake/CTest against exact `emoe_cuda.h` ABI & FP64 reference math, (b) cross-platform Rust unit tests validating Linux `io_uring` SQE/CQE struct sizes/offsets, (c) `nvidia-smi` fixture tests + `MockGpuProbe`, and (d) `--dry-run` smoke tests of every provisioning script.

> [!NOTE]
> **Optional Clarifications (non-blocking — defaults are safe):**
> - Do you want `appliance/scripts/01-headless-gpu.sh` to default the RTX 4090 power cap to **350 W** (quiet/efficient, ~97% perf) or **450 W** (stock TDP)? Default planned: `450 W` configurable via `--power-limit <watts>`.
> - Should `04-tailscale-systemd.sh` expose telemetry on a separate Tailscale HTTPS port (`:9443`) or via a path mount (`/telemetry`) under the primary `:443` host? Default planned: `:443` → `llama-swap` (`127.0.0.1:8080`) and `:9443` → `emoe-telemetry` (`127.0.0.1:9108`) to avoid rewriting OpenAI API path prefixes.
> - Do you want `emoe_cuda_cpu_ref` tests run with `--features cuda-ref` wired to `build.rs` auto-search (`EMOE_CUDA_BUILD_DIR`), or purely separate CTest + Cargo? Default planned: standalone CTest plus optional `--features cuda-ref` / `--features cuda` env-pointed static linking in `emoe-cuda-ffi`.

---

## 4. System Architecture

```mermaid
flowchart TB
    Client["Remote Client (Tailnet Only)"] -->|"HTTPS :443 / :9443 (MagicDNS)"| TS["tailscale serve (Zero Public Ports)"]
    TS -->|":443 -> 127.0.0.1:8080"| Swap["llama-swap (Hot Model Router)"]
    TS -->|":9443 -> 127.0.0.1:9108"| Tel["emoe-telemetry (/health, /metrics)"]

    Swap -->|"exclusive GPU group"| B1["open-jet (Qwen3.8-27B sm_89 megakernel)"]
    Swap -->|"exclusive GPU group"| B2["llama.cpp (--moe-cache-fit, -lm dio)"]
    Swap -->|"exclusive GPU group"| B3["Xolotl (Strata 3-tier MoE, DeepSeek-V4.1-Flash)"]
    Swap -->|"exclusive GPU group"| B4["colibri (O_DIRECT + lookahead, GLM-5.2/5.3, Kimi ~1T)"]
    Swap -->|"exclusive GPU group"| B5["emoe CLI / Custom Engine Prototype"]

    Tel -->|"nvidia-smi / MockGpuProbe"| GPU["RTX 4090 (24 GB VRAM, sm_89, ~1008 GB/s)"]
    Tel <-->|"POST /ingest metrics"| Bench["appliance/bench Harness"]
    Bench -->|"HTTP SSE / emoe sim --json"| Swap

    subgraph Engine["Custom Tiered MoE Engine (engine/)"]
        CLI["emoe / emoe-pack / emoe-sim"] --> Sim["emoe-sim"]
        Sim --> Spec["emoe-speculative (Cache-Aware K Gate)"]
        Sim --> Pref["emoe-prefetch (L -> L+1 Transition Predictor)"]
        Sim --> Cache["emoe-cache (3-Tier LRU+LFU Hybrid + Pinning)"]
        Pref --> Cache
        Cache --> IO["emoe-io (StagingRing + IoBackend)"]
        IO --> Fmt["emoe-format (.emoe 4096B Aligned + CRC32C/SHA-256)"]
        IO --> CudaFFI["emoe-cuda-ffi (GpuTransferBackend)"]
        CudaFFI --> Cuda["engine/cuda (sm_89 .cu / C11 cpu_ref)"]
    end

    Fmt --> NVMe["Tier 2: 2 TB NVMe (~7-14 GB/s, optional RAID0)"]
    IO --> RAM["Tier 1: 128 GB RAM (~50-90 GB/s, pinned staging ring)"]
    Cuda --> GPU
```

### Data & Control Flow on a Token Decode Step (Custom Engine)

```mermaid
sequenceDiagram
    participant Sim as Decoder Loop (emoe-sim)
    participant Spec as SpeculativeGate
    participant Pred as LookaheadPrefetcher
    participant Cache as TieredCache (VRAM/RAM/NVMe)
    participant IO as StagingRing + IoBackend
    participant GPU as GpuTransferBackend (CUDA / Sim)

    Sim->>Spec: choose_draft_len(hit_rate_est, nvme_queue_depth, ewma_accept_rate)
    Spec-->>Sim: K (0..K_max; K=0 when cold misses dominate)
    loop For layer L in 0..num_layers
        Sim->>Cache: acquire_experts(L, active_experts[L])
        alt Tier 0 (VRAM hit)
            Cache-->>Sim: SlotGuard(Vram)
        else Tier 1 (RAM hit)
            Cache->>GPU: memcpy_h2d_async(staging -> vram, stream)
            Cache-->>Sim: SlotGuard(Vram) after event wait
        else Tier 2 (NVMe miss)
            Cache->>IO: submit_read(slab L,E) -> 4096B aligned StagingSlot
            IO-->>Cache: read complete (CRC optional check)
            Cache->>GPU: memcpy_h2d_async(staging -> vram, stream)
            Cache-->>Sim: SlotGuard(Vram)
        end
        Sim->>Pred: observe_layer(L, active_experts[L])
        Pred->>Cache: prefetch_async(L+1, top_predicted_experts)
        Sim->>GPU: dispatch_experts(L) [overlapped with L+1 NVMe/H2D]
        Sim->>Cache: release SlotGuards
    end
```

---

## 5. Complete Repository Directory Layout

Each top-level area maps cleanly to non-overlapping ownership boundaries for parallel implementation:

```text
rtx4090-nvme-appliance/
├── GOAL.md
├── PLAN.md
├── PROMPT.md
├── README.md                              # Architecture diagram, day-one Omarchy deploy, Tailscale, CLI usage
├── docs/
│   └── RUNBOOK.md                         # Detailed ops runbook: PCIe Gen4 checks, RAID0, recovery, troubleshooting
├── appliance/                             # [Owner: appliance-eng]
│   ├── install.sh                         # Orchestrator: 00..04 with --dry-run, --skip, --only, --storage-mode
│   ├── lib/
│   │   └── common.sh                      # Shared logging, flag parsing, run_cmd (DRY_RUN-aware), OS checks
│   ├── scripts/
│   │   ├── 00-preflight.sh                # Verify Arch/Omarchy, RTX 4090, RAM, NVMe, Tailscale, kernel
│   │   ├── 01-headless-gpu.sh             # multi-user.target, nvidia-persistenced, power/clock lock, thermals
│   │   ├── 02-storage-io.sh               # btrfs chattr +C OR XFS/ext4/RAID0, udev none, sysctl, limits, governor, hugepages
│   │   ├── 03-engines.sh                  # Build llama.cpp, Xolotl, colibri, open-jet, llama-swap, emoe (sm_89)
│   │   ├── 04-tailscale-systemd.sh        # Install units/configs, tailscale serve HTTPS, nftables, enable services
│   │   └── launch-backend.sh              # Safe wrapper: --help flag probing, VRAM drain check, env export
│   ├── config/
│   │   ├── llama-swap.yaml                # Hot model switching across daily drivers & frontier 3-tier MoEs
│   │   ├── models.env.example             # Paths, VRAM/RAM budgets, LLAMA_MOE_CACHE_DIRECT_IO, STRATA_EXPERT_KEEP
│   │   ├── 60-nvme-scheduler.rules        # udev: scheduler=none, rq_affinity=2, read_ahead_kb tuning
│   │   ├── 99-emoe-inference.conf         # sysctl: swappiness=1, io_uring_disabled=0, hugepages, max_map_count
│   │   ├── 99-emoe-limits.conf            # limits.d: memlock unlimited, nofile 1048576
│   │   └── nftables.conf                  # Firewall: loopback + tailscale0 only, zero public inbound
│   ├── systemd/
│   │   ├── rtx4090-tuning.service         # Oneshot boot tuning (persistence, power cap, CPU governor)
│   │   ├── llama-swap.service             # LimitMEMLOCK=infinity, CPUSchedulingPolicy, clean teardown
│   │   ├── emoe-telemetry.service         # Hardened loopback-only telemetry daemon (127.0.0.1:9108)
│   │   ├── emoe-benchmark.service         # Optional nightly benchmark oneshot
│   │   └── emoe-benchmark.timer           # Optional timer (disabled by default)
│   ├── telemetry/
│   │   ├── __init__.py
│   │   ├── __main__.py                    # python3 -m telemetry CLI entry point
│   │   ├── gpu_probe.py                   # GpuProbe protocol, NvidiaSmiProbe + parser, MockGpuProbe
│   │   ├── metrics.py                     # Thread-safe MetricsStore + Prometheus text & JSON renderers
│   │   └── server.py                      # ThreadingHTTPServer: /health, /metrics, /metrics.json, /ingest
│   ├── bench/
│   │   ├── __init__.py
│   │   ├── __main__.py                    # python3 -m bench CLI entry point
│   │   ├── adapters.py                    # HTTP SSE client (OpenAI-compat), emoe-sim --json adapter, mock adapter
│   │   ├── runner.py                      # Benchmark matrix execution, warmup/trials, summary statistics
│   │   └── report.py                      # Markdown + versioned JSON report renderer
│   └── tests/
│       ├── test_shell_and_configs.py      # bash -n, --dry-run, YAML schema, systemd units, nftables/udev/sysctl checks
│       ├── test_telemetry.py              # nvidia-smi parser fixtures, Prometheus format, live HTTP integration
│       └── test_bench.py                  # SSE streaming TTFT/tok-s, mock matrix, emoe-sim adapter, report rendering
└── engine/                                # [Owner: engine-eng]
    ├── Cargo.toml                         # Workspace manifest (resolver = "2", zero external default deps)
    ├── Cargo.lock                         # Generated by cargo (empty deps graph)
    ├── rustfmt.toml                       # Formatting conventions
    ├── crates/
    │   ├── emoe-format/                   # .emoe binary format, CRC32C, SHA-256, GGUF-like reader, packer, verifier
    │   │   ├── Cargo.toml
    │   │   └── src/{lib.rs,checksum.rs,header.rs,slab.rs,writer.rs,reader.rs,gguf.rs,synthetic.rs}
    │   ├── emoe-io/                       # AlignedBuf, IoBackend (Linux io_uring + O_DIRECT + POSIX pread), StagingRing
    │   │   ├── Cargo.toml
    │   │   └── src/{lib.rs,aligned.rs,backend.rs,posix.rs,linux_direct.rs,linux_uring.rs,staging.rs,gpu.rs}
    │   ├── emoe-cache/                    # 3-tier cache: VRAM (LRU+LFU pin), RAM (SLRU/LRU), NVMe backing, SlotGuard
    │   │   ├── Cargo.toml
    │   │   └── src/{lib.rs,types.rs,policy.rs,stats.rs,tiered.rs}
    │   ├── emoe-prefetch/                 # Next-layer L->L+1 routing transition predictor & async prefetcher
    │   │   ├── Cargo.toml
    │   │   └── src/{lib.rs,predictor.rs,prefetcher.rs,stats.rs}
    │   ├── emoe-speculative/              # Cache-aware speculative draft-length K gate + MTP comparison
    │   │   ├── Cargo.toml
    │   │   └── src/{lib.rs,cost_model.rs,gate.rs,compare.rs}
    │   ├── emoe-cuda-ffi/                 # Safe Rust FFI wrapper over emoe_cuda.h (stub / cuda-ref / cuda features)
    │   │   ├── Cargo.toml
    │   │   ├── build.rs
    │   │   └── src/lib.rs
    │   ├── emoe-sim/                      # End-to-end decoder simulator, routing generators, JSON/table report
    │   │   ├── Cargo.toml
    │   │   └── src/{lib.rs,config.rs,workload.rs,simulator.rs,report.rs,json.rs}
    │   └── emoe-cli/                      # Unified `emoe` CLI + thin `emoe-pack` and `emoe-sim` bin targets
    │       ├── Cargo.toml
    │       └── src/{lib.rs,args.rs,main.rs,bin/emoe_pack.rs,bin/emoe_sim.rs}
    └── cuda/                              # C11/CUDA sm_89 backend + macOS-runnable CPU reference & CTest suite
        ├── CMakeLists.txt                 # EMOE_ENABLE_CUDA=AUTO|ON|OFF, CMAKE_CUDA_ARCHITECTURES=89
        ├── Makefile                       # Thin convenience wrapper around CMake configure/build/test
        ├── include/
        │   └── emoe_cuda.h                # Frozen C11 ABI header
        ├── src/
        │   ├── emoe_cuda.cu               # Real sm_89 CUDA pinned mem, async streams/events, Q4_0/Q8_0 MoE GEMV
        │   └── emoe_cuda_cpu_ref.c        # Portable C11 reference implementing identical ABI
        └── tests/
            └── test_cuda_abi.c            # CTest: ABI sizes, pinned alloc, H2D, Q4_0/Q8_0 GEMV vs FP64 oracle
```

---

## 6. Frozen Module Interfaces & Binary Specifications

### 6.1 `.emoe` Expert-Major NVMe Binary Format (`emoe-format`)

All multi-byte integers are **little-endian**. Every slab offset and the header/tables are strictly aligned to `alignment` (default **4096 bytes**, matching NVMe logical/physical sector and Linux `O_DIRECT` page alignment) so every expert fetch is a **single aligned read**.

| Section | Offset | Size | Key Fields / Guarantees |
|---|---|---|---|
| Header Page | `0` | `4096` B | `magic = b"EMOE\x00\x01\x00\x00"`, `format_version = 1`, `header_size = 4096`, `alignment = 4096`, `flags` (bit0 `HAS_ROUTER_STATS`, bit1 `SLAB_CRC32C`, bit2 `HAS_FILE_SHA256`), `num_layers`, `num_experts_per_layer`, `top_k`, `hidden_dim`, `intermediate_dim`, `quant_type` (`0=F32, 1=F16, 2=BF16, 3=Q8_0, 4=Q4_0, 5=Q4_K, 6=Q2_K, 7=IQ2_XXS`), `quant_block_size`, `num_shared_experts`, `vocab_size`, `slab_table_offset`, `slab_table_bytes`, `slab_count`, `data_section_offset`, `total_file_bytes` (multiple of `4096`), `router_stats_offset`, `router_stats_bytes`, `header_crc32c` (over bytes `0..120`), `model_name[64]`, `source_desc[64]`, `file_sha256[32]`, reserved zeros |
| Slab Index Table | `4096` | `align_up(48 * slab_count, 4096)` | Packed `SlabEntry` (48 B each): `layer_id: u32`, `expert_id: u32`, `file_offset: u64` (4096-aligned), `payload_bytes: u64`, `padded_bytes: u64` (`align_up(payload, 4096)`), `crc32c: u32`, `quant_type: u32` (enables mixed-quant hot vs cold experts!), `tensor_flags: u32`, `reserved: u32` |
| Router Stats Table *(optional)* | `router_stats_offset` | `align_up(router_stats_bytes, 4096)` | Sparse top-K `L -> L+1` transition priors `(src_layer: u32, src_expert: u32, dst_expert: u32, prob_q16: u16, reserved: u16)` to eliminate cold-start misprediction |
| Data Section | `data_section_offset` | Sum of `padded_bytes` | Expert-major contiguous slabs `L0_E0, L0_E1, ..., L(N-1)_E(M-1)`, each zero-padded to a 4096-byte boundary |

**Public Rust contract (`emoe-format`):**
- `crc32c(bytes: &[u8]) -> u32` (Castagnoli table-driven, checked against standard vector `"123456789" == 0xE306_9283`).
- `sha256(bytes: &[u8]) -> [u8; 32]` & streaming `Sha256Hasher` (checked against FIPS 180-4 vectors).
- `EmoeWriter::create(path, header_cfg) -> Result<Self>`, `write_slab(layer, expert, quant, flags, payload) -> Result<SlabEntry>`, `write_router_stats(&[TransitionPrior]) -> Result<()>`, `finish() -> Result<EmoeHeader>`.
- `EmoeReader::open(path) -> Result<Self>`, `header()`, `slab(layer, expert) -> Option<&SlabEntry>`, `read_slab_into(layer, expert, buf: &mut [u8]) -> Result<usize>`, `verify_all(verify_sha256: bool) -> Result<VerifyReport>`.
- `gguf`: minimal GGUF v2/v3 header + tensor descriptor reader supporting synthetic/GGUF-like inputs (grouping `blk.{l}.ffn_{gate,up,down}_exps` or per-expert tensors into expert-major slabs).
- `synthetic`: deterministic PRNG (SplitMix64/xoshiro256**) generating quantized synthetic expert blobs + optional Markov router stats priors.

### 6.2 Async I/O, Aligned Memory & Staging Ring (`emoe-io`)

- `AlignedBuf`: allocates via `std::alloc::Layout::from_size_align(len, 4096)` (never panics on zero-len), tracks `pinned: bool`, optionally calls `mlock(2)` / `munlock(2)` via system libc `extern "C"` (fails soft with recorded status if `RLIMIT_MEMLOCK` is low).
- `IoRequest { req_id: u64, slab_offset: u64, read_len: usize, slot_idx: usize, verify_crc32c: Option<u32> }`
- `IoCompletion { req_id: u64, slot_idx: usize, bytes_read: usize, elapsed_ns: u64, result: Result<(), IoError> }`
- `trait IoBackend: Send + Sync`:
  - `fn backend_name(&self) -> &'static str;`
  - `fn supports_direct_io(&self) -> bool;`
  - `fn queue_depth(&self) -> usize;`
  - `fn submit(&self, req: IoRequest, dst: *mut u8, cap: usize) -> Result<(), IoError>;` (or safe slice/handle indexing into registered `StagingRing`)
  - `fn poll(&self, max: usize, out: &mut Vec<IoCompletion>) -> usize;`
  - `fn wait_one(&self, timeout: Duration) -> Option<IoCompletion>;`
  - `fn read_sync_aligned(&self, offset: u64, dst: &mut AlignedBuf) -> Result<usize, IoError>;`
- **Implementations:**
  1. `PosixPreadBackend` (all Unix, default on macOS M5): bounded worker thread pool (`workers`, default `min(ncpu, 8)`) issuing `pread(2)` directly into caller-owned `AlignedBuf` slot pointers; optional macOS `fcntl(fd, F_NOCACHE, 1)` mode.
  2. `LinuxDirectIoBackend` (`#[cfg(target_os = "linux")]`): opens with `O_DIRECT` (`0x4000` on `x86_64`, `0x10000` on `aarch64`), automatically falls back to buffered `pread` with a warning flag if the FS (e.g. `tmpfs`) returns `EINVAL`.
  3. `LinuxIoUringBackend` (`#[cfg(target_os = "linux")]`): zero-dependency direct Linux syscall backend (`SYS_io_uring_setup=425`, `SYS_io_uring_enter=426`, `SYS_io_uring_register=427` on `x86_64`/`aarch64`, `IORING_OP_READ=22`, deep queue depth default `128`, `mmap` SQ/CQ rings with `Acquire`/`Release` atomic head/tail barriers). Shared `pub mod uring_abi` compiles on **all platforms** so cross-platform tests verify exact kernel ABI `size_of` / `offset_of` on macOS!
- `StagingRing`: double-/N-buffered pinned host staging ring (`default_total_bytes = 64 MiB`, configurable `(slot_count, slot_bytes)`). Slot state machine: `Free -> ReadingFromNvme -> ReadyForH2D -> UploadingH2D -> Free`. Enforces backpressure (never overwrites an in-flight slot), zero leaks on drop, and tracks peak occupancy + stalls.
- `trait GpuTransferBackend: Send + Sync`:
  - `fn name(&self) -> &'static str;`
  - `fn copy_h2d_async(&self, slot_id: usize, src: &[u8], dst_vram_offset: u64, stream: u32) -> Result<TransferTicket, IoError>;`
  - `fn is_complete(&self, ticket: TransferTicket) -> bool;`
  - `fn wait(&self, ticket: TransferTicket) -> Result<TransferStats, IoError>;`
- `SimulatedGpuTransfer`: models PCIe 4.0 x16 H2D transfer (`pcie_gbps = 25.0` default, configurable) with stream serialization per stream ID and concurrent overlap across distinct streams (`stream 0 = compute`, `stream 1..=2 = prefetch/upload`).

### 6.3 Adaptive 3-Tier Expert Cache (`emoe-cache`)

- `ExpertId { layer: u32, expert: u32 }`
- `Tier`: `Vram = 0`, `Ram = 1`, `Nvme = 2`
- `CacheConfig { vram_budget_bytes: u64, ram_budget_bytes: u64, pin_ratio: f64, pin_min_hits: u32, decay_interval: u64, decay_factor: f64, enable_zero_copy_ram_slots: bool }`
- **Eviction & Pinning Policy (`policy.rs`):**
  - Tier 0 (`Vram`): **Hybrid LRU + Decayed-Frequency Pinning**. Experts whose decayed access count crosses `pin_min_hits` (bounded by `pin_ratio * vram_budget_bytes`, e.g. 40% pinned reserve) are promoted to the pinned region so one-off scans cannot evict consistently hot experts. Unpinned region uses O(1)/indexed LRU. Periodically decays frequencies (`freq *= decay_factor`) so phase-shift workloads gracefully unpin stale experts.
  - Tier 1 (`Ram`): **Segmented LRU (SLRU: probationary + protected segments)** so sequential misses or bad prefetches do not flush warm experts.
  - Tier 2 (`Nvme`): Immutable `.emoe` slab registry; holds metadata (`file_offset`, `padded_bytes`, `quant_type`) and coordinates async promotion via `emoe-io`.
- **Safe slot lifecycle (`SlotGuard`):** Every active expert holds an active `ref_count > 0`; eviction strictly skips pinned-in-use (`ref_count > 0`) entries, preventing use-after-eviction bugs on both compute and async H2D streams.
- **Accounting (`CacheStats`):** `vram_hits`, `ram_hits`, `nvme_misses`, `promotions_nvme_to_ram`, `promotions_ram_to_vram`, `promotions_nvme_to_vram`, `evictions_vram`, `evictions_ram`, `pin_promotions`, `pin_evictions`, `bytes_read_nvme`, `bytes_uploaded_h2d`, `zero_copy_hits`, `avg_fetch_latency_us`, tier hit rates.

### 6.4 Next-Layer Routing Lookahead Prefetcher (`emoe-prefetch`)

- `trait RouterPredictor: Send`:
  - `fn predict_next(&self, layer: u32, active: &[u32], top_n: usize) -> Vec<(u32, f32)>;`
  - `fn observe(&mut self, src_layer: u32, src_active: &[u32], dst_layer: u32, dst_active: &[u32]);`
  - `fn seed_priors(&mut self, priors: &[TransitionPrior]);`
- `TransitionMatrixPredictor`: per-`(src_layer, src_expert)` sparse frequency map predicting `dst_expert` in `layer + 1`, with exponential decay (`decay = 0.995` per step) + fallback to global layer-`L+1` marginal frequency when a pair is unseen. Optional seeding from `.emoe` router stats table.
- `LookaheadPrefetcher`: given predictions sorted by confidence `p >= min_confidence` (default `0.15`), issues up to `max_nvme_inflight` async `Nvme -> Ram` prefetches and up to `max_h2d_inflight` `Ram -> Vram` prefetches (avoiding double-issuing already resident or already in-flight experts). Tracks:
  - `issued_nvme`, `issued_h2d`
  - `useful_hits` (prefetched expert actually activated at layer `L+1`)
  - `late_hits` (activated while still in flight — partial overlap saved)
  - `wasted_prefetches` (evicted or expired unused)
  - `skipped_resident`, `skipped_low_conf`, `skipped_queue_full`
  - `accuracy = useful_hits / (useful_hits + wasted_prefetches)` and `coverage = useful_hits / total_next_layer_activations`.

### 6.5 Cache-Aware Speculative Decoding Gate (`emoe-speculative`)

Analytical cost model preventing the ~32% naive MTP slowdown when cold experts miss to NVMe:

- Inputs per step (`GateInputs`):
  - `estimated_vram_hit_rate: f64` (`h0`)
  - `estimated_ram_hit_rate: f64` (`h1`, conditional on missing VRAM, or joint tier fraction)
  - `prefetch_coverage: f64` (`c`, fraction of misses hidden by overlap)
  - `ewma_accept_rate: f64` (`tau`, per-draft-token acceptance rate)
  - `nvme_queue_pressure: f64` (`0.0..=1.0`, saturates draft length when NVMe is busy)
  - `hardware: CostParams` (`t_dense_base_ms`, `t_dense_per_extra_tok_ms`, `t_vram_expert_ms`, `t_pcie_expert_ms`, `t_nvme_expert_ms`, `num_layers`, `top_k`, `expert_overlap_gamma`, `k_max`)
- Expected distinct experts per layer for batch size `B = K + 1`:
  $$E[\text{distinct}(K)] = \text{top\_k} \cdot \left(1 + \gamma \cdot K\right)$$
  (where $\gamma \in (0, 1]$ captures cross-token expert diversity; e.g., `0.0` = identical experts, `1.0` = completely disjoint experts).
- Expected accepted tokens per verify step:
  $$E[\text{accepted}(K)] = \sum_{i=0}^{K} \tau^i = \begin{cases} K + 1 & \text{if } \tau = 1 \\ \frac{1 - \tau^{K+1}}{1 - \tau} & \text{otherwise} \end{cases}$$
- Expected step latency:
  $$T(K) = T_{\text{dense}}(K) + L \cdot E[\text{distinct}(K)] \cdot \Big( h_0 t_{\text{vram}} + h_1 (1 - c_{\text{ram}}) t_{\text{pcie}} + h_2 (1 - c_{\text{nvme}}) (1 + q) t_{\text{nvme}} \Big)$$
- Gate decision:
  $$K^* = \arg\max_{K \in [0, K_{\max}]} \frac{E[\text{accepted}(K)]}{T(K)}$$
  with hysteresis (`min_speedup_ratio = 1.03`) so it prefers safe `K=0` over marginal speculative thrashing.
- `compare.rs`: replays identical routing/acceptance traces through **(a)** `Standard (K=0)`, **(b)** `Naive MTP (fixed K=3)`, and **(c)** `Cache-Aware Adaptive`, outputting exact tok/s, avg `K`, NVMe bytes read, and speedup/regression % vs both baselines.

### 6.6 CUDA `sm_89` C ABI (`engine/cuda/include/emoe_cuda.h`)

Strict C11 ABI (`#ifdef __cplusplus extern "C"`), mirrored by `emoe-cuda-ffi`:
- Enums: `emoe_status_t`, `emoe_quant_type_t` (`EMOE_Q_F32=0`, `EMOE_Q_Q8_0=3`, `EMOE_Q_Q4_0=4`).
- Structs: `emoe_device_info_t` (`compute_major`, `compute_minor`, `total_vram_bytes`, `free_vram_bytes`, `sm_count`, `is_cpu_ref`, `name[128]`), `emoe_pinned_buf_t`, `emoe_expert_desc_t`.
- Functions:
  - `emoe_cuda_get_device_info(int device_id, emoe_device_info_t *out)`
  - `emoe_cuda_init(int device_id, uint32_t num_streams, emoe_cuda_ctx_t **out)` / `emoe_cuda_destroy(...)`
  - `emoe_cuda_alloc_pinned(size_t bytes, emoe_pinned_buf_t *out)` / `emoe_cuda_free_pinned(...)`
  - `emoe_cuda_alloc_device(emoe_cuda_ctx_t *ctx, size_t bytes, void **d_ptr)` / `emoe_cuda_free_device(...)`
  - `emoe_cuda_memcpy_h2d_async(emoe_cuda_ctx_t *ctx, uint32_t stream_id, void *d_dst, const void *h_src, size_t bytes)`
  - `emoe_cuda_record_event(emoe_cuda_ctx_t *ctx, uint32_t stream_id, uint32_t event_id)`
  - `emoe_cuda_event_elapsed_ms(emoe_cuda_ctx_t *ctx, uint32_t start_ev, uint32_t end_ev, float *ms_out)`
  - `emoe_cuda_stream_sync(emoe_cuda_ctx_t *ctx, uint32_t stream_id)`
  - `emoe_cuda_moe_gemv_q4_0(...)` — warp-shuffle quantized Q4_0 GEMV kernel (`-arch=sm_89`)
  - `emoe_cuda_moe_gemv_q8_0(...)` — warp-shuffle quantized Q8_0 GEMV kernel
  - `emoe_cuda_moe_dispatch_batch(...)` — weighted `top_k` expert output accumulation

`emoe_cuda_cpu_ref.c` implements every function portably in C11 (`posix_memalign` for pinned host buffers, `memcpy` + monotonic timestamps for stream/event simulation, bit-exact Q4_0/Q8_0 dequantize-dot).

### 6.7 Appliance Contracts (`appliance/`)

- **Telemetry HTTP API (`127.0.0.1:9108`):**
  - `GET /health` → `200 OK` JSON: `{ "status": "ok", "active_model": "...", "active_backend": "...", "gpu_probe": "nvidia-smi|mock", "uptime_s": ... }`
  - `GET /metrics` → `200 OK` Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`), or JSON if `?format=json` / `Accept: application/json`. Exported gauges/counters:
    - `emoe_active_model_info{model,backend}`
    - `emoe_decode_tokens_per_second`, `emoe_prefill_tokens_per_second`, `emoe_ttft_seconds`
    - `emoe_cache_tier_hit_ratio{tier="vram|ram|nvme"}`, `emoe_cache_requests_total{tier="vram|ram|nvme"}`, `emoe_nvme_read_bytes_per_second`
    - `emoe_gpu_vram_used_bytes`, `emoe_gpu_vram_total_bytes`, `emoe_gpu_temperature_celsius`, `emoe_gpu_power_watts`, `emoe_gpu_utilization_ratio`, `emoe_gpu_pcie_rx_bytes_per_second`, `emoe_gpu_pcie_tx_bytes_per_second`
  - `GET /metrics.json` → structured JSON snapshot of all metrics.
  - `POST /ingest` → updates engine-reported fields (validates types, rejects >64 KiB bodies and invalid JSON with `400`/`413`).
- **`llama-swap.yaml` Models:**
  - `qwen3.8-27b-megakernel` (`open-jet`, `sm_89` 24 GB VRAM-resident daily driver)
  - `qwen4-35b-a3b` (`llama.cpp --moe-cache-fit`, fast MoE daily driver)
  - `deepseek-v4.1-flash-552b` (`Xolotl`, 552B / 16B active, 3-tier)
  - `deepseek-v4.1-flash-llamacpp` (`llama.cpp --moe-cache-fit -lm dio` baseline)
  - `glm-5.2-744b-colibri` (`colibri`, `O_DIRECT` + lookahead prefetch)
  - `kimi-1t-moe` (Kimi-class ~1T MoE template via `colibri` / `Xolotl`)
  - All grouped in `exclusive_gpu` so `llama-swap` cleanly tears down VRAM before starting the next model.
- **Benchmark Harness (`python3 -m bench`):**
  - Flags: `--config`, `--backends`, `--prompts`, `--max-tokens`, `--warmup`, `--runs`, `--mock`, `--emoe-bin`, `--output-dir`.
  - Outputs: `bench-<timestamp>.json` (schema v1) + `bench-<timestamp>.md` (comparison table: backend, model, TTFT p50/p95, prefill tok/s, decode tok/s, VRAM/RAM/NVMe hit rates, NVMe MB/s, speculative speedup).

---

## 7. Proposed Execution Phases (Parallelizable)

1. **Phase A — Appliance Provisioning, Configs, Systemd, Telemetry & Bench (`appliance/`):**
   - `lib/common.sh`, `scripts/00..04`, `launch-backend.sh`, `install.sh`
   - `config/{llama-swap.yaml,models.env.example,60-nvme-scheduler.rules,99-emoe-inference.conf,99-emoe-limits.conf,nftables.conf}`
   - `systemd/{rtx4090-tuning.service,llama-swap.service,emoe-telemetry.service,emoe-benchmark.service,emoe-benchmark.timer}`
   - `telemetry/` + `bench/` + `appliance/tests/`
2. **Phase B — Custom Tiered MoE Engine & CUDA `sm_89` Backend (`engine/`):**
   - Workspace + `emoe-format` → `emoe-io` → `emoe-cache` → `emoe-prefetch` → `emoe-speculative` → `emoe-cuda-ffi` → `emoe-sim` → `emoe-cli`
   - `engine/cuda/{CMakeLists.txt,Makefile,include/emoe_cuda.h,src/emoe_cuda.cu,src/emoe_cuda_cpu_ref.c,tests/test_cuda_abi.c}`
   - Thorough unit & integration tests in every crate (including corruption, concurrency/stress, ABI layout, Zipf-Markov ~70%+ prefetch accuracy, cold-miss `K=0` speculative gating vs naive MTP).
3. **Phase C — Documentation & End-to-End Demo (`README.md`, `docs/RUNBOOK.md`):**
   - Root `README.md` with Mermaid architecture diagram, day-one Omarchy deployment steps, Tailscale HTTPS access instructions, model switching table, benchmark harness & custom engine CLI walkthrough, verified sample simulator output generated from the real `emoe sim` binary!
   - `docs/RUNBOOK.md` with hardware/PCIe checks, dual-NVMe RAID0 recipe, headless rollback, and troubleshooting.
4. **Phase D — Verification & Git Hygiene:**
   - Execute the full verification matrix below, fix every issue until green, verify `git status` leaves no untracked artifacts (`.emoe`, `target/`, `build/`, `__pycache__`), commit with clean message(s), and push to `origin main`.

---

## 8. Verification Plan

### 8.1 Automated Tests (Must ALL Execute & Pass on macOS M5 Max)

| Suite | Exact Commands | What It Verifies |
|---|---|---|
| Rust formatting & lint | `cargo fmt --manifest-path engine/Cargo.toml --all -- --check` and `cargo clippy --manifest-path engine/Cargo.toml --workspace --all-targets -- -D warnings` | Zero formatting drift, zero clippy warnings |
| Rust unit + integration tests | `cargo test --manifest-path engine/Cargo.toml --workspace` | `.emoe` pack/read/align/CRC32C/SHA-256/corruption/GGUF-like conversion; `AlignedBuf`, `StagingRing` backpressure & concurrency stress, POSIX `pread` pool, `io_uring` UAPI struct sizes/offsets; 3-tier cache hit/miss/evict/pin/decay/`SlotGuard` safety; lookahead predictor accuracy (>=70% on skewed Markov trace) & waste tracking; speculative gate (`K=0` on cold misses beating naive MTP `K=3`, `K>=1` speedup on hot trace); full E2E sim |
| Rust release build + CLI E2E | `cargo build --manifest-path engine/Cargo.toml --workspace --release` + `emoe pack` → `emoe verify` → `emoe inspect` → `emoe sim --json` → `emoe bench-io` (using a temp dir under `/tmp`) | Real binary round-trip, real NVMe/APFS I/O measurement, JSON validity, realistic telemetry printout |
| C11 / CUDA ABI & ref GEMV | `cmake -S engine/cuda -B engine/cuda/build -DEMOE_ENABLE_CUDA=OFF && cmake --build engine/cuda/build && ctest --test-dir engine/cuda/build --output-on-failure` | `emoe_cuda.h` compiles cleanly under Apple Clang 21, ABI struct checks, pinned alloc/free, async H2D round-trip, Q4_0/Q8_0 dequant-GEMV matches FP64 oracle, weighted `top_k` dispatch |
| Rust↔C FFI parity *(optional)* | `EMOE_CUDA_BUILD_DIR="$PWD/engine/cuda/build" cargo test --manifest-path engine/Cargo.toml -p emoe-cuda-ffi --features cuda-ref` | Safe Rust wrapper correctly drives `libemoe_cuda_cpu_ref.a` over the exact C ABI |
| Bash syntax & dry-run | `for f in appliance/install.sh appliance/lib/*.sh appliance/scripts/*.sh; do bash -n "$f"; done` + `appliance/install.sh --dry-run` (and `shellcheck` if installed) | Valid bash syntax, zero side effects on macOS, all flags/orchestration paths exercised |
| Python unit, HTTP & config tests | `pytest -v appliance/tests` | `llama-swap.yaml` schema, systemd unit invariants, `udev`/`sysctl`/`limits.d`/`nftables` sanity, `nvidia-smi` fixture parsing, live ephemeral-port `/health`, `/metrics`, `/metrics.json`, `/ingest` integration, SSE TTFT/tok-s benchmark parser, `--mock` benchmark matrix + `emoe sim --json` adapter, Markdown+JSON report generation |
| Python lint & type check | `ruff check appliance/` && `mypy appliance/telemetry appliance/bench` | Clean style, strict type safety |

### 8.2 Target Linux / RTX 4090 Verification (Documented in `docs/RUNBOOK.md`)

Cannot execute on macOS M5; documented as day-one appliance bring-up checks:
1. `sudo appliance/install.sh --dry-run` then `sudo appliance/install.sh --storage-mode btrfs-nocow` on Omarchy.
2. Verify `systemctl get-default` is `multi-user.target` and `nvidia-smi` shows ~0 MiB VRAM used idle.
3. Verify `lsattr -d /models` includes `C` (or `findmnt /models` shows `xfs`/`ext4` `noatime`) and `/sys/block/nvme0n1/queue/scheduler` reports `[none]`.
4. Build `engine/cuda` with `EMOE_ENABLE_CUDA=ON` (`nvcc -arch=sm_89`), run `ctest`, and run `cargo test --features cuda`.
5. Verify `tailscale serve status` shows HTTPS forwarding to `127.0.0.1:8080` and `127.0.0.1:9108` and `ss -tulpn` confirms zero non-loopback public listeners.
6. Run `python3 -m bench` against live `llama-swap` backends and inspect the generated Markdown/JSON report.

### 8.3 Acceptance Checklist Mapped to `GOAL.md`

- [ ] `appliance/scripts/00-preflight.sh` through `04-tailscale-systemd.sh` + `install.sh` + `launch-backend.sh` (all idempotent, `--dry-run`)
- [ ] `appliance/config/llama-swap.yaml` switching daily drivers (Qwen3.8-27B megakernel, Qwen4-35B-A3B) and frontier 3-tier MoEs (DeepSeek-V4.1-Flash, GLM-5.2/5.3, Kimi ~1T)
- [ ] `appliance/systemd/` units with `LimitMEMLOCK=infinity`, `CPUSchedulingPolicy`, restart policies, clean GPU teardown
- [ ] `appliance/telemetry/` exposing `/health` and `/metrics` (Prometheus + JSON) with `nvidia-smi` + mock fallback
- [ ] `appliance/bench/` outputting Markdown + JSON comparing `llama.cpp`, `Xolotl`, `colibri`, megakernel, and custom engine
- [ ] `engine/` `.emoe` 4096B-aligned format + packer/verifier CLI (synthetic + GGUF-like + checksums)
- [ ] `engine/` async I/O (`io_uring` + `O_DIRECT` + POSIX `pread` fallback) + pinned 64 MiB double-buffered staging ring + async H2D abstraction
- [ ] `engine/` adaptive 3-tier VRAM/RAM/NVMe cache with LRU+frequency hybrid pinning & full accounting
- [ ] `engine/` next-layer routing lookahead prefetcher with accuracy & waste metrics
- [ ] `engine/` cache-aware speculative decoding dynamically gating `K` (including `K=0`) vs naive MTP
- [ ] `engine/cuda/` real CUDA `sm_89` `.cu`/`.cuh` + CMake/Makefile + locally tested C11 CPU reference
- [ ] `engine/` E2E simulator CLI printing full telemetry report
- [ ] Root `README.md` + `docs/RUNBOOK.md`
- [ ] Clean git history committed and pushed to `origin main` (`zd87pl/rtx4090-nvme-appliance`)
