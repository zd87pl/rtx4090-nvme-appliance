# RTX 4090 + 128 GB RAM + 2 TB NVMe Frontier MoE Inference Appliance & Custom Engine

A single monorepo delivering:

1. **Deployable Omarchy (Arch Linux) Inference Appliance (`appliance/`):** idempotent bare-metal provisioning, headless RTX 4090 tuning, NVMe/direct-I/O OS tuning, hot model switching via `llama-swap`, private HTTPS access over Tailscale (zero public ports), a loopback telemetry daemon (`/health`, `/metrics`, `/metrics.json`, `POST /ingest`), and an automated benchmark harness.
2. **Custom Tiered MoE Engine Prototype (`engine/`):** a zero-external-dependency Rust (Edition 2021) engine with a 4096-byte-aligned expert-major `.emoe` binary format, async `io_uring` / `O_DIRECT` / POSIX `pread` I/O layer, pinned 64 MiB N-buffered staging ring, adaptive 3-tier VRAM/RAM/NVMe cache, next-layer routing lookahead prefetcher, cache-aware speculative decoding gate, CUDA `sm_89` backend (`engine/cuda/`), and an end-to-end simulator (`emoe`).

See [GOAL.md](GOAL.md), [PLAN.md](PLAN.md), and the detailed operations guide in [docs/RUNBOOK.md](docs/RUNBOOK.md).

---

## Architecture

```mermaid
flowchart TB
    Client["Remote Client (Tailnet Only)"] -->|"HTTPS :443 / :9443 (MagicDNS)"| TS["tailscale serve (Zero Public Ports)"]
    TS -->|":443 -> 127.0.0.1:8080"| Swap["llama-swap (Hot Model Router)"]
    TS -->|":9443 -> 127.0.0.1:9108"| Tel["emoe-telemetry (/health, /metrics)"]

    Swap -->|"exclusive_gpu group"| B1["open-jet (Qwen3.8-27B sm_89 megakernel)"]
    Swap -->|"exclusive_gpu group"| B2["llama.cpp (--moe-cache-fit, -lm dio)"]
    Swap -->|"exclusive_gpu group"| B3["Xolotl (Strata 3-tier MoE, DeepSeek-V4.1-Flash)"]
    Swap -->|"exclusive_gpu group"| B4["colibri (O_DIRECT + lookahead, GLM-5.2/5.3, Kimi ~1T)"]
    Swap -->|"exclusive_gpu group"| B5["emoe CLI / Custom Engine Prototype"]

    Tel -->|"nvidia-smi / MockGpuProbe"| GPU["RTX 4090 (24 GB VRAM, sm_89, ~1008 GB/s)"]
    Tel <-->|"POST /ingest"| Bench["appliance/bench Harness"]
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

---

## Hardware Target & Dev/Test Matrix

| Aspect | Target Appliance (Production) | Dev / Test Machine (Local CI) |
|---|---|---|
| Machine | Dedicated bare-metal x86_64 host | Apple M5 Max MacBook Pro (`arm64`, 18 cores) |
| OS | Omarchy (Arch Linux), headless `multi-user.target` | macOS 26.7.1 |
| GPU | NVIDIA GeForce RTX 4090 (24 GB VRAM, `sm_89`, ~1,008 GB/s, PCIe 4.0 x16 ~25 GB/s) | Apple Silicon (no `nvcc`; CPU ref + mock probes) |
| Host RAM | 128 GB DDR4/DDR5 (~50–90 GB/s) | 128 GB unified memory |
| Storage | 2 TB NVMe (~7–14 GB/s sequential/direct; optional dual-NVMe RAID0) | Local APFS NVMe |
| Engine I/O | `io_uring` + `O_DIRECT` (deep queue, direct syscalls 425/426/427) | POSIX `pread` thread pool (+ optional `F_NOCACHE`) |
| GPU / CUDA | `emoe_cuda.cu` compiled with `nvcc -arch=sm_89` | `emoe_cuda_cpu_ref.c` compiled with Apple Clang + CTest |
| Provisioning | Full idempotent install via `sudo appliance/install.sh` | Safe `--dry-run` validation + `bash -n` |
| Telemetry | Live `nvidia-smi` probe (`127.0.0.1:9108`) | `MockGpuProbe` + fixture parser tests |

---

## Day-One Omarchy Deployment

Always preview changes with `--dry-run` before running mutating steps. State markers are persisted under `/var/lib/emoe-appliance/state/*.done` so re-runs are idempotent (override with `--force`).

```bash
# 0. Inspect the full provisioning plan without modifying the host (safe on macOS too)
sudo appliance/install.sh --dry-run

# 1. Full default install (non-destructive btrfs CoW disable on /models, 450 W cap)
sudo appliance/install.sh --storage-mode btrfs-nocow --power-limit 450
```

The orchestrator executes five stages under `appliance/scripts/`:

| Step ID | Script | Purpose |
|---|---|---|
| `00-preflight` | `appliance/scripts/00-preflight.sh` | Verifies Arch/Omarchy, kernel >=5.15, RTX 4090 (`>=24000 MiB`), RAM (`>=112 GiB`), NVMe (`>=1500 GB` / RAID0), and Tailscale. |
| `01-headless-gpu` | `appliance/scripts/01-headless-gpu.sh` | Switches default target to `multi-user.target` (keeps Hyprland off the 4090 so 100% of 24 GB VRAM is free), enables `nvidia-persistenced`, writes `/etc/emoe/gpu.env`, `/etc/emoe/thermal-watchdog.txt`, and `/opt/emoe/bin/apply-rtx4090-tuning.sh`. |
| `02-storage-io` | `appliance/scripts/02-storage-io.sh` | Default `--storage-mode btrfs-nocow` runs `chattr +C /models` (opt-in `--storage-mode dedicated-fs` formats XFS/ext4 `noatime` or dual-NVMe RAID0 only with `--confirm-format`); installs `udev` NVMe `scheduler=none`, `limits.d`, `sysctl`, CPU `performance` governor, and 2048 x 2 MiB hugepages (4 GiB). |
| `03-engines` | `appliance/scripts/03-engines.sh` | Builds/installs `llama.cpp`, `xolotl`, `colibri`, `open-jet`, `llama-swap`, and local `emoe` (`engine/` + `engine/cuda`) targeting `--cuda-arch 89`; writes `/opt/emoe/manifest.json`. |
| `04-tailscale-systemd` | `appliance/scripts/04-tailscale-systemd.sh` | Installs `systemd` units and `/etc/emoe` configs, configures `tailscale serve` HTTPS on `:443` and `:9443`, applies `/etc/nftables.conf` (policy drop; `lo` + `tailscale0` only), and enables services. |

Run or skip specific steps using full step IDs:

```bash
sudo appliance/install.sh --only 00-preflight,01-headless-gpu
sudo appliance/install.sh --skip 03-engines --dry-run
sudo appliance/install.sh --engines llama.cpp,llama-swap,emoe --enable-bench-timer
```

For BIOS/Resizable BAR checks, dual-NVMe `mdadm` RAID0 setup, headless rollback, pinned-ref overrides (`*_REPO` / `*_REF`), and troubleshooting, see [docs/RUNBOOK.md](docs/RUNBOOK.md).

---

## Private HTTPS Access via Tailscale

Zero public ports are opened. Both services bind strictly to `127.0.0.1` and are exposed inside your tailnet via `tailscale serve` + MagicDNS:

| Tailscale HTTPS Endpoint | Loopback Upstream | Purpose |
|---|---|---|
| `https://<host>.<tailnet>.ts.net` (`:443`) | `127.0.0.1:8080` | `llama-swap` OpenAI-compatible inference API & UI |
| `https://<host>.<tailnet>.ts.net:9443` | `127.0.0.1:9108` | `emoe-telemetry` (`/health`, `/metrics`, `/metrics.json`) |

Verify exposure after provisioning:

```bash
# Confirm only Tailscale HTTPS proxies are configured
tailscale serve status

# Confirm zero non-loopback public listeners on inference/telemetry ports
ss -tulpn | grep -E ':(8080|9108|443|9443)\b' || true

# Smoke-test from any device on your tailnet
curl -sf "https://<host>.<tailnet>.ts.net:9443/health" | jq .
curl -sf "https://<host>.<tailnet>.ts.net/v1/models" | jq .
```

---

## Hot Model Switching (`llama-swap`)

Every model belongs to `groups.exclusive_gpu` (`swap: true`, `exclusive: true`, `checkEndpoint: "/health"`) in [appliance/config/llama-swap.yaml](appliance/config/llama-swap.yaml). Launches go through [appliance/scripts/launch-backend.sh](appliance/scripts/launch-backend.sh), which waits for VRAM drain, probes `--moe-cache-fit` / `-lm dio` flags via `--help`, and exports `LLAMA_MOE_CACHE_DIRECT_IO=1` when direct I/O is enabled.

| Model ID | Backend | Tier Strategy | Role |
|---|---|---|---|
| `qwen3.8-27b-megakernel` | `open-jet` (`sm_89`) | Full 24 GB VRAM-resident | Fast daily driver |
| `qwen4-35b-a3b` | `llama.cpp` (`--moe-cache-fit`) | VRAM + RAM cache | Fast MoE daily driver |
| `deepseek-v4.1-flash-552b` | `xolotl` (`-lm dio`) | 3-tier VRAM/RAM/NVMe (552B / 16B active) | Frontier MoE |
| `deepseek-v4.1-flash-llamacpp` | `llama.cpp` (`--moe-cache-fit -lm dio`) | 3-tier direct I/O baseline | Frontier comparison |
| `glm-5.2-744b-colibri` | `colibri` (`--direct-io --lookahead-prefetch`) | 3-tier VRAM/RAM/NVMe | Frontier MoE |
| `kimi-1t-moe` | `colibri` (`--direct-io --lookahead-prefetch`) | 3-tier VRAM/RAM/NVMe (~1T class) | Frontier MoE |

Customize model paths, VRAM/RAM budgets, and env vars in `/etc/emoe/models.env` copied from [appliance/config/models.env.example](appliance/config/models.env.example).

---

## Telemetry Service & Benchmark Harness

### Telemetry Daemon (`appliance/telemetry/`)

Pure Python 3 stdlib `ThreadingHTTPServer` bound to `127.0.0.1:9108`:

```bash
# Run locally on macOS with mock GPU probe
PYTHONPATH=appliance python3 -m telemetry --host 127.0.0.1 --port 9108 --probe mock
```

| Endpoint | Method | Response |
|---|---|---|
| `/health` | `GET` | JSON status (`status`, `active_model`, `active_backend`, `gpu_probe`, `uptime_s`) |
| `/metrics` | `GET` | Prometheus text exposition (`?format=json` or `Accept: application/json` returns JSON) |
| `/metrics.json` | `GET` | Structured JSON snapshot of GPU, cache, throughput, and NVMe metrics |
| `/ingest` | `POST` | Engine/bench metric ingestion (64 KiB cap; `413`/`400` validation) |

### Benchmark Harness (`appliance/bench/`)

Pure Python 3 stdlib CLI comparing `open-jet`, `llama.cpp`, `xolotl`, `colibri`, and `emoe sim --json`:

```bash
# Mock matrix (runs locally on macOS with no GPU or live servers)
PYTHONPATH=appliance python3 -m bench --mock --runs 2 --warmup 0 --output-dir /tmp/emoe-bench

# Live matrix against llama-swap + compiled emoe binary (optional JSON config)
PYTHONPATH=appliance python3 -m bench \
  --base-url http://127.0.0.1:8080 \
  --emoe-bin engine/target/release/emoe \
  --telemetry-url http://127.0.0.1:9108/ingest \
  --output-dir bench-results
```

Writes timestamped `bench-<ts>.json` (`schema_version=1`) and `bench-<ts>.md` reports with TTFT p50/p95, prefill/decode tok/s, VRAM/RAM/NVMe hit rates, NVMe MB/s, and speculative speedup.

---

## Custom Tiered MoE Engine (`engine/`)

Built in Rust (Edition 2021, **zero external crates** in the default workspace build) across 8 crates (`emoe-format`, `emoe-io`, `emoe-cache`, `emoe-prefetch`, `emoe-speculative`, `emoe-cuda-ffi`, `emoe-sim`, `emoe-cli`) plus a C11/CUDA `sm_89` backend under `engine/cuda/`.

### Build & Test (macOS M5 or Linux)

```bash
# Rust workspace build + tests (zero external crates)
cargo build --manifest-path engine/Cargo.toml --workspace --release
cargo test --manifest-path engine/Cargo.toml --workspace

# Portable C11 CUDA ABI CPU reference + CTest (macOS & Linux)
cmake -S engine/cuda -B engine/cuda/build -DEMOE_ENABLE_CUDA=OFF
cmake --build engine/cuda/build
ctest --test-dir engine/cuda/build --output-on-failure

# Optional Rust <-> C11 reference FFI parity test
EMOE_CUDA_BUILD_DIR="$PWD/engine/cuda/build" \
  cargo test --manifest-path engine/Cargo.toml -p emoe-cuda-ffi --features cuda-ref

# Linux RTX 4090 CUDA sm_89 build
cmake -S engine/cuda -B engine/cuda/build -DEMOE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build engine/cuda/build
ctest --test-dir engine/cuda/build --output-on-failure
```

### `.emoe` Expert-Major Binary Format

All multi-byte integers are little-endian and all sections/slabs are **4096-byte aligned** for single-read Linux `O_DIRECT` fetches:

1. **Header Page (`0..4096`):** magic `EMOE\x00\x01\x00\x00`, version `1`, alignment `4096`, model/quant geometry, flags (`HAS_ROUTER_STATS`, `SLAB_CRC32C`, `HAS_FILE_SHA256`), header CRC32C over bytes `0..120`, and optional file SHA-256 (`[252..284]`).
2. **Slab Index Table (`4096..`):** packed 48-byte `SlabEntry` records (`layer_id`, `expert_id`, aligned `file_offset`, `payload_bytes`, `padded_bytes`, `crc32c`, per-slab `quant_type` for mixed-quant hot/cold experts).
3. **Optional Router Stats Table:** sparse 16-byte `TransitionPrior` records (`L -> L+1`) to seed the lookahead prefetcher.
4. **Data Section:** contiguous 4096-byte-padded expert slabs (`L0_E0, L0_E1, ...`).

### CLI Usage (`emoe`, `emoe-pack`, `emoe-sim`)

Binaries are built under `engine/target/release/`:

- `emoe pack --output <file.emoe> [--input-gguf <in.gguf>] [--layers L] [--experts E] [--top-k K] [--quant Q4_0|Q8_0|...] [--slab-bytes N|0] [--mixed-quant] [--no-router-priors] [--no-sha256] [--json]` — generates a synthetic `.emoe` archive (default when `--input-gguf` is omitted) or repacks GGUF v2/v3 tensors into 4096B-aligned expert-major slabs.
- `emoe verify <file.emoe> [--skip-sha256] [--json]` — verifies header CRC32C, slab alignment/CRC32C, router priors, and optional SHA-256.
- `emoe inspect <file.emoe> [--show-slabs N] [--json]` — displays header metadata, layout offsets, checksums, and sample slabs.
- `emoe sim [--model <file.emoe>] [--workload zipf-markov|phase-shift|uniform-adversarial] [--tokens N] [--nvme-gbps G] [--pcie-gbps G] [--vram-gbps G] [--no-prefetch] [--no-real-io] [--json]` — simulates end-to-end decode through the 3-tier cache, lookahead prefetcher, and cache-aware speculative gate (comparing Standard `K=0`, Naive MTP `K=3`, and Adaptive `K`).
- `emoe bench-io --model <file.emoe> [--backend posix|posix-nocache|o-direct|io-uring] [--iterations N] [--workers W] [--queue-depth Q] [--staging-mb M] [--verify-crc] [--json]` — measures aligned async reads through `StagingRing`.

### Captured End-to-End Demo Output (`./docs/demo.sh`)

Run [docs/demo.sh](docs/demo.sh) on macOS or Linux (packs into a temp directory and cleans up on exit). Below is trimmed authentic output captured on an Apple M5 Max (`emoe` release build, stub CUDA FFI, calibrated RTX 4090 timing model):

```text
=== 1. emoe pack (synthetic, mixed quant, 4096B-aligned) ===
Packed demo-moe -> .../demo-synth.emoe (512 slabs, 33599488 bytes, align=4096B, quant=Q4_0, source=synthetic-seed-42)

=== 2. emoe verify ===
VERIFY OK: .../demo-synth.emoe | 33599488 bytes | align=4096B | slabs=512/512 aligned | crc32c=512 | sha256=ok | priors=896

=== 3. emoe inspect ===
Model: demo-moe  |  Source: synthetic-seed-42  |  Version: 1  |  Align: 4096B
Shape: 8L x 64E (top_k=2, hidden=256, inter=512, quant=Q4_0)
Layout: table@4096 (24576B, 512 slabs) | data@45056 | total=33599488B | router_priors=896
Checksums: header_crc32c=0x9d0ca19e | slab_crc32c=true | sha256=342ea0a3ccf97d0be77db0b8187a4242b2f686baf89b5be36a9ed017f2b0bd4d
First 4 slabs:
  L00 E00  off=45056  payload=65536B  padded=65536B  quant=Q8_0  crc=0x241c0a6d
  L00 E01  off=110592  payload=65536B  padded=65536B  quant=Q8_0  crc=0xf5c8b407
  L00 E02  off=176128  payload=65536B  padded=65536B  quant=Q8_0  crc=0xcae11821
  L00 E03  off=241664  payload=65536B  padded=65536B  quant=Q8_0  crc=0x126365ae

=== 4. emoe sim (32L x 64E, top_k=4: zipf-markov / phase-shift / uniform-adversarial) ===
--- workload: zipf-markov ---
Throughput: Decode 37.06 tok/s | TTFT 139.50 ms | NVMe 4422.1 MB/s
3-Tier Cache: VRAM 22854 (69.7%) | RAM 6921 (21.1%) | NVMe 2993 (9.1%)
Prefetcher: issued NVMe 825 / H2D 9271 | useful 6080 | wasted 4016 | accuracy 60.2% | coverage 19.2%
  standard-k0            K=0.00   30.99 tok/s    0.0%   NVMe 1.00x
  naive-mtp              K=3.00   30.61 tok/s   -1.2%   NVMe 3.16x
  cache-aware-adaptive   K=1.00   34.29 tok/s  +10.6%   NVMe 1.69x  (K=0 gate: 0.4%, vs naive MTP: +12.0%)

--- workload: phase-shift ---
Throughput: Decode 28.82 tok/s | TTFT 139.50 ms | NVMe 4981.9 MB/s
3-Tier Cache: VRAM 19353 (59.1%) | RAM 8926 (27.2%) | NVMe 4489 (13.7%)
Prefetcher: issued NVMe 1042 / H2D 10891 | useful 4757 | wasted 7176 | accuracy 39.9% | coverage 15.0%
  standard-k0            K=0.00   23.29 tok/s    0.0%   NVMe 1.00x
  naive-mtp              K=3.00   20.76 tok/s  -10.9%   NVMe 3.16x
  cache-aware-adaptive   K=0.91   25.76 tok/s  +10.6%   NVMe 1.56x  (K=0 gate: 9.4%, vs naive MTP: +24.1%)

--- workload: uniform-adversarial ---
Throughput: Decode 15.07 tok/s | TTFT 139.50 ms | NVMe 6675.7 MB/s
3-Tier Cache: VRAM 7320 (22.3%) | RAM 14645 (44.7%) | NVMe 10803 (33.0%)
Prefetcher: issued NVMe 3369 / H2D 17882 | useful 1345 | wasted 19906 | accuracy 6.3% | coverage 4.2%
  standard-k0            K=0.00   10.60 tok/s    0.0%   NVMe 1.00x
  naive-mtp              K=3.00    7.74 tok/s  -27.0%   NVMe 3.16x
  cache-aware-adaptive   K=0.00   10.60 tok/s    0.0%   NVMe 1.00x  (K=0 gate: 100.0%, vs naive MTP: +36.9%)

=== 5. emoe bench-io ===
bench-io [posix-pread-nocache | direct_io=true]: 128 reads, 8.00 MiB in 3.91 ms (2045.3 MB/s, 32725 IOPS) | staging peak=16/16

=== 6. PYTHONPATH=appliance python3 -m bench --mock ===
| Backend | Model | Source | TTFT p50 / p95 (ms) | Prefill tok/s | Decode tok/s | VRAM / RAM / NVMe | NVMe MB/s | Spec Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `open-jet` | `qwen3.8-27b-megakernel` | `mock` | 41.5 / 42.0 | 2177.6 | 75.45 | 100% / 0% / 0% | 0.0 | 1.00x |
| `llama.cpp` | `deepseek-v4.1-flash-llamacpp` | `mock` | 474.0 / 479.4 | 314.0 | 6.48 | 56% / 30% / 14% | 4200.0 | 0.89x |
| `xolotl` | `deepseek-v4.1-flash-552b` | `mock` | 316.0 / 319.6 | 445.6 | 11.95 | 68% / 24% / 8% | 6150.0 | 1.12x |
| `colibri` | `glm-5.2-744b-colibri` | `mock` | 360.4 / 364.6 | 400.1 | 10.73 | 64% / 27% / 9% | 6840.0 | 1.06x |
| `emoe` | `emoe-sim-prototype` | `mock` | 291.3 / 294.6 | 476.0 | 13.57 | 72% / 22% / 6% | 7120.0 | 1.24x |
```
