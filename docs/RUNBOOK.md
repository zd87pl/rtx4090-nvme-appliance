# Omarchy Appliance & Tiered MoE Operations Runbook

Operational procedures, bring-up verification checklists, rollback steps, and troubleshooting for the RTX 4090 + 128 GB RAM + 2 TB NVMe appliance.

---

## 1. Hardware, BIOS, Preflight & PCIe 4.0 x16 Checks

Before installing software, verify BIOS settings:

- **Above 4G Decoding:** `Enabled`
- **Resizable BAR (Re-Size BAR Support):** `Enabled`
- **PCIe Link Speed (GPU slot):** `Gen4` (avoid `Auto` if riser cables cause link downgrade)
- **IOMMU / C-states:** Leave defaults unless tuning latency; confirm CPU boost clocks engage under load.
- **NVMe Slot Placement:** Install primary model NVMe directly on CPU-attached PCIe 4.0/5.0 x4 lanes rather than chipset-shared lanes when possible.

Run preflight (checks OS/kernel, RTX 4090 `sm_89`, `pcie.link.gen.max`/`width.max`, RAM, NVMe, btrfs `+C`/compression on `/models`, `kernel.io_uring_disabled`, `ulimit -l`, Tailscale, and Arch `/opt/cuda/bin/nvcc` + `/opt/cuda/lib64` + `CUDA_PATH`):

```bash
appliance/scripts/00-preflight.sh
```

Verify in Linux:

```bash
# Confirm RTX 4090 link speed & width (expect Speed 16GT/s, Width x16 under load)
sudo lspci -vv -s "$(lspci | awk '/NVIDIA.*4090/{print $1; exit}')" | grep -E 'LnkCap:|LnkSta:'

# Confirm BAR1 / Resizable BAR (~24-32G on BAR1 when enabled)
nvidia-smi -q -d MEMORY | grep -A4 "BAR1 Memory Usage"

# Confirm NVMe topology
lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN
sudo nvme list
```

> Note: PCIe links may downshift to Gen1/Gen2 when idle. Check `LnkSta` during an active GPU workload; `00-preflight.sh` checks both `pcie.link.gen.max`/`width.max` and current values.

---

## 2. Headless Target Setup, Thermal Watchdog & Rollback

`appliance/scripts/01-headless-gpu.sh` switches the default boot target to `multi-user.target`, disables display managers (unless `--keep-display-manager` is passed), enables `nvidia-persistenced`, installs the live thermal watchdog (`emoe-thermal-watchdog.service` + `emoe-thermal-watchdog.timer` running `/opt/emoe/bin/emoe-thermal-watchdog.sh`), blacklists `nouveau` (running `mkinitcpio -P` when `/etc/modprobe.d/blacklist-nouveau-emoe.conf` changes), and writes `/etc/emoe/gpu.env`, `/etc/emoe/thermal-watchdog.txt`, and `/opt/emoe/bin/apply-rtx4090-tuning.sh`.

Optional flags:

```bash
# Example: cap power to 350 W (~97% perf, cooler/quieter) with explicit thermal thresholds
sudo appliance/scripts/01-headless-gpu.sh \
  --power-limit 350 \
  --lock-gpu-clock 2100,2520 \
  --thermal-warn-c 80 \
  --thermal-abort-c 86
```

**Verify headless state & watchdog:**

```bash
systemctl get-default          # expect: multi-user.target
nvidia-smi                     # expect: ~0-20 MiB VRAM used when idle
systemctl status nvidia-persistenced emoe-thermal-watchdog.timer --no-pager
```

**Rollback to desktop / Hyprland target:**

```bash
sudo systemctl set-default graphical.target
sudo nvidia-smi -rgc && sudo nvidia-smi -pl 450
sudo systemctl enable --now sddm.service   # or gdm/greetd
sudo reboot
```

To temporarily enter a display session without changing the default target:

```bash
sudo systemctl isolate graphical.target
```

---

## 3. Storage Configuration

> Safety: `02-storage-io.sh` refuses to run `mdadm --create` or `mkfs.*` on any device (or child partition) that is mounted, backs `/`, `/boot`, `/boot/efi`, swap, or hosts crypt/LVM volumes, and skips `chattr +C` when `findmnt` returns an empty filesystem type.

### 3.1 Default: Non-Destructive btrfs `chattr +C`

Omarchy ships with btrfs by default. CoW fragmentation and compression degrade direct random reads of MoE expert slabs, so `02-storage-io.sh --storage-mode btrfs-nocow` checks `btrfs property get /models compression`, warns if `/models` already has files, and sets `chattr +C` **before** any files are written:

```bash
# Verify NOCOW attribute ('C' flag MUST appear on directory and new files) and no compression
lsattr -d /models
lsattr /models/*.emoe 2>/dev/null | head -n 10
btrfs property get /models compression    # expect: none or empty (warn if zstd/zlib/lzo!)
```

> Files copied *before* `chattr +C` retain CoW. Recreate them via `cp --reflink=never` into `/models`, verify `lsattr`, then delete the old copy.

### 3.2 Dedicated XFS / ext4 Partition (`noatime`, ext4 `data=ordered`)

Destructive opt-in mode — verify target device carefully (`ext4` uses safe `data=ordered`, not `data=writeback`):

```bash
sudo appliance/scripts/02-storage-io.sh \
  --storage-mode dedicated-fs \
  --fs xfs \
  --device /dev/nvme1n1p1 \
  --confirm-format
```

Verify mount options, `hugepages` (default `0` so 4 GiB is not wasted; opt in via `--hugepages 2048` when using `MAP_HUGETLB` staging), and NVMe scheduler:

```bash
findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS /models   # expect xfs/ext4 with noatime
cat /sys/block/nvme0n1/queue/scheduler            # expect [none]
sysctl vm.nr_hugepages kernel.io_uring_disabled   # expect: 0 (default), 0
```

### 3.3 Dual-NVMe `mdadm` RAID0 Recipe (`512K` Chunk, `su=512k,sw=2`)

Automated via `02-storage-io.sh` (requires `--confirm-format`, defaults to `--raid-dev /dev/md/emoe-models` and `--chunk-kb 512`, appends deduplicated UUID entries to `/etc/mdadm.conf`):

```bash
sudo appliance/scripts/02-storage-io.sh \
  --storage-mode dedicated-fs \
  --fs xfs \
  --raid0-devices /dev/nvme1n1,/dev/nvme2n1 \
  --raid-dev /dev/md/emoe-models \
  --chunk-kb 512 \
  --confirm-format
```

Or manually (for ~14 GB/s sustained reads across two identical Gen4 NVMe drives):

```bash
# 1. Confirm target devices are EMPTY and not mounted/boot disks!
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS,MODEL

# 2. Create RAID0 array (512K chunk aligns well with multi-MB expert slabs)
sudo mdadm --create /dev/md/emoe-models \
  --level=0 \
  --raid-devices=2 \
  --chunk=512K \
  /dev/nvme1n1 /dev/nvme2n1

# 3. Format XFS aligned to stripe geometry & mount with noatime
sudo mkfs.xfs -f -L emoe-models -s size=4096 -d su=512k,sw=2 /dev/md/emoe-models
sudo mkdir -p /models
sudo mount -o noatime,nodiratime,logbufs=8,logbsize=256k,largeio /dev/md/emoe-models /models

# 4. Persist mdadm config (deduplicated append — NEVER overwrite with `>`) and fstab entry
sudo mdadm --detail --brief /dev/md/emoe-models | sudo tee -a /etc/mdadm.conf
UUID=$(sudo blkid -s UUID -o value /dev/md/emoe-models)
echo "UUID=${UUID} /models xfs defaults,noatime,nodiratime,logbufs=8,logbsize=256k,largeio 0 2" | sudo tee -a /etc/fstab

# 5. Quick O_DIRECT sequential read sanity check (requires fio)
fio --name=seqread --filename=/models/fio-test.bin --size=8G \
  --rw=read --bs=4M --iodepth=64 --ioengine=io_uring --direct=1 \
  --numjobs=1 --time_based --runtime=15
rm -f /models/fio-test.bin
```

---

## 4. Model Downloads & `.emoe` Packing Workflow

Store downloaded weights under `/models/` only after verifying `NOCOW` or `XFS`/`ext4`.

```bash
df -h /models

# Sanity-check storage & aligned reads with a synthetic .emoe archive
/opt/emoe/bin/emoe pack --output /models/test-synth.emoe --layers 8 --experts 64 --top-k 2 --slab-bytes 65536 --mixed-quant
/opt/emoe/bin/emoe verify /models/test-synth.emoe
/opt/emoe/bin/emoe inspect /models/test-synth.emoe --show-slabs 4
/opt/emoe/bin/emoe bench-io --model /models/test-synth.emoe --backend io-uring --queue-depth 64 --verify-crc
rm -f /models/test-synth.emoe

# Repack a GGUF v2/v3 file into a 4096-byte-aligned expert-major .emoe archive
/opt/emoe/bin/emoe pack --input-gguf /models/src-model.gguf --output /models/model.emoe
/opt/emoe/bin/emoe verify /models/model.emoe
```

---

## 5. Pinned-Commit Overrides, Dual-Mode `llama-swap` & Service Hardening

`appliance/scripts/03-engines.sh` automatically prepends `/opt/cuda/bin` and the invoking user's `$HOME/.cargo/bin` (handling `SUDO_USER`), exports `CUDA_PATH`/`CUDACXX`/`CMAKE_CUDA_COMPILER` (Arch installs CUDA under `/opt/cuda`), supports raw commit SHAs via `git init && git fetch --depth 1 origin <sha>`, verifies executables before symlinking, and records accurate `built`/`failed`/`skipped` statuses in `/opt/emoe/manifest.json`.

| Engine | Repo Override | Ref / Commit Override |
|---|---|---|
| `llama.cpp` | `LLAMA_CPP_REPO` | `LLAMA_CPP_REF` |
| `xolotl` | `XOLOTL_REPO` | `XOLOTL_REF` |
| `colibri` | `COLIBRI_REPO` | `COLIBRI_REF` |
| `open-jet` | `OPEN_JET_REPO` | `OPEN_JET_REF` |
| `llama-swap` | `LLAMA_SWAP_REPO` | `LLAMA_SWAP_REF` |

Example pinned rebuild:

```bash
sudo LLAMA_CPP_REF=<commit-sha> COLIBRI_REF=<commit-sha> \
  appliance/scripts/03-engines.sh --only llama.cpp,colibri --cuda-arch 89
cat /opt/emoe/manifest.json
```

### Dual-Mode `llama-swap.yaml` & `/etc/emoe/models.env`

`/etc/emoe/llama-swap.yaml` separates two serving modes under `groups.exclusive_gpu` and expands `@EMOE_*@` budgets safely via `launch-backend.sh` from `/etc/emoe/models.env` (`0640 root:emoe`, no `eval`):

- **Mode A (VRAM-resident daily drivers):** `qwen3.8-27b-megakernel` (`open-jet`), `qwen4-35b-a3b` (`llama.cpp --moe-cache-fit`), and `qwen4-35b-a3b-128k` (100K+ long-context with `-c @EMOE_LONG_CTX_SIZE@ -fa on -ctk q8_0 -ctv q8_0`).
- **Mode B (3-tier NVMe MoE streaming):** `deepseek-v4.1-flash-552b` (`xolotl -lm dio`), `deepseek-v4.1-flash-llamacpp` (`llama.cpp --moe-cache-fit -lm dio`), `glm-5.2-744b-colibri`, and `kimi-1t-moe` (`colibri --direct-io --lookahead-prefetch`).

After updating upstream commits, validate flags with `launch-backend.sh --dry-run` (note: `--enable-direct-io` strictly requires `dio`/`direct` alongside `-lm`/`--load-mode`, or `--direct-io` for `colibri`; `--probe-engine-flags` verifies engine-specific flags used in args):

```bash
/opt/emoe/bin/launch-backend.sh \
  --engine llama.cpp \
  --binary /opt/emoe/bin/llama-server \
  --probe-moe-cache-fit \
  --enable-direct-io \
  --probe-engine-flags \
  --dry-run -- --moe-cache-fit -lm dio -fa on -ctk q8_0 -ctv q8_0
```

### Scoped Firewall, Anti-Lockout & Service Ownership (`04-tailscale-systemd.sh`)

`appliance/config/nftables.conf` **never** runs `flush ruleset`; it atomically replaces only `table inet emoe_filter` so Tailscale chains survive, and allows loopback, `tailscale0`, DHCPv4/v6 (`67/68`, `547/546`), and ICMPv6 PMTUD/ND/RA across interfaces.

`04-tailscale-systemd.sh` also:
- Asserts `tailscale status` reports `BackendState=Running` before applying the firewall (unless `--skip-tailscale` or `--dry-run`).
- Accepts optional `--allow-lan-ssh <cidr>` (IPv4 or IPv6 CIDR) for temporary LAN bringup recovery.
- Wraps `systemctl enable` + `systemctl reload-or-restart nftables.service` in a `systemd-run --unit=emoe-nft-rollback --on-active=120` auto-rollback timer.
- Configures `emoe` ownership/permissions: `/models` (`2775 root:emoe`; non-recursive), `/var/lib/emoe-appliance/benchmarks` (`emoe:emoe 0755`), `/var/lib/emoe-appliance/cuda-cache` (`emoe:emoe 0750`, wired to `CUDA_CACHE_PATH` in `llama-swap.service`), and `/etc/emoe/models.env` (`0640 root:emoe`).
- Syncs `telemetry/` and `bench/` into `/opt/emoe/appliance/` excluding `__pycache__` and `*.pyc`.
- Configures `emoe-benchmark.service` with `SupplementaryGroups=video render` and `--emoe-bin ${EMOE_BIN}` (with `EMOE_BIN` env fallback in `python3 -m bench`).

```bash
# Bringup with temporary LAN SSH fallback (remove later by re-running without --allow-lan-ssh)
sudo appliance/scripts/04-tailscale-systemd.sh --allow-lan-ssh 192.168.1.0/24

# After verifying SSH/Tailscale connectivity from a NEW session, disarm the 120s rollback timer:
sudo systemctl stop emoe-nft-rollback.timer && \
  sudo systemctl reset-failed emoe-nft-rollback.timer emoe-nft-rollback.service 2>/dev/null || true

# Verify ownership & CUDA cache permissions for User=emoe
ls -ld /models /var/lib/emoe-appliance/benchmarks /var/lib/emoe-appliance/cuda-cache /etc/emoe/models.env
```

---

## 6. Linux `io_uring`, `O_DIRECT`, CUDA `sm_89` & Day-1 Calibration

```bash
# 1. Verify io_uring is enabled & memlock is unlimited
sysctl kernel.io_uring_disabled     # expect: 0
ulimit -l                           # expect: unlimited (inside service / login shell)

# 2. Verify hugepages (default 0; opt in with --hugepages 2048), swappiness & max_map_count
sysctl vm.swappiness vm.nr_hugepages vm.max_map_count

# 3. Verify Arch CUDA toolkit (/opt/cuda) & sm_89 compilation
export CUDA_PATH="${CUDA_PATH:-/opt/cuda}"
export PATH="${CUDA_PATH}/bin:${PATH}"
nvcc --version
cmake -S engine/cuda -B engine/cuda/build -DEMOE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build engine/cuda/build
ctest --test-dir engine/cuda/build --output-on-failure

# 4. Run Rust CUDA FFI parity tests against libemoe_cuda.a
EMOE_CUDA_BUILD_DIR="$PWD/engine/cuda/build" \
  cargo test --manifest-path engine/Cargo.toml -p emoe-cuda-ffi --features cuda
ldd engine/target/release/emoe 2>/dev/null || true

# 5. Day-1 silicon calibration & real router-trace capture (run before resetting emoe-sim baseline)
/opt/emoe/bin/emoe bench-io --model /models/test-synth.emoe --backend io-uring --queue-depth 64 --pin --verify-crc
/opt/emoe/bin/emoe bench-pcie --json
python3 tools/calibrate_silicon.py --output /var/lib/emoe-appliance/hw-profile.json
python3 tools/capture_router_trace.py --help
```

> Note: Check `emoe-telemetry` scrapes are non-blocking (`CachedGpuProbe` background sampler) and verify `nvidia-smi dmon` PCIe MB/s vs MiB/s units on the installed NVIDIA driver.

---

## 7. Troubleshooting

### `nvidia-smi` shows unexpected VRAM usage or fails
- Check if a display compositor restarted: `systemctl list-units --type=service | grep -E 'hypr|gdm|sddm|greetd|lightdm'`
- Inspect GPU compute/graphics processes: `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`
- Verify kernel and userspace NVIDIA versions match after Arch upgrades: `pacman -Q linux nvidia-open nvidia-utils` (reboot required after driver/kernel updates).

### VRAM does not drain during `llama-swap` model switch
- All models share `groups.exclusive_gpu` in `/etc/emoe/llama-swap.yaml` and launch through `launch-backend.sh`, which waits up to `--wait-timeout-s` for VRAM to drop below `--wait-vram-mib`.
- Inspect stuck child processes: `journalctl -u llama-swap -n 100 --no-pager` and `nvidia-smi`.
- Verify unit teardown settings: `systemctl show llama-swap -p KillMode -p TimeoutStopUSec`.

### `O_DIRECT` returns `EINVAL`
Common causes:
1. **Filesystem lacks `O_DIRECT` support** (e.g., `tmpfs`, some overlay/encrypted mounts). Move `.emoe` and model files to btrfs (`+C`), XFS, or ext4.
2. **Unaligned buffer, offset, or read length.** `.emoe` enforces 4096-byte alignment across header, slab table, slab offsets, and padded sizes. Run `emoe verify <file.emoe>`.
3. **btrfs compression or CoW active on the file.** Check `lsattr` and `btrfs property get /models compression`.

`emoe-io`'s `LinuxDirectIoBackend` logs a warning and falls back to buffered `pread` on `EINVAL` — check logs if throughput unexpectedly drops to page-cache behavior.

### Tailscale HTTPS / `tailscale serve` unreachable
- Check daemon and auth state: `tailscale status`
- Confirm MagicDNS and HTTPS certificates are enabled in your Tailscale admin console.
- Inspect active serve rules: `tailscale serve status`
- Test loopback upstreams directly before debugging Tailscale:
  ```bash
  curl -sf http://127.0.0.1:9108/health
  curl -sf http://127.0.0.1:8080/v1/models
  ```
- Inspect firewall rules (`lo` + `tailscale0` only): `sudo nft list ruleset`
- Check unit logs: `journalctl -u emoe-telemetry -u llama-swap -n 50 --no-pager`

### High CPU / NVMe I/O wait or `RLIMIT_MEMLOCK` failures
- Verify `systemd` unit limits: `systemctl show llama-swap -p LimitMEMLOCK` (expect `infinity`).
- Verify CPU governor: `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` (expect `performance`).
- Verify `udev` NVMe rule applied: `cat /sys/block/nvme0n1/queue/scheduler` (expect `[none]`).
