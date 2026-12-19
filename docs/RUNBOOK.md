# Omarchy Appliance & Tiered MoE Operations Runbook

Operational procedures, bring-up verification checklists, rollback steps, and troubleshooting for the RTX 4090 + 128 GB RAM + 2 TB NVMe appliance.

---

## 1. Hardware, BIOS & PCIe 4.0 x16 Checks

Before installing software, verify BIOS settings:

- **Above 4G Decoding:** `Enabled`
- **Resizable BAR (Re-Size BAR Support):** `Enabled`
- **PCIe Link Speed (GPU slot):** `Gen4` (avoid `Auto` if riser cables cause link downgrade)
- **IOMMU / C-states:** Leave defaults unless tuning latency; confirm CPU boost clocks engage under load.
- **NVMe Slot Placement:** Install primary model NVMe directly on CPU-attached PCIe 4.0/5.0 x4 lanes rather than chipset-shared lanes when possible.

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

> Note: PCIe links may downshift to Gen1/Gen2 when idle. Check `LnkSta` during an active GPU workload.

---

## 2. Headless Target Setup & Rollback

`appliance/scripts/01-headless-gpu.sh` switches the default boot target to `multi-user.target`, disables display managers (unless `--keep-display-manager` is passed), enables `nvidia-persistenced`, and writes `/etc/emoe/gpu.env`, `/etc/emoe/thermal-watchdog.txt`, and `/opt/emoe/bin/apply-rtx4090-tuning.sh`.

Optional flags:

```bash
# Example: cap power to 350 W (~97% perf, cooler/quieter) with explicit thermal thresholds
sudo appliance/scripts/01-headless-gpu.sh \
  --power-limit 350 \
  --lock-gpu-clock 2100,2520 \
  --thermal-warn-c 80 \
  --thermal-abort-c 86
```

**Verify headless state:**

```bash
systemctl get-default          # expect: multi-user.target
nvidia-smi                     # expect: ~0-20 MiB VRAM used when idle
systemctl status nvidia-persistenced --no-pager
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

### 3.1 Default: Non-Destructive btrfs `chattr +C`

Omarchy ships with btrfs by default. CoW fragmentation degrades direct random reads of MoE expert slabs, so `02-storage-io.sh --storage-mode btrfs-nocow` creates `/models` and sets `chattr +C` **before** any files are written:

```bash
# Verify NOCOW attribute ('C' flag MUST appear on directory and new files)
lsattr -d /models
lsattr /models/*.emoe 2>/dev/null | head -n 10
```

> Files copied *before* `chattr +C` retain CoW. Recreate them via `cp --reflink=never` into `/models`, verify `lsattr`, then delete the old copy.

### 3.2 Dedicated XFS / ext4 Partition (`noatime`)

Destructive opt-in mode — verify target device carefully:

```bash
sudo appliance/scripts/02-storage-io.sh \
  --storage-mode dedicated-fs \
  --fs xfs \
  --device /dev/nvme1n1p1 \
  --confirm-format
```

Verify mount options and NVMe scheduler:

```bash
findmnt -o TARGET,SOURCE,FSTYPE,OPTIONS /models   # expect xfs/ext4 with noatime
cat /sys/block/nvme0n1/queue/scheduler            # expect [none]
```

### 3.3 Dual-NVMe `mdadm` RAID0 Recipe

Automated via `02-storage-io.sh` (requires `--confirm-format`, defaults to `--raid-dev /dev/md/emoe-models`):

```bash
sudo appliance/scripts/02-storage-io.sh \
  --storage-mode dedicated-fs \
  --fs xfs \
  --raid0-devices /dev/nvme1n1,/dev/nvme2n1 \
  --raid-dev /dev/md/emoe-models \
  --confirm-format
```

Or manually (for ~14 GB/s sustained reads across two identical Gen4 NVMe drives):

```bash
# 1. Confirm target devices are EMPTY and not mounted/boot disks!
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS,MODEL

# 2. Create RAID0 array (512 KiB chunk aligns well with multi-MB expert slabs)
sudo mdadm --create /dev/md/emoe-models \
  --level=0 \
  --raid-devices=2 \
  --chunk=512 \
  /dev/nvme1n1 /dev/nvme2n1

# 3. Format XFS aligned to stripe geometry & mount with noatime
sudo mkfs.xfs -f -d su=512k,sw=2 /dev/md/emoe-models
sudo mkdir -p /models
sudo mount -o noatime /dev/md/emoe-models /models

# 4. Persist mdadm config and fstab entry
sudo mdadm --detail --scan | sudo tee -a /etc/mdadm.conf
UUID=$(sudo blkid -s UUID -o value /dev/md/emoe-models)
echo "UUID=${UUID} /models xfs noatime,nofail 0 2" | sudo tee -a /etc/fstab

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

## 5. Pinned-Commit Overrides for Upstream Engines

`appliance/scripts/03-engines.sh` writes installed engines and versions to `/opt/emoe/manifest.json` and supports pinning repository URLs and git refs via environment variables:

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

After updating upstream commits, validate flags with `launch-backend.sh --dry-run` before switching live traffic:

```bash
/opt/emoe/bin/launch-backend.sh \
  --engine llama.cpp \
  --binary /opt/emoe/bin/llama-server \
  --probe-moe-cache-fit \
  --enable-direct-io \
  --dry-run -- --moe-cache-fit -lm dio
```

---

## 6. Linux `io_uring`, `O_DIRECT` & CUDA `sm_89` Bring-Up Checks

```bash
# 1. Verify io_uring is enabled & memlock is unlimited
sysctl kernel.io_uring_disabled     # expect: 0
ulimit -l                           # expect: unlimited (inside service / login shell)

# 2. Verify hugepages (default 2048 x 2 MiB = 4 GiB), swappiness & max_map_count
sysctl vm.swappiness vm.nr_hugepages vm.max_map_count

# 3. Verify CUDA toolkit & sm_89 compilation
nvcc --version
cmake -S engine/cuda -B engine/cuda/build -DEMOE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build engine/cuda/build
ctest --test-dir engine/cuda/build --output-on-failure

# 4. Run Rust CUDA FFI parity tests against libemoe_cuda.a
EMOE_CUDA_BUILD_DIR="$PWD/engine/cuda/build" \
  cargo test --manifest-path engine/Cargo.toml -p emoe-cuda-ffi --features cuda
```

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
