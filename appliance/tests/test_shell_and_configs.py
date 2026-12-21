"""Tests for appliance shell scripts, llama-swap YAML, systemd units, and OS configs."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

APPLIANCE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = APPLIANCE_DIR / "scripts"
LIB_DIR = APPLIANCE_DIR / "lib"
CONFIG_DIR = APPLIANCE_DIR / "config"
SYSTEMD_DIR = APPLIANCE_DIR / "systemd"

EXPECTED_MODELS = {
    "qwen3.8-27b-megakernel",
    "qwen4-35b-a3b",
    "qwen4-35b-a3b-128k",
    "deepseek-v4.1-flash-552b",
    "deepseek-v4.1-flash-llamacpp",
    "glm-5.2-744b-colibri",
    "kimi-1t-moe",
}


def _all_shell_scripts() -> list[Path]:
    return sorted(
        [APPLIANCE_DIR / "install.sh", *LIB_DIR.glob("*.sh"), *SCRIPTS_DIR.glob("*.sh")]
    )


def test_shell_scripts_executable_bits() -> None:
    executables = [APPLIANCE_DIR / "install.sh", *sorted(SCRIPTS_DIR.glob("*.sh"))]
    assert len(executables) == 7
    for script in executables:
        mode = script.stat().st_mode
        assert mode & stat.S_IXUSR, f"Missing executable bit on {script}"


@pytest.mark.parametrize("script", _all_shell_scripts(), ids=lambda p: p.name)
def test_bash_syntax_valid(script: Path) -> None:
    proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed for {script}:\n{proc.stderr}"


def test_install_dry_run_and_filters() -> None:
    proc = subprocess.run(
        [str(APPLIANCE_DIR / "install.sh"), "--dry-run", "--power-limit", "350"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "00-preflight" in proc.stderr
    assert "04-tailscale-systemd" in proc.stderr
    assert "350" in proc.stderr

    filtered = subprocess.run(
        [
            str(APPLIANCE_DIR / "install.sh"),
            "--dry-run",
            "--only",
            "02-storage-io,03-engines",
            "--storage-mode",
            "btrfs-nocow",
            "--engines",
            "llama.cpp,emoe",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert filtered.returncode == 0, filtered.stderr
    assert "02-storage-io" in filtered.stderr
    assert "03-engines" in filtered.stderr
    assert "=== 01-headless-gpu ===" not in filtered.stderr
    assert "manifest.json" in filtered.stderr


@pytest.mark.parametrize(
    ("script_name", "extra_args"),
    [
        ("00-preflight.sh", ["--dry-run"]),
        ("01-headless-gpu.sh", ["--dry-run", "--power-limit", "400", "--lock-gpu-clock", "2100,2520"]),
        ("02-storage-io.sh", ["--dry-run", "--storage-mode", "btrfs-nocow"]),
        (
            "02-storage-io.sh",
            ["--dry-run", "--storage-mode", "dedicated-fs", "--raid0-devices", "/dev/nvme1n1,/dev/nvme2n1", "--fs", "xfs"],
        ),
        ("03-engines.sh", ["--dry-run", "--only", "llama.cpp,colibri,emoe"]),
        ("04-tailscale-systemd.sh", ["--dry-run"]),
        ("04-tailscale-systemd.sh", ["--dry-run", "--allow-lan-ssh", "192.168.1.0/24"]),
        ("04-tailscale-systemd.sh", ["--dry-run", "--allow-lan-ssh", "fd00::/64"]),
        ("launch-backend.sh", ["--dry-run", "--engine", "llama.cpp", "--binary", "/opt/emoe/bin/llama-server", "--", "-c", "16384"]),
    ],
)
def test_individual_scripts_dry_run(script_name: str, extra_args: list[str]) -> None:
    proc = subprocess.run(
        [str(SCRIPTS_DIR / script_name), *extra_args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\n{proc.stderr}"


@pytest.mark.parametrize("bad_cidr", ["not-a-cidr", "192.168.1.1", "999.0.0.0/24"])
def test_04_tailscale_rejects_invalid_lan_ssh_cidr(bad_cidr: str) -> None:
    proc = subprocess.run(
        [str(SCRIPTS_DIR / "04-tailscale-systemd.sh"), "--dry-run", "--allow-lan-ssh", bad_cidr],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--allow-lan-ssh" in proc.stderr


def test_hardened_storage_preflight_gpu_engines_and_tailscale_invariants() -> None:
    preflight = (SCRIPTS_DIR / "00-preflight.sh").read_text(encoding="utf-8")
    assert "pcie.link.gen.max" in preflight
    assert "pcie.link.width.max" in preflight
    assert "kernel.io_uring_disabled" in preflight
    assert "ulimit -l" in preflight
    assert "btrfs property get" in preflight
    assert "/opt/cuda/bin/nvcc" in preflight
    assert "/opt/cuda/lib64" in preflight
    assert "CUDA_PATH" in preflight

    headless = (SCRIPTS_DIR / "01-headless-gpu.sh").read_text(encoding="utf-8")
    assert "emoe-thermal-watchdog.service" in headless
    assert "emoe-thermal-watchdog.timer" in headless
    assert "mkinitcpio -P" in headless

    storage = (SCRIPTS_DIR / "02-storage-io.sh").read_text(encoding="utf-8")
    assert "RAID_CHUNK_KB=512" in storage
    assert 'su=${RAID_CHUNK_KB}k,sw=${raid_stripe_width}' in storage
    assert "--chunk=\"${RAID_CHUNK_KB}K\"" in storage
    assert "data=ordered" in storage
    assert "data=writeback" not in storage
    assert "scan > /etc/mdadm.conf" not in storage
    assert ">> /etc/mdadm.conf" in storage
    assert not any(
        " > /etc/mdadm.conf" in line and ">> /etc/mdadm.conf" not in line
        for line in storage.splitlines()
    )
    assert "assert_device_safe_to_format" in storage
    assert 'if [[ -z "${fs_type}" ]]; then' in storage
    assert "btrfs property get" in storage
    assert "HUGEPAGES_2M=0" in storage
    assert "--confirm-format" in storage
    assert "Refusing destructive format without explicit --confirm-format flag." in storage

    engines = (SCRIPTS_DIR / "03-engines.sh").read_text(encoding="utf-8")
    assert "SUDO_USER" in engines
    assert "/opt/cuda/bin" in engines
    assert "CUDACXX" in engines
    assert "CMAKE_CUDA_COMPILER" in engines
    assert "is_commit_sha" in engines
    assert "planned_or_built" not in engines
    assert "2>/dev/null || true" not in engines.split("link_verified_binary", 1)[1].split("write_manifest", 1)[0]

    ts_script = (SCRIPTS_DIR / "04-tailscale-systemd.sh").read_text(encoding="utf-8")
    assert "assert_tailscale_running" in ts_script
    assert "systemd-run --unit=" in ts_script
    assert "ROLLBACK_SECONDS=120" in ts_script
    assert "systemctl reload-or-restart nftables.service" in ts_script
    assert "systemctl enable --now nftables.service" not in ts_script
    assert "cuda-cache" in ts_script
    assert "exclude='__pycache__'" in ts_script
    assert "0640" in ts_script
    assert 'chgrp "${EMOE_GROUP}" "${MODELS_DIR}"' in ts_script

    # Confirm dry-run output emits expected hardened geometry and disarm instructions.
    raid_dry = subprocess.run(
        [
            str(SCRIPTS_DIR / "02-storage-io.sh"),
            "--dry-run",
            "--storage-mode",
            "dedicated-fs",
            "--raid0-devices",
            "/dev/nvme1n1,/dev/nvme2n1",
            "--fs",
            "xfs",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert raid_dry.returncode == 0, raid_dry.stderr
    assert "--chunk=512K" in raid_dry.stderr
    assert "-d su=512k,sw=2" in raid_dry.stderr

    ext4_dry = subprocess.run(
        [
            str(SCRIPTS_DIR / "02-storage-io.sh"),
            "--dry-run",
            "--storage-mode",
            "dedicated-fs",
            "--device",
            "/dev/nvme1n1",
            "--fs",
            "ext4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ext4_dry.returncode == 0, ext4_dry.stderr
    assert "data=ordered" in ext4_dry.stderr
    assert "data=writeback" not in ext4_dry.stderr

    ts_dry = subprocess.run(
        [str(SCRIPTS_DIR / "04-tailscale-systemd.sh"), "--dry-run", "--allow-lan-ssh", "192.168.1.0/24"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ts_dry.returncode == 0, ts_dry.stderr
    assert "emoe-nft-rollback" in ts_dry.stderr
    assert "reload-or-restart nftables.service" in ts_dry.stderr


def test_launch_backend_help_probing(tmp_path: Path) -> None:
    good_bin = tmp_path / "good-server"
    good_bin.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"--help\" ]]; then\n"
        "  echo '  --moe-cache-fit  auto fit MoE cache'\n"
        "  echo '  -lm, --load-mode [mmap|dio]'\n"
        "  exit 0\n"
        "fi\n"
        "printf 'DIO=%s ARGS=%s\\n' \"${LLAMA_MOE_CACHE_DIRECT_IO:-0}\" \"$*\"\n",
        encoding="utf-8",
    )
    os.chmod(good_bin, 0o755)

    ok_proc = subprocess.run(
        [
            str(SCRIPTS_DIR / "launch-backend.sh"),
            "--engine",
            "llama.cpp",
            "--binary",
            str(good_bin),
            "--probe-moe-cache-fit",
            "--enable-direct-io",
            "--",
            "-m",
            "model.gguf",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert "DIO=1 ARGS=-m model.gguf" in ok_proc.stdout

    drift_bin = tmp_path / "drift-server"
    drift_bin.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'no moe cache flag here'\n",
        encoding="utf-8",
    )
    os.chmod(drift_bin, 0o755)

    bad_proc = subprocess.run(
        [
            str(SCRIPTS_DIR / "launch-backend.sh"),
            "--engine",
            "llama.cpp",
            "--binary",
            str(drift_bin),
            "--probe-moe-cache-fit",
            "--",
            "-m",
            "model.gguf",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "Upstream flag drift" in bad_proc.stderr

    # Regression test for launch-backend.sh regex bug: bare --load-mode WITHOUT dio/direct MUST fail.
    no_dio_bin = tmp_path / "no-dio-server"
    no_dio_bin.write_text(
        "#!/usr/bin/env bash\n"
        "echo '  --load-mode [mmap|mlock]  choose load mode'\n",
        encoding="utf-8",
    )
    os.chmod(no_dio_bin, 0o755)

    no_dio_proc = subprocess.run(
        [
            str(SCRIPTS_DIR / "launch-backend.sh"),
            "--engine",
            "llama.cpp",
            "--binary",
            str(no_dio_bin),
            "--enable-direct-io",
            "--",
            "-lm",
            "dio",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_dio_proc.returncode != 0
    assert "Upstream flag drift" in no_dio_proc.stderr

    # Engine-specific probe + @EMOE_*@ placeholder expansion (colibri).
    colibri_bin = tmp_path / "colibri-server"
    colibri_bin.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"${1:-}\" == \"--help\" ]]; then\n"
        "  echo '  --direct-io  O_DIRECT reads'\n"
        "  echo '  --lookahead-prefetch  lookahead'\n"
        "  echo '  --ram-budget-gb N'\n"
        "  echo '  --vram-budget-gb N'\n"
        "  exit 0\n"
        "fi\n"
        "printf 'ARGS=%s\\n' \"$*\"\n",
        encoding="utf-8",
    )
    os.chmod(colibri_bin, 0o755)

    colibri_ok = subprocess.run(
        [
            str(SCRIPTS_DIR / "launch-backend.sh"),
            "--engine",
            "colibri",
            "--binary",
            str(colibri_bin),
            "--enable-direct-io",
            "--probe-engine-flags",
            "--",
            "--direct-io",
            "--lookahead-prefetch",
            "--ram-budget-gb",
            "@EMOE_RAM_BUDGET_GIB@",
            "--vram-budget-gb",
            "@EMOE_VRAM_BUDGET_GIB@",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert colibri_ok.returncode == 0, colibri_ok.stderr
    assert "--ram-budget-gb 104 --vram-budget-gb 21" in colibri_ok.stdout

    # Drift detection for colibri missing --lookahead-prefetch.
    colibri_drift = tmp_path / "colibri-drift"
    colibri_drift.write_text(
        "#!/usr/bin/env bash\n"
        "echo '  --direct-io'\n",
        encoding="utf-8",
    )
    os.chmod(colibri_drift, 0o755)

    colibri_bad = subprocess.run(
        [
            str(SCRIPTS_DIR / "launch-backend.sh"),
            "--engine",
            "colibri",
            "--binary",
            str(colibri_drift),
            "--enable-direct-io",
            "--probe-engine-flags",
            "--",
            "--direct-io",
            "--lookahead-prefetch",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert colibri_bad.returncode != 0
    assert "--lookahead-prefetch" in colibri_bad.stderr


def test_llama_swap_yaml_schema() -> None:
    data = yaml.safe_load((CONFIG_DIR / "llama-swap.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert "groups" in data and "exclusive_gpu" in data["groups"]
    group = data["groups"]["exclusive_gpu"]
    assert group["exclusive"] is True
    assert group["swap"] is True
    assert set(group["members"]) == EXPECTED_MODELS

    models = data["models"]
    assert set(models.keys()) == EXPECTED_MODELS
    for model_id, cfg in models.items():
        assert cfg["proxy"] == "http://127.0.0.1:${PORT}", model_id
        assert cfg["checkEndpoint"] == "/health", model_id
        assert "/opt/emoe/bin/launch-backend.sh" in cfg["cmd"], model_id
        assert "--probe-engine-flags" in cfg["cmd"], model_id

    long_ctx = models["qwen4-35b-a3b-128k"]
    assert "-ctk @EMOE_LONG_CTX_KV_TYPE@" in long_ctx["cmd"]
    assert "-ctv @EMOE_LONG_CTX_KV_TYPE@" in long_ctx["cmd"]
    assert "-c @EMOE_LONG_CTX_SIZE@" in long_ctx["cmd"]


def test_systemd_units_invariants() -> None:
    expected_units = {
        "rtx4090-tuning.service",
        "llama-swap.service",
        "emoe-telemetry.service",
        "emoe-thermal-watchdog.service",
        "emoe-thermal-watchdog.timer",
        "emoe-benchmark.service",
        "emoe-benchmark.timer",
    }
    actual_units = {p.name for p in SYSTEMD_DIR.iterdir() if p.is_file()}
    assert actual_units == expected_units

    llama_swap = (SYSTEMD_DIR / "llama-swap.service").read_text(encoding="utf-8")
    assert "LimitMEMLOCK=infinity" in llama_swap
    assert "CPUSchedulingPolicy=" in llama_swap
    assert "Restart=on-failure" in llama_swap
    assert "KillMode=control-group" in llama_swap
    assert "CUDA_CACHE_PATH=/var/lib/emoe-appliance/cuda-cache" in llama_swap
    assert "nvidia-smi" in llama_swap

    telemetry = (SYSTEMD_DIR / "emoe-telemetry.service").read_text(encoding="utf-8")
    assert "--host 127.0.0.1 --port 9108" in telemetry
    assert "ProtectSystem=strict" in telemetry
    assert "NoNewPrivileges=true" in telemetry
    assert "PrivateTmp=true" in telemetry

    bench_unit = (SYSTEMD_DIR / "emoe-benchmark.service").read_text(encoding="utf-8")
    assert "SupplementaryGroups=video render" in bench_unit
    assert "--emoe-bin" in bench_unit

    wd_timer = (SYSTEMD_DIR / "emoe-thermal-watchdog.timer").read_text(encoding="utf-8")
    assert "Unit=emoe-thermal-watchdog.service" in wd_timer

    timer = (SYSTEMD_DIR / "emoe-benchmark.timer").read_text(encoding="utf-8")
    assert "OnCalendar=" in timer
    assert "Unit=emoe-benchmark.service" in timer


def test_os_tuning_configs_present_and_sane() -> None:
    udev = (CONFIG_DIR / "60-nvme-scheduler.rules").read_text(encoding="utf-8")
    assert 'ATTR{queue/scheduler}="none"' in udev
    assert "nvme[0-9]*n[0-9]*" in udev

    sysctl = (CONFIG_DIR / "99-emoe-inference.conf").read_text(encoding="utf-8")
    assert "vm.swappiness = 1" in sysctl
    assert "kernel.io_uring_disabled = 0" in sysctl
    assert "vm.nr_hugepages = 0" in sysctl
    assert "vm.max_map_count =" in sysctl
    assert "99-emoe-zz-hugepages.conf" in sysctl
    assert "99-emoe-zz-hugepages.conf" > "99-emoe-inference.conf"

    storage_script = (SCRIPTS_DIR / "02-storage-io.sh").read_text(encoding="utf-8")
    assert "/etc/sysctl.d/99-emoe-zz-hugepages.conf" in storage_script

    limits = (CONFIG_DIR / "99-emoe-limits.conf").read_text(encoding="utf-8")
    assert "memlock" in limits and "unlimited" in limits
    assert "nofile" in limits and "1048576" in limits

    nft = (CONFIG_DIR / "nftables.conf").read_text(encoding="utf-8")
    nft_code = "\n".join(line for line in nft.splitlines() if not line.lstrip().startswith("#"))
    assert "flush ruleset" not in nft_code
    assert "table inet emoe_filter" in nft_code
    assert "delete table inet emoe_filter" in nft_code
    assert "policy drop;" in nft_code
    assert 'iif "lo" accept' in nft_code
    assert 'iifname "tailscale0"' in nft_code
    assert "udp sport 547 udp dport 546 accept" in nft_code
    assert "packet-too-big" in nft_code
    assert "destination-unreachable" in nft_code
    assert "time-exceeded" in nft_code
    assert "nd-neighbor-solicit" in nft_code
    assert "nd-neighbor-advert" in nft_code
    assert "nd-router-advert" in nft_code
    assert 'iifname "tailscale0" icmpv6 type { echo-request, nd-neighbor-solicit' not in nft_code

    env_example = (CONFIG_DIR / "models.env.example").read_text(encoding="utf-8")
    assert "LLAMA_MOE_CACHE_DIRECT_IO=1" in env_example
    assert "STRATA_EXPERT_KEEP=" in env_example
    assert "EMOE_LONG_CTX_SIZE=131072" in env_example
    assert "EMOE_LONG_CTX_KV_TYPE=q8_0" in env_example
    assert "CUDA_CACHE_PATH=/var/lib/emoe-appliance/cuda-cache" in env_example
    assert sys.version_info >= (3, 10)
