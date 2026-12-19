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


def test_dedicated_fs_refuses_without_confirm_format_on_linux_note() -> None:
    script_text = (SCRIPTS_DIR / "02-storage-io.sh").read_text(encoding="utf-8")
    assert "--confirm-format" in script_text
    assert "Refusing destructive format without explicit --confirm-format flag." in script_text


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


def test_systemd_units_invariants() -> None:
    expected_units = {
        "rtx4090-tuning.service",
        "llama-swap.service",
        "emoe-telemetry.service",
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
    assert "nvidia-smi" in llama_swap

    telemetry = (SYSTEMD_DIR / "emoe-telemetry.service").read_text(encoding="utf-8")
    assert "--host 127.0.0.1 --port 9108" in telemetry
    assert "ProtectSystem=strict" in telemetry
    assert "NoNewPrivileges=true" in telemetry
    assert "PrivateTmp=true" in telemetry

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
    assert "vm.nr_hugepages =" in sysctl
    assert "vm.max_map_count =" in sysctl
    assert "99-emoe-zz-hugepages.conf" in sysctl
    assert "99-emoe-zz-hugepages.conf" > "99-emoe-inference.conf"

    storage_script = (SCRIPTS_DIR / "02-storage-io.sh").read_text(encoding="utf-8")
    assert "/etc/sysctl.d/99-emoe-zz-hugepages.conf" in storage_script

    limits = (CONFIG_DIR / "99-emoe-limits.conf").read_text(encoding="utf-8")
    assert "memlock" in limits and "unlimited" in limits
    assert "nofile" in limits and "1048576" in limits

    nft = (CONFIG_DIR / "nftables.conf").read_text(encoding="utf-8")
    assert "policy drop;" in nft
    assert 'iif "lo" accept' in nft
    assert 'iifname "tailscale0"' in nft

    env_example = (CONFIG_DIR / "models.env.example").read_text(encoding="utf-8")
    assert "LLAMA_MOE_CACHE_DIRECT_IO=1" in env_example
    assert "STRATA_EXPERT_KEEP=" in env_example
    assert sys.version_info >= (3, 10)
