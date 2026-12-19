#!/usr/bin/env bash
# install.sh: Top-level orchestrator for the RTX 4090 + 128 GB RAM + 2 TB NVMe
# Omarchy inference appliance. Runs steps 00..04 in order with state markers so
# interrupted runs can resume cleanly and re-runs remain idempotent.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "${SCRIPT_DIR}/lib/common.sh"

LOG_TAG="install"
SKIP_LIST=""
ONLY_LIST=""
STORAGE_MODE="btrfs-nocow"
POWER_LIMIT_W=450
FORCE_RERUN=0
EXTRA_ENGINE_ONLY=""
ENABLE_BENCH_TIMER=0

ALL_STEPS=(
    "00-preflight"
    "01-headless-gpu"
    "02-storage-io"
    "03-engines"
    "04-tailscale-systemd"
)

usage() {
    cat <<'EOF'
Usage: appliance/install.sh [OPTIONS]

Orchestrates bare-metal provisioning scripts 00..04 for the RTX 4090 Omarchy
inference appliance.

Options:
  --dry-run                Preview all selected steps without host changes (safe on macOS)
  --skip <csv>             Comma-separated step IDs to skip (e.g. 01-headless-gpu,03-engines)
  --only <csv>             Run only listed step IDs (e.g. 00-preflight,02-storage-io)
  --storage-mode <mode>    Passed to 02-storage-io.sh: btrfs-nocow (default) | dedicated-fs
  --power-limit <watts>    Passed to 01-headless-gpu.sh (150-600, default: 450)
  --engines <csv>          Passed to 03-engines.sh --only <csv>
  --enable-bench-timer     Passed to 04-tailscale-systemd.sh
  --force                  Ignore recorded state markers and re-run selected steps
  -y, --yes                Non-interactive confirmation
  -h, --help               Show this help message

Steps:
  00-preflight          Verify Arch/Omarchy, kernel >=5.15, RTX 4090, RAM, NVMe, Tailscale
  01-headless-gpu       multi-user.target, nvidia-persistenced, power/clock tuning
  02-storage-io         btrfs chattr +C (or XFS/ext4/RAID0), udev, limits, sysctl, hugepages
  03-engines            Build llama.cpp, Xolotl, colibri, open-jet, llama-swap, local emoe
  04-tailscale-systemd  Install systemd units, nftables, tailscale serve HTTPS mappings
EOF
}

parse_common_flags "$@"
if [[ "${SHOW_HELP}" -eq 1 ]]; then
    usage
    exit 0
fi

set -- "${REMAINING_ARGS[@]}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip)
            [[ $# -ge 2 ]] || die "--skip requires comma-separated step IDs"
            SKIP_LIST="$2"
            shift 2
            ;;
        --only)
            [[ $# -ge 2 ]] || die "--only requires comma-separated step IDs"
            ONLY_LIST="$2"
            shift 2
            ;;
        --storage-mode)
            [[ $# -ge 2 ]] || die "--storage-mode requires btrfs-nocow or dedicated-fs"
            STORAGE_MODE="$2"
            shift 2
            ;;
        --power-limit)
            [[ $# -ge 2 ]] || die "--power-limit requires watts"
            POWER_LIMIT_W="$2"
            validate_uint "power-limit" "${POWER_LIMIT_W}" 150 600
            shift 2
            ;;
        --engines)
            [[ $# -ge 2 ]] || die "--engines requires comma-separated engine names"
            EXTRA_ENGINE_ONLY="$2"
            shift 2
            ;;
        --enable-bench-timer)
            ENABLE_BENCH_TIMER=1
            shift
            ;;
        --force)
            FORCE_RERUN=1
            shift
            ;;
        *)
            die "Unknown option: $1 (run with --help)"
            ;;
    esac
done

case "${STORAGE_MODE}" in
    btrfs-nocow|dedicated-fs) ;;
    *) die "Invalid --storage-mode '${STORAGE_MODE}': choose btrfs-nocow or dedicated-fs." ;;
esac

validate_step_list() {
    local label="$1"
    local csv="$2"
    [[ -z "${csv}" ]] && return 0
    local items=() item valid found
    IFS=',' read -r -a items <<< "${csv}"
    for item in "${items[@]}"; do
        found=0
        for valid in "${ALL_STEPS[@]}"; do
            if [[ "${item}" == "${valid}" ]]; then
                found=1
                break
            fi
        done
        if [[ "${found}" -eq 0 ]]; then
            die "Unknown step '${item}' in ${label}. Valid steps: ${ALL_STEPS[*]}"
        fi
    done
}

should_run_step() {
    local step_id="$1"
    if [[ -n "${ONLY_LIST}" ]] && ! csv_contains "${ONLY_LIST}" "${step_id}"; then
        return 1
    fi
    if csv_contains "${SKIP_LIST}" "${step_id}"; then
        return 1
    fi
    return 0
}

run_step_script() {
    local step_id="$1"
    local script_path="${SCRIPT_DIR}/scripts/${step_id}.sh"
    local args=()

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        args+=("--dry-run")
    fi
    if [[ "${ASSUME_YES}" -eq 1 ]]; then
        args+=("--yes")
    fi

    case "${step_id}" in
        01-headless-gpu)
            args+=("--power-limit" "${POWER_LIMIT_W}")
            ;;
        02-storage-io)
            args+=("--storage-mode" "${STORAGE_MODE}")
            ;;
        03-engines)
            if [[ -n "${EXTRA_ENGINE_ONLY}" ]]; then
                args+=("--only" "${EXTRA_ENGINE_ONLY}")
            fi
            ;;
        04-tailscale-systemd)
            if [[ "${ENABLE_BENCH_TIMER}" -eq 1 ]]; then
                args+=("--enable-bench-timer")
            fi
            ;;
    esac

    if [[ "${DRY_RUN}" -eq 0 && "${FORCE_RERUN}" -eq 0 ]] && is_step_done "${step_id}"; then
        log_info "Skipping ${step_id} (already complete: $(step_marker_path "${step_id}"); pass --force to re-run)"
        return 0
    fi

    log_step "=== ${step_id} ==="
    bash "${script_path}" "${args[@]}"
}

main() {
    validate_step_list "--skip" "${SKIP_LIST}"
    validate_step_list "--only" "${ONLY_LIST}"

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        require_linux_unless_dry_run "install.sh"
        require_root_unless_dry_run
    fi

    log_info "Starting rtx4090-nvme-appliance installer (dry_run=${DRY_RUN}, storage_mode=${STORAGE_MODE}, power_limit=${POWER_LIMIT_W}W)"
    local step_id executed=0
    for step_id in "${ALL_STEPS[@]}"; do
        if should_run_step "${step_id}"; then
            run_step_script "${step_id}"
            executed=$((executed + 1))
        else
            log_info "Skipping ${step_id} (filtered by --only/--skip)"
        fi
    done

    if (( executed == 0 )); then
        log_warn "No steps matched the given --only/--skip filters."
    else
        log_ok "Installer finished (${executed} step(s) processed, dry_run=${DRY_RUN})."
    fi
}

main
