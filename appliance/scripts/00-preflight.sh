#!/usr/bin/env bash
# 00-preflight.sh: Verify target host readiness for the RTX 4090 MoE appliance.
# Checks Arch/Omarchy OS, kernel >=5.15, RTX 4090 sm_89 (>=24 GiB VRAM),
# RAM >=112 GiB, NVMe >=1.5 TB (or dual-NVMe RAID0 candidate), and Tailscale.
# Safe in --dry-run on macOS dev machines (reports checks without aborting).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

LOG_TAG="00-preflight"
MIN_RAM_GIB=112
MIN_VRAM_MIB=24000
MIN_NVME_GB=1500
STRICT_MODE=0

usage() {
    cat <<'EOF'
Usage: 00-preflight.sh [OPTIONS]

Checks hardware, OS, kernel, storage, GPU, and Tailscale prerequisites for the
RTX 4090 + 128 GB RAM + 2 TB NVMe Omarchy inference appliance.

Options:
  --min-ram-gib <GiB>    Minimum host RAM threshold (default: 112)
  --min-vram-mib <MiB>   Minimum GPU VRAM threshold (default: 24000)
  --min-nvme-gb <GB>     Minimum NVMe capacity in GB (default: 1500)
  --strict               Fail on warnings as well as errors
  --dry-run              Preview / report-only mode (safe on macOS)
  -y, --yes              Non-interactive mode (accepted for CLI consistency)
  -h, --help             Show this help message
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
        --min-ram-gib)
            [[ $# -ge 2 ]] || die "--min-ram-gib requires a value"
            MIN_RAM_GIB="$2"
            validate_uint "min-ram-gib" "${MIN_RAM_GIB}" 1 4096
            shift 2
            ;;
        --min-vram-mib)
            [[ $# -ge 2 ]] || die "--min-vram-mib requires a value"
            MIN_VRAM_MIB="$2"
            validate_uint "min-vram-mib" "${MIN_VRAM_MIB}" 1024 1048576
            shift 2
            ;;
        --min-nvme-gb)
            [[ $# -ge 2 ]] || die "--min-nvme-gb requires a value"
            MIN_NVME_GB="$2"
            validate_uint "min-nvme-gb" "${MIN_NVME_GB}" 10 100000
            shift 2
            ;;
        --strict)
            STRICT_MODE=1
            shift
            ;;
        *)
            die "Unknown option: $1 (run with --help)"
            ;;
    esac
done

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

record_pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    log_ok "PASS: $*"
}

record_warn() {
    WARN_COUNT=$((WARN_COUNT + 1))
    log_warn "WARN: $*"
}

record_fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    log_error "FAIL: $*"
}

check_os() {
    if is_linux; then
        local os_id="" pretty="" id_like=""
        os_id="$(read_os_release_field "ID" || true)"
        id_like="$(read_os_release_field "ID_LIKE" || true)"
        pretty="$(read_os_release_field "PRETTY_NAME" || true)"
        if [[ "${os_id}" == "arch" || "${os_id}" == "omarchy" || "${id_like}" == *"arch"* ]]; then
            record_pass "OS: ${pretty:-${os_id}} (Arch/Omarchy compatible)"
        else
            record_warn "OS: ${pretty:-unknown} (expected Arch Linux / Omarchy)"
        fi
        if check_kernel_min 5 15; then
            record_pass "Kernel: $(uname -r) (>= 5.15 for mature io_uring + NVMe)"
        else
            record_fail "Kernel: $(uname -r) (< 5.15 required for io_uring support)"
        fi
    else
        record_warn "OS: $(uname -s) $(uname -r) (dev host; target appliance runs Arch/Omarchy Linux >= 5.15)"
    fi
}

check_gpu() {
    if ! have_cmd nvidia-smi; then
        if is_linux; then
            record_fail "nvidia-smi not found (install nvidia-open/nvidia-dkms + nvidia-utils)"
        else
            record_warn "nvidia-smi not available on $(uname -s); RTX 4090 (sm_89, >=24 GiB) check skipped"
        fi
        return 0
    fi

    local gpu_line gpu_name vram_mib compute_cap driver_ver
    gpu_line="$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits | head -n 1 || true)"
    if [[ -z "${gpu_line}" ]]; then
        record_fail "nvidia-smi returned no GPUs"
        return 0
    fi

    IFS=',' read -r gpu_name vram_mib compute_cap driver_ver <<< "${gpu_line}"
    gpu_name="$(printf '%s' "${gpu_name}" | sed 's/^ *//;s/ *$//')"
    vram_mib="$(printf '%s' "${vram_mib}" | tr -cd '0-9')"
    compute_cap="$(printf '%s' "${compute_cap}" | sed 's/^ *//;s/ *$//')"
    driver_ver="$(printf '%s' "${driver_ver}" | sed 's/^ *//;s/ *$//')"

    if [[ "${compute_cap}" == "8.9" ]]; then
        record_pass "GPU: ${gpu_name} (compute_cap=${compute_cap} / sm_89, driver=${driver_ver})"
    else
        record_warn "GPU: ${gpu_name} (compute_cap=${compute_cap:-unknown}; tuned for sm_89 / 8.9 RTX 4090)"
    fi

    if [[ -n "${vram_mib}" ]] && (( vram_mib >= MIN_VRAM_MIB )); then
        record_pass "VRAM: ${vram_mib} MiB (>= ${MIN_VRAM_MIB} MiB)"
    else
        record_fail "VRAM: ${vram_mib:-unknown} MiB (< ${MIN_VRAM_MIB} MiB required)"
    fi

    if is_linux; then
        local link_gen="" link_width="" max_gen="" max_width=""
        link_gen="$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -cd '0-9' || true)"
        link_width="$(nvidia-smi --query-gpu=pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -cd '0-9' || true)"
        max_gen="$(nvidia-smi --query-gpu=pcie.link.gen.max --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -cd '0-9' || true)"
        max_width="$(nvidia-smi --query-gpu=pcie.link.width.max --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -cd '0-9' || true)"
        if [[ -n "${max_gen}" && -n "${max_width}" ]]; then
            if (( max_gen >= 4 && max_width >= 16 )); then
                record_pass "PCIe link max: Gen${max_gen} x${max_width} (~25 GB/s H2D capable)"
            else
                record_warn "PCIe link max: Gen${max_gen} x${max_width} (expected Gen4 x16; check BIOS slot speed/riser)"
            fi
        fi
        if [[ -n "${link_gen}" && -n "${link_width}" ]]; then
            if (( link_gen >= 4 && link_width >= 16 )); then
                record_pass "PCIe link current: Gen${link_gen} x${link_width}"
            else
                record_warn "PCIe link current: Gen${link_gen} x${link_width} (note: idle GPUs may downshift Gen; verify under load)"
            fi
        fi
    fi
}

check_ram() {
    local mem_bytes=0 mem_gib=0
    if is_linux && [[ -r /proc/meminfo ]]; then
        local mem_kib
        mem_kib="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
        mem_bytes=$((mem_kib * 1024))
    elif is_macos && have_cmd sysctl; then
        mem_bytes="$(sysctl -n hw.memsize 2>/dev/null || printf '0')"
    fi

    if (( mem_bytes > 0 )); then
        mem_gib=$((mem_bytes / 1024 / 1024 / 1024))
        if (( mem_gib >= MIN_RAM_GIB )); then
            record_pass "RAM: ${mem_gib} GiB (>= ${MIN_RAM_GIB} GiB)"
        else
            record_fail "RAM: ${mem_gib} GiB (< ${MIN_RAM_GIB} GiB recommended for 128 GB host tier)"
        fi
    else
        record_warn "Unable to determine total system RAM"
    fi
}

check_storage() {
    if is_linux && have_cmd lsblk; then
        local nvme_lines nvme_count=0 max_gb=0 total_gb=0
        local dev_name dev_bytes dev_tran dev_gb
        nvme_lines="$(lsblk -b -dn -o NAME,SIZE,TRAN 2>/dev/null || true)"
        while IFS= read -r line; do
            [[ -z "${line}" ]] && continue
            read -r dev_name dev_bytes dev_tran <<< "${line}"
            if [[ "${dev_tran:-}" == "nvme" || "${dev_name}" == nvme* ]]; then
                dev_gb=$((dev_bytes / 1000 / 1000 / 1000))
                nvme_count=$((nvme_count + 1))
                total_gb=$((total_gb + dev_gb))
                if (( dev_gb > max_gb )); then
                    max_gb="${dev_gb}"
                fi
                log_info "Detected NVMe device: /dev/${dev_name} (${dev_gb} GB)"
            fi
        done <<< "${nvme_lines}"

        if (( nvme_count == 0 )); then
            record_fail "No NVMe block devices detected via lsblk"
        elif (( nvme_count >= 2 && total_gb >= MIN_NVME_GB )); then
            record_pass "Storage: ${nvme_count} NVMe devices (${total_gb} GB combined; dual-NVMe RAID0 striping supported)"
        elif (( max_gb >= MIN_NVME_GB )); then
            record_pass "Storage: NVMe device with ${max_gb} GB (>= ${MIN_NVME_GB} GB)"
        else
            record_fail "Storage: largest NVMe is ${max_gb} GB (combined ${total_gb} GB < ${MIN_NVME_GB} GB)"
        fi

        if have_cmd findmnt; then
            local target_path="${MODELS_DIR}"
            if [[ ! -e "${target_path}" ]]; then
                target_path="/"
            fi
            local fs_type
            fs_type="$(findmnt -no FSTYPE --target "${target_path}" 2>/dev/null || true)"
            if [[ -n "${fs_type}" ]]; then
                log_info "Filesystem backing ${target_path}: ${fs_type}"
            fi
            if [[ "${fs_type}" == "btrfs" && -d "${MODELS_DIR}" ]]; then
                if have_cmd lsattr; then
                    local attrs=""
                    attrs="$(lsattr -d "${MODELS_DIR}" 2>/dev/null | awk '{print $1}' || true)"
                    if [[ "${attrs}" == *C* ]]; then
                        record_pass "btrfs No_COW (+C) set on ${MODELS_DIR}"
                    else
                        record_warn "btrfs No_COW (+C) NOT set on ${MODELS_DIR} (run 02-storage-io.sh before downloading models)"
                    fi
                fi
                if have_cmd btrfs; then
                    local comp=""
                    comp="$(btrfs property get "${MODELS_DIR}" compression 2>/dev/null || true)"
                    if [[ -n "${comp}" && "${comp}" != *"none"* && "${comp}" == *"compression="* ]]; then
                        record_warn "btrfs compression active on ${MODELS_DIR} (${comp}); disables O_DIRECT efficiency"
                    elif [[ -n "${comp}" ]]; then
                        record_pass "btrfs compression disabled on ${MODELS_DIR} (${comp})"
                    fi
                fi
            fi
        fi
    elif is_macos && have_cmd df; then
        local avail_kib avail_gb
        avail_kib="$(df -k "${MODELS_DIR}" 2>/dev/null | awk 'NR==2 {print $4}' || df -k / | awk 'NR==2 {print $4}')"
        avail_gb=$((avail_kib / 1000 / 1000))
        record_warn "NVMe lsblk check skipped on macOS (available space on / is ~${avail_gb} GB)"
    else
        record_warn "No lsblk available; NVMe capacity check skipped"
    fi
}

check_tailscale() {
    if ! have_cmd tailscale; then
        record_warn "tailscale CLI not found (install tailscale and run 'sudo tailscale up' before 04-tailscale-systemd.sh)"
        return 0
    fi
    if [[ "${DRY_RUN}" -eq 1 ]] && ! is_linux; then
        record_pass "Tailscale CLI present: $(command -v tailscale) (status check skipped on macOS --dry-run)"
        return 0
    fi
    local ts_state=""
    if have_cmd jq; then
        ts_state="$(tailscale status --json 2>/dev/null | jq -r '.BackendState // empty' || true)"
    else
        ts_state="$(tailscale status 2>/dev/null | head -n 1 || true)"
    fi
    if [[ "${ts_state}" == "Running" ]]; then
        record_pass "Tailscale: connected (BackendState=Running)"
    elif [[ -n "${ts_state}" ]]; then
        record_warn "Tailscale: detected (${ts_state}); run 'sudo tailscale up' before serving HTTPS"
    else
        record_warn "Tailscale: CLI installed, daemon status unavailable"
    fi
}

check_kernel_runtime_limits() {
    if ! is_linux; then
        log_info "Skipping kernel.io_uring_disabled and ulimit -l checks on $(uname -s)"
        return 0
    fi
    local uring_disabled=""
    if [[ -r /proc/sys/kernel/io_uring_disabled ]]; then
        uring_disabled="$(tr -cd '0-9' < /proc/sys/kernel/io_uring_disabled || true)"
    elif have_cmd sysctl; then
        uring_disabled="$(sysctl -n kernel.io_uring_disabled 2>/dev/null | tr -cd '0-9' || true)"
    fi
    if [[ "${uring_disabled}" == "0" ]]; then
        record_pass "kernel.io_uring_disabled=0 (io_uring enabled)"
    elif [[ -n "${uring_disabled}" ]]; then
        record_fail "kernel.io_uring_disabled=${uring_disabled} (must be 0 for io_uring; run 02-storage-io.sh)"
    else
        record_warn "kernel.io_uring_disabled unreadable (verify kernel supports io_uring)"
    fi

    local memlock_lim=""
    memlock_lim="$(ulimit -l 2>/dev/null || true)"
    if [[ "${memlock_lim}" == "unlimited" ]]; then
        record_pass "ulimit -l (memlock): unlimited"
    else
        record_warn "ulimit -l (memlock): ${memlock_lim:-unknown} (systemd units set LimitMEMLOCK=infinity; re-login after 99-emoe-limits.conf)"
    fi
}

check_toolchains() {
    local tool
    for tool in python3 git bash; do
        if have_cmd "${tool}"; then
            record_pass "Tool present: ${tool} ($(command -v "${tool}"))"
        else
            record_fail "Required tool missing: ${tool}"
        fi
    done
    for tool in cargo cmake nvcc nft; do
        if have_cmd "${tool}"; then
            log_info "Optional/build tool present: ${tool} ($(command -v "${tool}"))"
        else
            log_info "Optional/build tool absent: ${tool}"
        fi
    done

    # Arch Linux installs CUDA under /opt/cuda rather than /usr/local/cuda.
    local arch_nvcc="/opt/cuda/bin/nvcc"
    local arch_lib64="/opt/cuda/lib64"
    if [[ -x "${arch_nvcc}" ]]; then
        record_pass "Arch CUDA compiler present: ${arch_nvcc}"
    elif is_linux; then
        record_warn "Arch CUDA compiler absent at ${arch_nvcc} (install 'cuda' package before building sm_89 engines)"
    else
        log_info "Arch CUDA compiler path ${arch_nvcc} not expected on $(uname -s)"
    fi
    if [[ -d "${arch_lib64}" ]]; then
        record_pass "Arch CUDA runtime libs present: ${arch_lib64}"
    elif is_linux; then
        record_warn "Arch CUDA lib64 absent at ${arch_lib64} (verify CUDA_PATH / /opt/cuda/lib64)"
    fi
    if [[ -n "${CUDA_PATH:-}" ]]; then
        log_info "CUDA_PATH=${CUDA_PATH}"
    elif [[ -d "/opt/cuda" ]]; then
        record_warn "CUDA_PATH is unset (recommended on Arch: export CUDA_PATH=/opt/cuda)"
    elif [[ -d "/usr/local/cuda" ]]; then
        log_info "CUDA toolkit detected at /usr/local/cuda (CUDA_PATH unset)"
    fi
}

main() {
    log_step "Running preflight checks (dry_run=${DRY_RUN}, strict=${STRICT_MODE})"
    check_os
    check_gpu
    check_ram
    check_storage
    check_kernel_runtime_limits
    check_tailscale
    check_toolchains

    log_info "Preflight summary: ${PASS_COUNT} passed, ${WARN_COUNT} warnings, ${FAIL_COUNT} failed"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_ok "Preflight completed in --dry-run mode."
        exit 0
    fi
    if (( FAIL_COUNT > 0 )); then
        die "Preflight failed with ${FAIL_COUNT} error(s)."
    fi
    if (( STRICT_MODE == 1 && WARN_COUNT > 0 )); then
        die "Preflight failed in --strict mode due to ${WARN_COUNT} warning(s)."
    fi
    mark_step_done "00-preflight"
    log_ok "Preflight passed."
}

main
