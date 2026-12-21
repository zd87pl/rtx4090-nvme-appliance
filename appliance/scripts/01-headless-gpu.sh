#!/usr/bin/env bash
# 01-headless-gpu.sh: Configure headless multi-user.target (keeps Hyprland off
# the RTX 4090 so 100% of 24 GB VRAM is free), enable nvidia-persistenced, set
# power limit (default 450 W), optional graphics clock lock, and install a
# thermal-safety guidance helper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

LOG_TAG="01-headless-gpu"
POWER_LIMIT_W=450
LOCK_GPU_CLOCK=""
THERMAL_WARN_C=80
THERMAL_ABORT_C=86
DISABLE_DISPLAY_MANAGER=1

usage() {
    cat <<'EOF'
Usage: 01-headless-gpu.sh [OPTIONS]

Switches Omarchy to headless multi-user.target, enables nvidia-persistenced,
applies RTX 4090 power limit / optional clock lock, and writes persistent
GPU tuning configuration for rtx4090-tuning.service.

Options:
  --power-limit <watts>    RTX 4090 power cap in watts (150-600, default: 450)
                           Tip: 350W delivers ~97% inference perf, cooler/quieter
  --lock-gpu-clock <MHz>   Optional fixed SM clock range 'min,max' (e.g. 2100,2520)
  --thermal-warn-c <C>     Warning threshold written to tuning env (default: 80)
  --thermal-abort-c <C>    Emergency throttle/abort guidance temp (default: 86)
  --keep-display-manager   Do not disable sddm/gdm/greetd units
  --dry-run                Preview commands without modifying host state
  -y, --yes                Non-interactive confirmation
  -h, --help               Show this help message

Revert instructions:
  sudo systemctl set-default graphical.target
  sudo nvidia-smi -rgc && sudo nvidia-smi -pl 450
  sudo systemctl enable --now sddm.service   # or gdm/greetd
  sudo reboot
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
        --power-limit)
            [[ $# -ge 2 ]] || die "--power-limit requires watts"
            POWER_LIMIT_W="$2"
            validate_uint "power-limit" "${POWER_LIMIT_W}" 150 600
            shift 2
            ;;
        --lock-gpu-clock)
            [[ $# -ge 2 ]] || die "--lock-gpu-clock requires 'min,max' MHz"
            LOCK_GPU_CLOCK="$2"
            shift 2
            ;;
        --thermal-warn-c)
            [[ $# -ge 2 ]] || die "--thermal-warn-c requires Celsius"
            THERMAL_WARN_C="$2"
            validate_uint "thermal-warn-c" "${THERMAL_WARN_C}" 50 95
            shift 2
            ;;
        --thermal-abort-c)
            [[ $# -ge 2 ]] || die "--thermal-abort-c requires Celsius"
            THERMAL_ABORT_C="$2"
            validate_uint "thermal-abort-c" "${THERMAL_ABORT_C}" 60 100
            shift 2
            ;;
        --keep-display-manager)
            DISABLE_DISPLAY_MANAGER=0
            shift
            ;;
        *)
            die "Unknown option: $1 (run with --help)"
            ;;
    esac
done

validate_clock_range() {
    local range="$1"
    if [[ -z "${range}" ]]; then
        return 0
    fi
    local min_clk max_clk
    IFS=',' read -r min_clk max_clk <<< "${range}"
    validate_uint "clock-min" "${min_clk}" 210 3200
    validate_uint "clock-max" "${max_clk}" 210 3200
    if (( min_clk > max_clk )); then
        die "Invalid --lock-gpu-clock '${range}': min (${min_clk}) > max (${max_clk})."
    fi
}

render_gpu_env() {
    cat <<EOF
# Managed by 01-headless-gpu.sh — consumed by rtx4090-tuning.service
RTX4090_POWER_LIMIT_W=${POWER_LIMIT_W}
RTX4090_LOCK_GPU_CLOCK=${LOCK_GPU_CLOCK}
RTX4090_THERMAL_WARN_C=${THERMAL_WARN_C}
RTX4090_THERMAL_ABORT_C=${THERMAL_ABORT_C}
RTX4090_PERSISTENCE_MODE=1
EOF
}

render_tuning_helper() {
    cat <<'EOF'
#!/usr/bin/env bash
# Applied by rtx4090-tuning.service on boot.
set -euo pipefail

GPU_ENV="/etc/emoe/gpu.env"
if [[ -r "${GPU_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${GPU_ENV}"
fi

: "${RTX4090_POWER_LIMIT_W:=450}"
: "${RTX4090_LOCK_GPU_CLOCK:=}"
: "${RTX4090_PERSISTENCE_MODE:=1}"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -pm "${RTX4090_PERSISTENCE_MODE}"
    nvidia-smi -pl "${RTX4090_POWER_LIMIT_W}"
    if [[ -n "${RTX4090_LOCK_GPU_CLOCK}" ]]; then
        nvidia-smi -lgc "${RTX4090_LOCK_GPU_CLOCK}"
    else
        nvidia-smi -rgc || true
    fi
fi

# Set CPU scaling governor to performance for low-latency MoE dispatch & io_uring.
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [[ -w "${gov}" ]]; then
        printf 'performance\n' > "${gov}"
    fi
done
EOF
}

render_thermal_watchdog_script() {
    cat <<'EOF'
#!/usr/bin/env bash
# Invoked periodically by emoe-thermal-watchdog.timer.
set -euo pipefail

GPU_ENV="/etc/emoe/gpu.env"
if [[ -r "${GPU_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${GPU_ENV}"
fi

: "${RTX4090_THERMAL_WARN_C:=80}"
: "${RTX4090_THERMAL_ABORT_C:=86}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    exit 0
fi

max_temp=0
while IFS= read -r raw_t; do
    t="$(printf '%s' "${raw_t}" | tr -cd '0-9')"
    if [[ -n "${t}" ]] && (( t > max_temp )); then
        max_temp="${t}"
    fi
done < <(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null || true)

if (( max_temp >= RTX4090_THERMAL_ABORT_C )); then
    msg="CRITICAL: RTX 4090 temp ${max_temp}C >= abort threshold ${RTX4090_THERMAL_ABORT_C}C; stopping llama-swap.service"
    logger -p crit -t emoe-thermal-watchdog "${msg}" 2>/dev/null || printf '%s\n' "${msg}" >&2
    if systemctl is-active --quiet llama-swap.service 2>/dev/null; then
        systemctl stop llama-swap.service
    fi
elif (( max_temp >= RTX4090_THERMAL_WARN_C )); then
    msg="WARN: RTX 4090 temp ${max_temp}C >= warn threshold ${RTX4090_THERMAL_WARN_C}C"
    logger -p warning -t emoe-thermal-watchdog "${msg}" 2>/dev/null || printf '%s\n' "${msg}" >&2
fi
EOF
}

render_thermal_watchdog_note() {
    cat <<EOF
# Thermal safety guidance (RTX 4090 Ada Lovelace, thermal throttle ~84 C, max ~90 C)
# Live watchdog is installed as emoe-thermal-watchdog.service + emoe-thermal-watchdog.timer
# (script: /opt/emoe/bin/emoe-thermal-watchdog.sh, warn >= ${THERMAL_WARN_C} C, abort >= ${THERMAL_ABORT_C} C).
# - Check watchdog status:        systemctl status emoe-thermal-watchdog.timer
# - Inspect watchdog logs:        journalctl -u emoe-thermal-watchdog.service -n 20
# - Inspect live thermals/power:  nvidia-smi dmon -s pt -d 2
# - Set quieter 350W cap:         sudo nvidia-smi -pl 350
# - Emergency reset clock/power:  sudo nvidia-smi -rgc && sudo nvidia-smi -pl 450
# - Revert headless boot:
#     sudo systemctl set-default graphical.target
#     sudo systemctl enable --now sddm.service   # or gdm/greetd
#     sudo reboot
EOF
}

main() {
    validate_clock_range "${LOCK_GPU_CLOCK}"
    if (( THERMAL_WARN_C >= THERMAL_ABORT_C )); then
        die "--thermal-warn-c (${THERMAL_WARN_C}) must be less than --thermal-abort-c (${THERMAL_ABORT_C})."
    fi

    require_linux_unless_dry_run "01-headless-gpu.sh"
    require_root_unless_dry_run

    log_step "Configuring headless RTX 4090 appliance (power_limit=${POWER_LIMIT_W}W, lock_clock=${LOCK_GPU_CLOCK:-unlocked})"

    # 1. Switch default systemd boot target away from Hyprland/Wayland compositor.
    run_cmd systemctl set-default multi-user.target
    if [[ "${DISABLE_DISPLAY_MANAGER}" -eq 1 ]]; then
        local dm
        for dm in sddm.service gdm.service greetd.service ly.service lightdm.service; do
            if [[ "${DRY_RUN}" -eq 1 ]]; then
                log_info "[DRY-RUN] disable display manager if present: ${dm}"
            elif systemctl list-unit-files "${dm}" >/dev/null 2>&1; then
                run_cmd systemctl disable "${dm}" || true
            fi
        done
    else
        log_info "Keeping display manager units enabled (--keep-display-manager)"
    fi

    # 2. Persist GPU tuning settings, boot helper, and live thermal watchdog service/timer.
    ensure_dir "${CONFIG_DIR}" 0755
    write_file_content "${CONFIG_DIR}/gpu.env" 0644 "$(render_gpu_env)"
    write_file_content "${CONFIG_DIR}/thermal-watchdog.txt" 0644 "$(render_thermal_watchdog_note)"
    ensure_dir "${BIN_DIR}" 0755
    write_file_content "${BIN_DIR}/apply-rtx4090-tuning.sh" 0755 "$(render_tuning_helper)"
    write_file_content "${BIN_DIR}/emoe-thermal-watchdog.sh" 0755 "$(render_thermal_watchdog_script)"

    install_file_if_changed "${APPLIANCE_DIR}/systemd/emoe-thermal-watchdog.service" "/etc/systemd/system/emoe-thermal-watchdog.service" 0644
    install_file_if_changed "${APPLIANCE_DIR}/systemd/emoe-thermal-watchdog.timer" "/etc/systemd/system/emoe-thermal-watchdog.timer" 0644
    run_cmd systemctl daemon-reload
    run_cmd systemctl enable --now emoe-thermal-watchdog.timer

    # 3. Enable nvidia-persistenced & apply immediate GPU settings.
    run_cmd systemctl enable --now nvidia-persistenced.service
    if have_cmd nvidia-smi || [[ "${DRY_RUN}" -eq 1 ]]; then
        run_cmd nvidia-smi -pm 1
        run_cmd nvidia-smi -pl "${POWER_LIMIT_W}"
        if [[ -n "${LOCK_GPU_CLOCK}" ]]; then
            run_cmd nvidia-smi -lgc "${LOCK_GPU_CLOCK}"
        else
            log_info "Leaving GPU SM clock unlocked (pass --lock-gpu-clock min,max to pin)."
        fi
    else
        log_warn "nvidia-smi not installed; settings saved to ${CONFIG_DIR}/gpu.env for boot."
    fi

    # 4. Blacklist nouveau and rebuild initramfs (mkinitcpio -P) when changed.
    local nouveau_conf="/etc/modprobe.d/blacklist-nouveau-emoe.conf"
    local nouveau_content=$'blacklist nouveau\noptions nouveau modeset=0\n'
    local nouveau_changed=1
    if [[ -f "${nouveau_conf}" ]] && [[ "$(cat "${nouveau_conf}")"$'\n' == "${nouveau_content}" ]]; then
        nouveau_changed=0
    fi
    write_file_content "${nouveau_conf}" 0644 "${nouveau_content}"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] WOULD run mkinitcpio -P if ${nouveau_conf} changed and mkinitcpio is installed"
    elif [[ "${nouveau_changed}" -eq 1 ]]; then
        if have_cmd mkinitcpio; then
            run_cmd mkinitcpio -P
        else
            log_warn "mkinitcpio not found; rebuild your initramfs manually so nouveau stays blacklisted."
        fi
    else
        log_info "nouveau blacklist unchanged; skipping mkinitcpio -P."
    fi

    log_info "Thermal watchdog active via emoe-thermal-watchdog.timer (notes: ${CONFIG_DIR}/thermal-watchdog.txt)"
    log_info "Revert to desktop anytime: sudo systemctl set-default graphical.target && sudo systemctl enable --now sddm.service && sudo reboot"
    mark_step_done "01-headless-gpu"
    log_ok "Headless GPU configuration complete. Reboot to drop active Hyprland sessions and free 100% of VRAM."
}

main
