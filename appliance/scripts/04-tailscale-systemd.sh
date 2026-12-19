#!/usr/bin/env bash
# 04-tailscale-systemd.sh: Install configs and systemd units, apply nftables
# tailscale0+loopback-only firewall, configure private HTTPS via tailscale serve
# (:443 -> 127.0.0.1:8080, :9443 -> 127.0.0.1:9108), and enable services.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

LOG_TAG="04-tailscale-systemd"
API_HTTPS_PORT=443
TELEMETRY_HTTPS_PORT=9443
LLAMA_SWAP_LOCAL="http://127.0.0.1:8080"
TELEMETRY_LOCAL="http://127.0.0.1:9108"
SKIP_FIREWALL=0
SKIP_TAILSCALE=0
ENABLE_BENCH_TIMER=0

usage() {
    cat <<'EOF'
Usage: 04-tailscale-systemd.sh [OPTIONS]

Installs systemd units, llama-swap/models/telemetry configs, nftables rules
(loopback + tailscale0 only, zero public ports), and configures tailscale serve
for private MagicDNS HTTPS access.

Options:
  --api-port <port>        Tailscale HTTPS port for llama-swap (default: 443)
  --telemetry-port <port>  Tailscale HTTPS port for telemetry (default: 9443)
  --skip-firewall          Do not install/enable /etc/nftables.conf
  --skip-tailscale         Do not run 'tailscale serve' commands
  --enable-bench-timer     Also enable optional nightly emoe-benchmark.timer
  --dry-run                Preview actions without modifying host state
  -y, --yes                Non-interactive mode
  -h, --help               Show this help message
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
        --api-port)
            [[ $# -ge 2 ]] || die "--api-port requires a port"
            API_HTTPS_PORT="$2"
            validate_uint "api-port" "${API_HTTPS_PORT}" 1 65535
            shift 2
            ;;
        --telemetry-port)
            [[ $# -ge 2 ]] || die "--telemetry-port requires a port"
            TELEMETRY_HTTPS_PORT="$2"
            validate_uint "telemetry-port" "${TELEMETRY_HTTPS_PORT}" 1 65535
            shift 2
            ;;
        --skip-firewall)
            SKIP_FIREWALL=1
            shift
            ;;
        --skip-tailscale)
            SKIP_TAILSCALE=1
            shift
            ;;
        --enable-bench-timer)
            ENABLE_BENCH_TIMER=1
            shift
            ;;
        *)
            die "Unknown option: $1 (run with --help)"
            ;;
    esac
done

ensure_service_user() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] ensure service group/user '${EMOE_USER}' with groups video,render"
        return 0
    fi
    if ! getent group "${EMOE_GROUP}" >/dev/null 2>&1; then
        run_cmd groupadd --system "${EMOE_GROUP}"
    fi
    if ! id "${EMOE_USER}" >/dev/null 2>&1; then
        run_cmd useradd --system --gid "${EMOE_GROUP}" --groups video,render \
            --home-dir "${INSTALL_PREFIX}" --shell /usr/sbin/nologin "${EMOE_USER}"
    fi
}

install_configs_and_code() {
    ensure_dir "${CONFIG_DIR}" 0755
    ensure_dir "${BIN_DIR}" 0755
    ensure_dir "${INSTALL_PREFIX}/appliance" 0755
    ensure_dir "/var/lib/emoe-appliance/benchmarks" 0755

    install_file_if_changed "${APPLIANCE_DIR}/config/llama-swap.yaml" "${CONFIG_DIR}/llama-swap.yaml" 0644
    install_file_if_changed "${APPLIANCE_DIR}/config/models.env.example" "${CONFIG_DIR}/models.env.example" 0644
    if [[ ! -f "${CONFIG_DIR}/models.env" ]]; then
        install_file_if_changed "${APPLIANCE_DIR}/config/models.env.example" "${CONFIG_DIR}/models.env" 0640
    else
        log_info "Preserving existing ${CONFIG_DIR}/models.env"
    fi
    install_file_if_changed "${APPLIANCE_DIR}/scripts/launch-backend.sh" "${BIN_DIR}/launch-backend.sh" 0755

    # Sync Python stdlib telemetry + bench packages into /opt/emoe/appliance.
    run_cmd cp -R "${APPLIANCE_DIR}/telemetry" "${INSTALL_PREFIX}/appliance/"
    run_cmd cp -R "${APPLIANCE_DIR}/bench" "${INSTALL_PREFIX}/appliance/"
}

install_systemd_units() {
    local unit
    for unit in \
        rtx4090-tuning.service \
        llama-swap.service \
        emoe-telemetry.service \
        emoe-benchmark.service \
        emoe-benchmark.timer; do
        install_file_if_changed "${APPLIANCE_DIR}/systemd/${unit}" "/etc/systemd/system/${unit}" 0644
    done
    run_cmd systemctl daemon-reload
    run_cmd systemctl enable --now rtx4090-tuning.service
    run_cmd systemctl enable --now emoe-telemetry.service
    run_cmd systemctl enable --now llama-swap.service
    if [[ "${ENABLE_BENCH_TIMER}" -eq 1 ]]; then
        run_cmd systemctl enable --now emoe-benchmark.timer
    else
        log_info "Optional nightly emoe-benchmark.timer left disabled (pass --enable-bench-timer to enable)."
    fi
}

install_firewall() {
    if [[ "${SKIP_FIREWALL}" -eq 1 ]]; then
        log_warn "Skipping nftables firewall configuration (--skip-firewall)."
        return 0
    fi
    install_file_if_changed "${APPLIANCE_DIR}/config/nftables.conf" "/etc/nftables.conf" 0600
    run_cmd nft -c -f /etc/nftables.conf
    run_cmd systemctl enable --now nftables.service
}

configure_tailscale_serve() {
    if [[ "${SKIP_TAILSCALE}" -eq 1 ]]; then
        log_warn "Skipping tailscale serve configuration (--skip-tailscale)."
        return 0
    fi
    run_cmd tailscale serve --bg --https="${API_HTTPS_PORT}" "${LLAMA_SWAP_LOCAL}"
    run_cmd tailscale serve --bg --https="${TELEMETRY_HTTPS_PORT}" "${TELEMETRY_LOCAL}"
    run_cmd tailscale serve status
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        log_ok "Verify zero public listeners via: ss -tulpn | grep -vE '127\\.0\\.0\\.1|::1|tailscale'"
    fi
}

main() {
    require_linux_unless_dry_run "04-tailscale-systemd.sh"
    require_root_unless_dry_run

    log_step "Installing systemd services, nftables rules, and tailscale serve HTTPS mappings"
    ensure_service_user
    install_configs_and_code
    install_firewall
    install_systemd_units
    configure_tailscale_serve

    mark_step_done "04-tailscale-systemd"
    log_ok "Tailscale HTTPS (:${API_HTTPS_PORT} -> 8080, :${TELEMETRY_HTTPS_PORT} -> 9108) and systemd services configured."
}

main
