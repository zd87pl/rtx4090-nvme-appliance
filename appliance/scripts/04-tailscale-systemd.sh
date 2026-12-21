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
ALLOW_LAN_SSH_CIDR=""
ALLOW_LAN_SSH_FAMILY=""
ROLLBACK_UNIT="emoe-nft-rollback"
ROLLBACK_SECONDS=120
SKIP_FIREWALL=0
SKIP_TAILSCALE=0
ENABLE_BENCH_TIMER=0

usage() {
    cat <<'EOF'
Usage: 04-tailscale-systemd.sh [OPTIONS]

Installs systemd units, llama-swap/models/telemetry configs, scoped nftables
rules (table inet emoe_filter; no flush ruleset so Tailscale chains survive),
and configures tailscale serve for private MagicDNS HTTPS access.

Options:
  --api-port <port>        Tailscale HTTPS port for llama-swap (default: 443)
  --telemetry-port <port>  Tailscale HTTPS port for telemetry (default: 9443)
  --allow-lan-ssh <cidr>   Optional LAN bringup SSH allow rule (e.g. 192.168.1.0/24 or fd00::/64)
  --skip-firewall          Do not install/enable /etc/nftables.conf
  --skip-tailscale         Do not verify/run 'tailscale serve' commands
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
        --allow-lan-ssh)
            [[ $# -ge 2 ]] || die "--allow-lan-ssh requires a CIDR (e.g. 192.168.1.0/24)"
            ALLOW_LAN_SSH_CIDR="$2"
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

validate_lan_ssh_cidr() {
    if [[ -z "${ALLOW_LAN_SSH_CIDR}" ]]; then
        return 0
    fi
    if [[ "${ALLOW_LAN_SSH_CIDR}" != */* ]]; then
        die "Invalid --allow-lan-ssh='${ALLOW_LAN_SSH_CIDR}': expected explicit CIDR notation (e.g. 192.168.1.0/24 or 10.0.0.5/32)."
    fi
    if ! have_cmd python3; then
        die "python3 is required to validate --allow-lan-ssh CIDR '${ALLOW_LAN_SSH_CIDR}'."
    fi
    local parsed=""
    if ! parsed="$(python3 -c 'import ipaddress, sys; n = ipaddress.ip_network(sys.argv[1], strict=False); print(("ip6" if n.version == 6 else "ip"), str(n))' "${ALLOW_LAN_SSH_CIDR}" 2>/dev/null)"; then
        die "Invalid --allow-lan-ssh CIDR '${ALLOW_LAN_SSH_CIDR}'."
    fi
    ALLOW_LAN_SSH_FAMILY="${parsed%% *}"
    ALLOW_LAN_SSH_CIDR="${parsed#* }"
}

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
    ensure_dir "${MODELS_DIR}" 2775
    ensure_dir "/var/lib/emoe-appliance" 0755
    ensure_dir "/var/lib/emoe-appliance/benchmarks" 0755
    ensure_dir "/var/lib/emoe-appliance/cuda-cache" 0750

    # Ensure runtime directories are owned/group-writable by User=emoe without
    # blindly recursing over potentially huge existing model weights in /models.
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] chgrp ${EMOE_GROUP} ${MODELS_DIR} && chmod 2775 ${MODELS_DIR}"
        log_info "[DRY-RUN] chown ${EMOE_USER}:${EMOE_GROUP} /var/lib/emoe-appliance/benchmarks /var/lib/emoe-appliance/cuda-cache"
    else
        run_cmd chgrp "${EMOE_GROUP}" "${MODELS_DIR}"
        run_cmd chmod 2775 "${MODELS_DIR}"
        log_info "Set group-write setgid (${EMOE_GROUP}, 2775) on ${MODELS_DIR}; run 'sudo chgrp -R ${EMOE_GROUP} ${MODELS_DIR} && sudo chmod -R g+rwX ${MODELS_DIR}' if existing files need group-write."
        run_cmd chown "${EMOE_USER}:${EMOE_GROUP}" "/var/lib/emoe-appliance/benchmarks"
        run_cmd chown "${EMOE_USER}:${EMOE_GROUP}" "/var/lib/emoe-appliance/cuda-cache"
    fi

    install_file_if_changed "${APPLIANCE_DIR}/config/llama-swap.yaml" "${CONFIG_DIR}/llama-swap.yaml" 0644
    install_file_if_changed "${APPLIANCE_DIR}/config/models.env.example" "${CONFIG_DIR}/models.env.example" 0644
    if [[ ! -f "${CONFIG_DIR}/models.env" ]]; then
        install_file_if_changed "${APPLIANCE_DIR}/config/models.env.example" "${CONFIG_DIR}/models.env" 0640
    else
        log_info "Preserving existing ${CONFIG_DIR}/models.env"
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] chown root:${EMOE_GROUP} ${CONFIG_DIR}/models.env && chmod 0640 ${CONFIG_DIR}/models.env"
    else
        run_cmd chown "root:${EMOE_GROUP}" "${CONFIG_DIR}/models.env"
        run_cmd chmod 0640 "${CONFIG_DIR}/models.env"
    fi
    install_file_if_changed "${APPLIANCE_DIR}/scripts/launch-backend.sh" "${BIN_DIR}/launch-backend.sh" 0755

    # Sync Python stdlib telemetry + bench packages into /opt/emoe/appliance,
    # excluding __pycache__ and compiled *.pyc artifacts.
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] sync telemetry/ and bench/ (excluding __pycache__ and *.pyc) -> ${INSTALL_PREFIX}/appliance/"
    else
        run_sh "tar -C $(printf '%q' "${APPLIANCE_DIR}") --exclude='__pycache__' --exclude='*.pyc' -cf - telemetry bench | tar -C $(printf '%q' "${INSTALL_PREFIX}/appliance") -xf -"
        run_cmd find "${INSTALL_PREFIX}/appliance/telemetry" "${INSTALL_PREFIX}/appliance/bench" \
            \( -name '__pycache__' -o -name '*.pyc' \) -exec rm -rf {} +
    fi
}

install_systemd_units() {
    local unit
    for unit in \
        rtx4090-tuning.service \
        llama-swap.service \
        emoe-telemetry.service \
        emoe-thermal-watchdog.service \
        emoe-thermal-watchdog.timer \
        emoe-benchmark.service \
        emoe-benchmark.timer; do
        install_file_if_changed "${APPLIANCE_DIR}/systemd/${unit}" "/etc/systemd/system/${unit}" 0644
    done
    run_cmd systemctl daemon-reload
    run_cmd systemctl enable --now rtx4090-tuning.service
    run_cmd systemctl enable --now emoe-telemetry.service
    run_cmd systemctl enable --now llama-swap.service
    if [[ -x "${BIN_DIR}/emoe-thermal-watchdog.sh" || "${DRY_RUN}" -eq 1 ]]; then
        run_cmd systemctl enable --now emoe-thermal-watchdog.timer
    else
        log_info "Skipping emoe-thermal-watchdog.timer enable (${BIN_DIR}/emoe-thermal-watchdog.sh missing; run 01-headless-gpu.sh)."
    fi
    if [[ "${ENABLE_BENCH_TIMER}" -eq 1 ]]; then
        run_cmd systemctl enable --now emoe-benchmark.timer
    else
        log_info "Optional nightly emoe-benchmark.timer left disabled (pass --enable-bench-timer to enable)."
    fi
}

assert_tailscale_running() {
    if [[ "${SKIP_TAILSCALE}" -eq 1 ]]; then
        return 0
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] assert 'tailscale status' reports BackendState=Running before applying firewall"
        return 0
    fi
    have_cmd tailscale || die "tailscale CLI not found; bring up Tailscale first (or pass --skip-tailscale --allow-lan-ssh <cidr>)."
    local ts_state=""
    if have_cmd python3; then
        ts_state="$(tailscale status --json 2>/dev/null | python3 -c 'import json, sys; print(json.load(sys.stdin).get("BackendState", ""))' 2>/dev/null || true)"
    elif have_cmd jq; then
        ts_state="$(tailscale status --json 2>/dev/null | jq -r '.BackendState // empty' 2>/dev/null || true)"
    fi
    if [[ "${ts_state}" == "Running" ]]; then
        log_ok "Tailscale status verified: BackendState=Running"
        return 0
    fi
    if [[ -z "${ts_state}" ]] && tailscale status >/dev/null 2>&1; then
        log_warn "Could not parse tailscale JSON BackendState, though 'tailscale status' succeeded; verify connectivity carefully."
        return 0
    fi
    die "Refusing to apply firewall while Tailscale is not Running (state=${ts_state:-unknown}). Run 'sudo tailscale up' first or pass --skip-tailscale --allow-lan-ssh <cidr>."
}

render_nftables_config() {
    local base_conf="${APPLIANCE_DIR}/config/nftables.conf"
    if [[ -z "${ALLOW_LAN_SSH_CIDR}" ]]; then
        cat "${base_conf}"
        return 0
    fi
    local lan_rule="        ${ALLOW_LAN_SSH_FAMILY} saddr ${ALLOW_LAN_SSH_CIDR} tcp dport 22 accept  # temporary bringup LAN SSH"
    local line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        printf '%s\n' "${line}"
        if [[ "${line}" == *"# EMOE_LAN_SSH_RULE"* ]]; then
            printf '%s\n' "${lan_rule}"
        fi
    done < "${base_conf}"
}

install_firewall() {
    if [[ "${SKIP_FIREWALL}" -eq 1 ]]; then
        log_warn "Skipping nftables firewall configuration (--skip-firewall)."
        return 0
    fi
    if [[ "${SKIP_TAILSCALE}" -eq 1 && -z "${ALLOW_LAN_SSH_CIDR}" ]]; then
        log_warn "--skip-tailscale passed without --allow-lan-ssh; ensure console/local access before enabling firewall."
    fi
    assert_tailscale_running

    local rendered
    rendered="$(render_nftables_config)"
    if [[ -n "${ALLOW_LAN_SSH_CIDR}" ]]; then
        log_warn "Allowing LAN SSH bringup rule: ${ALLOW_LAN_SSH_FAMILY} saddr ${ALLOW_LAN_SSH_CIDR} tcp dport 22 accept (remove later by re-running without --allow-lan-ssh)."
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        write_file_content "/etc/nftables.conf" 0600 "${rendered}"
        run_cmd nft -c -f /etc/nftables.conf
        log_info "[DRY-RUN] arm auto-rollback guard: systemd-run --unit=${ROLLBACK_UNIT} --on-active=${ROLLBACK_SECONDS} <restore prior /etc/nftables.conf or delete table inet emoe_filter>"
        run_cmd systemctl enable nftables.service
        run_cmd systemctl reload-or-restart nftables.service
        log_info "[DRY-RUN] disarm after verifying SSH/Tailscale: sudo systemctl stop ${ROLLBACK_UNIT}.timer"
        return 0
    fi

    # Back up prior /etc/nftables.conf so syntax check failures or auto-rollback restore cleanly.
    local backup_conf="/var/lib/emoe-appliance/nftables.conf.prev"
    local had_prev_conf=0
    local had_prev_table=0
    if [[ -f /etc/nftables.conf ]]; then
        cp -p /etc/nftables.conf "${backup_conf}"
        had_prev_conf=1
    fi
    if nft list table inet emoe_filter >/dev/null 2>&1; then
        had_prev_table=1
    fi

    write_file_content "/etc/nftables.conf" 0600 "${rendered}"
    if ! nft -c -f /etc/nftables.conf; then
        if (( had_prev_conf == 1 )); then
            cp -p "${backup_conf}" /etc/nftables.conf
        fi
        die "nftables syntax check failed; restored prior /etc/nftables.conf without reloading."
    fi

    # Cancel any stale rollback guard before arming a fresh 120s timer.
    systemctl stop "${ROLLBACK_UNIT}.timer" 2>/dev/null || true
    systemctl reset-failed "${ROLLBACK_UNIT}.timer" "${ROLLBACK_UNIT}.service" 2>/dev/null || true

    local rollback_cmd
    if (( had_prev_conf == 1 )); then
        rollback_cmd="cp -p '${backup_conf}' /etc/nftables.conf && systemctl reload-or-restart nftables.service"
    elif (( had_prev_table == 1 )); then
        rollback_cmd="nft delete table inet emoe_filter 2>/dev/null || true"
    else
        rollback_cmd="nft delete table inet emoe_filter 2>/dev/null || true; rm -f /etc/nftables.conf"
    fi
    run_cmd systemd-run --unit="${ROLLBACK_UNIT}" --on-active="${ROLLBACK_SECONDS}" /usr/bin/bash -c "${rollback_cmd}"
    run_cmd systemctl enable nftables.service
    run_cmd systemctl reload-or-restart nftables.service

    log_warn "AUTO-ROLLBACK ARMED (${ROLLBACK_SECONDS}s) via ${ROLLBACK_UNIT}.timer."
    log_warn "Verify SSH/Tailscale access from a NEW session, then disarm with:"
    log_warn "  sudo systemctl stop ${ROLLBACK_UNIT}.timer && sudo systemctl reset-failed ${ROLLBACK_UNIT}.timer ${ROLLBACK_UNIT}.service 2>/dev/null || true"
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
    validate_lan_ssh_cidr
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
