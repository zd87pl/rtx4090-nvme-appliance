#!/usr/bin/env bash
# launch-backend.sh: Safe backend launcher invoked by llama-swap.
# 1. Waits for previous GPU process to drain RTX 4090 VRAM (clean swap teardown).
# 2. Probes backend `--help` at runtime for optional flags such as --moe-cache-fit
#    and -lm dio (fails loudly with clear diagnostics on upstream flag drift).
# 3. Exports LLAMA_MOE_CACHE_DIRECT_IO=1 when direct I/O is requested.
# 4. Execs the backend binary directly so systemd / llama-swap signals propagate.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../lib/common.sh" ]]; then
    # shellcheck source=../lib/common.sh
    source "${SCRIPT_DIR}/../lib/common.sh"
else
    # Installed standalone under /opt/emoe/bin/launch-backend.sh
    DRY_RUN=0
    log_info()  { printf '[launch-backend] [INFO] %s\n' "$*" >&2; }
    log_warn()  { printf '[launch-backend] [WARN] %s\n' "$*" >&2; }
    log_error() { printf '[launch-backend] [ERROR] %s\n' "$*" >&2; }
    die()       { log_error "$@"; exit 1; }
    have_cmd()  { command -v "$1" >/dev/null 2>&1; }
    validate_uint() {
        local name="$1" val="$2" min_v="$3" max_v="$4"
        case "${val}" in ''|*[!0-9]*) die "Invalid ${name}='${val}'" ;; esac
        (( val >= min_v && val <= max_v )) || die "Out-of-range ${name}='${val}'"
    }
fi

LOG_TAG="launch-backend"
ENGINE=""
BINARY=""
EXPECT_MOE_CACHE_FIT=0
EXPECT_DIRECT_IO=0
WAIT_VRAM_MIB=512
WAIT_TIMEOUT_S=30
SHOW_LOCAL_HELP=0
BACKEND_ARGS=()

usage() {
    cat <<'EOF'
Usage: launch-backend.sh [OPTIONS] -- <backend-args...>

Safely launches an inference backend for llama-swap with VRAM drain waiting and
runtime --help probing for MoE cache / direct-I/O flags.

Options:
  --engine <name>        Backend label (llama.cpp | xolotl | colibri | open-jet | emoe)
  --binary <path>        Path to backend executable (required)
  --probe-moe-cache-fit  Verify --moe-cache-fit exists in binary --help before launch
  --enable-direct-io     Export LLAMA_MOE_CACHE_DIRECT_IO=1 and probe '-lm' / 'dio'
  --wait-vram-mib <MiB>  Max used VRAM before launch (default: 512)
  --wait-timeout-s <s>   Seconds to wait for VRAM drain (default: 30)
  --dry-run              Print validated launch plan without exec'ing backend
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine)
            [[ $# -ge 2 ]] || die "--engine requires a name"
            ENGINE="$2"
            shift 2
            ;;
        --binary)
            [[ $# -ge 2 ]] || die "--binary requires a path"
            BINARY="$2"
            shift 2
            ;;
        --probe-moe-cache-fit)
            EXPECT_MOE_CACHE_FIT=1
            shift
            ;;
        --enable-direct-io)
            EXPECT_DIRECT_IO=1
            shift
            ;;
        --wait-vram-mib)
            [[ $# -ge 2 ]] || die "--wait-vram-mib requires MiB"
            WAIT_VRAM_MIB="$2"
            validate_uint "wait-vram-mib" "${WAIT_VRAM_MIB}" 0 24576
            shift 2
            ;;
        --wait-timeout-s)
            [[ $# -ge 2 ]] || die "--wait-timeout-s requires seconds"
            WAIT_TIMEOUT_S="$2"
            validate_uint "wait-timeout-s" "${WAIT_TIMEOUT_S}" 0 300
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            SHOW_LOCAL_HELP=1
            shift
            ;;
        --)
            shift
            BACKEND_ARGS=("$@")
            break
            ;;
        *)
            die "Unknown option: $1 (pass backend flags after '--')"
            ;;
    esac
done

if [[ "${SHOW_LOCAL_HELP}" -eq 1 ]]; then
    usage
    exit 0
fi

[[ -n "${BINARY}" ]] || die "--binary is required"

# Source appliance environment overrides if present.
if [[ -r "${CONFIG_DIR:-/etc/emoe}/models.env" ]]; then
    # shellcheck disable=SC1090
    source "${CONFIG_DIR:-/etc/emoe}/models.env"
fi

wait_for_vram_drain() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] would wait until GPU VRAM <= ${WAIT_VRAM_MIB} MiB (timeout ${WAIT_TIMEOUT_S}s)"
        return 0
    fi
    if ! have_cmd nvidia-smi; then
        log_warn "nvidia-smi not present; skipping VRAM drain check."
        return 0
    fi
    local deadline=$((SECONDS + WAIT_TIMEOUT_S))
    local used_mib
    while true; do
        used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -cd '0-9' || printf '0')"
        if [[ -z "${used_mib}" ]] || (( used_mib <= WAIT_VRAM_MIB )); then
            log_info "GPU VRAM ready (used=${used_mib:-0} MiB <= ${WAIT_VRAM_MIB} MiB)."
            return 0
        fi
        if (( SECONDS >= deadline )); then
            die "Timed out after ${WAIT_TIMEOUT_S}s waiting for VRAM drain (still ${used_mib} MiB used; check 'nvidia-smi')."
        fi
        log_info "Waiting for VRAM drain: ${used_mib} MiB used (target <= ${WAIT_VRAM_MIB} MiB)..."
        sleep 1
    done
}

probe_backend_flags() {
    if [[ "${EXPECT_MOE_CACHE_FIT}" -eq 0 && "${EXPECT_DIRECT_IO}" -eq 0 ]]; then
        return 0
    fi
    if [[ ! -x "${BINARY}" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log_warn "[DRY-RUN] binary not found/executable (${BINARY}); skipping live --help probe."
            return 0
        fi
        die "Backend binary not executable: ${BINARY}"
    fi
    local help_text
    help_text="$("${BINARY}" --help 2>&1 || true)"

    if [[ "${EXPECT_MOE_CACHE_FIT}" -eq 1 ]]; then
        if printf '%s' "${help_text}" | grep -qF -- '--moe-cache-fit'; then
            log_info "Probe OK: '${BINARY}' supports --moe-cache-fit"
        else
            die "Upstream flag drift: '${BINARY}' --help does not advertise '--moe-cache-fit'. Rebuild ${ENGINE:-llama.cpp} or update llama-swap.yaml."
        fi
    fi

    if [[ "${EXPECT_DIRECT_IO}" -eq 1 ]]; then
        export LLAMA_MOE_CACHE_DIRECT_IO=1
        log_info "Exported LLAMA_MOE_CACHE_DIRECT_IO=1"
        if printf '%s' "${help_text}" | grep -qE -- '(-lm|--load-mode).*(dio|direct)|--load-mode'; then
            log_info "Probe OK: '${BINARY}' advertises load-mode / dio support"
        else
            die "Upstream flag drift: '${BINARY}' --help does not advertise '-lm' / 'dio' direct I/O load mode. Rebuild ${ENGINE:-llama.cpp} or remove --enable-direct-io."
        fi
    fi
}

main() {
    log_info "Preparing launch: engine=${ENGINE:-custom} binary=${BINARY}"
    wait_for_vram_drain
    if [[ "${EXPECT_DIRECT_IO}" -eq 1 ]]; then
        export LLAMA_MOE_CACHE_DIRECT_IO=1
    fi
    probe_backend_flags

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        local rendered="" arg escaped
        for arg in "${BINARY}" "${BACKEND_ARGS[@]}"; do
            printf -v escaped '%q' "${arg}"
            rendered="${rendered:+${rendered} }${escaped}"
        done
        log_info "[DRY-RUN] LLAMA_MOE_CACHE_DIRECT_IO=${LLAMA_MOE_CACHE_DIRECT_IO:-0} exec ${rendered}"
        exit 0
    fi

    if [[ ! -x "${BINARY}" ]]; then
        die "Backend binary not executable: ${BINARY}"
    fi
    exec "${BINARY}" "${BACKEND_ARGS[@]}"
}

main
