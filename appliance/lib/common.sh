#!/usr/bin/env bash
# Shared helpers for rtx4090-nvme-appliance provisioning scripts.
# Sourced by appliance/install.sh and appliance/scripts/*.sh.
# Compatible with GNU bash 3.2+ (macOS --dry-run) and bash 5.x (Arch/Omarchy).

if [[ -n "${EMOE_COMMON_SH_LOADED:-}" ]]; then
    return 0
fi
readonly EMOE_COMMON_SH_LOADED=1

: "${DRY_RUN:=0}"
: "${ASSUME_YES:=0}"
: "${SHOW_HELP:=0}"
: "${STATE_DIR:=/var/lib/emoe-appliance/state}"
: "${INSTALL_PREFIX:=/opt/emoe}"
: "${SRC_DIR:=/opt/emoe/src}"
: "${BIN_DIR:=/opt/emoe/bin}"
: "${MODELS_DIR:=/models}"
: "${CONFIG_DIR:=/etc/emoe}"
: "${EMOE_USER:=emoe}"
: "${EMOE_GROUP:=emoe}"
: "${LOG_TAG:=emoe}"

REMAINING_ARGS=()

_emoe_use_color() {
    if [[ -n "${NO_COLOR:-}" ]]; then
        return 1
    fi
    if [[ -t 2 ]]; then
        return 0
    fi
    return 1
}

_emoe_log() {
    local level="$1"
    local color="$2"
    shift 2
    local msg="$*"
    local ts
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    if _emoe_use_color; then
        printf '\033[%sm[%s] [%s] [%s]\033[0m %s\n' "${color}" "${ts}" "${LOG_TAG}" "${level}" "${msg}" >&2
    else
        printf '[%s] [%s] [%s] %s\n' "${ts}" "${LOG_TAG}" "${level}" "${msg}" >&2
    fi
}

log_info()  { _emoe_log "INFO"  "0;36" "$@"; }
log_ok()    { _emoe_log "OK"    "0;32" "$@"; }
log_warn()  { _emoe_log "WARN"  "0;33" "$@"; }
log_error() { _emoe_log "ERROR" "0;31" "$@"; }
log_step()  { _emoe_log "STEP"  "1;34" "$@"; }

die() {
    log_error "$@"
    exit 1
}

resolve_appliance_paths() {
    local common_path common_dir
    common_path="${BASH_SOURCE[0]}"
    common_dir="$(cd "$(dirname "${common_path}")" && pwd)"
    APPLIANCE_DIR="$(cd "${common_dir}/.." && pwd)"
    REPO_ROOT="$(cd "${APPLIANCE_DIR}/.." && pwd)"
    export APPLIANCE_DIR REPO_ROOT
}

is_linux() {
    [[ "$(uname -s)" == "Linux" ]]
}

is_macos() {
    [[ "$(uname -s)" == "Darwin" ]]
}

is_root() {
    [[ "$(id -u)" -eq 0 ]]
}

have_cmd() {
    command -v "$1" >/dev/null 2>&1
}

to_lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

parse_common_flags() {
    REMAINING_ARGS=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --dry-run)
                DRY_RUN=1
                shift
                ;;
            -y|--yes)
                ASSUME_YES=1
                shift
                ;;
            -h|--help)
                SHOW_HELP=1
                shift
                ;;
            --)
                shift
                while [[ $# -gt 0 ]]; do
                    REMAINING_ARGS+=("$1")
                    shift
                done
                ;;
            *)
                REMAINING_ARGS+=("$1")
                shift
                ;;
        esac
    done
    export DRY_RUN ASSUME_YES SHOW_HELP
}

require_root_unless_dry_run() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        return 0
    fi
    if ! is_root; then
        die "This step requires root privileges. Re-run with sudo or pass --dry-run."
    fi
}

require_linux_unless_dry_run() {
    local context="${1:-this script}"
    if is_linux; then
        return 0
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_warn "Non-Linux host ($(uname -s)) detected; running ${context} in --dry-run preview mode."
        return 0
    fi
    die "${context} targets Arch Linux / Omarchy. Use --dry-run to preview on $(uname -s)."
}

_format_cmd() {
    local out="" arg escaped
    for arg in "$@"; do
        printf -v escaped '%q' "${arg}"
        if [[ -z "${out}" ]]; then
            out="${escaped}"
        else
            out="${out} ${escaped}"
        fi
    done
    printf '%s' "${out}"
}

run_cmd() {
    if [[ $# -eq 0 ]]; then
        return 0
    fi
    local rendered
    rendered="$(_format_cmd "$@")"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] ${rendered}"
        return 0
    fi
    log_info "+ ${rendered}"
    "$@"
}

run_sh() {
    local script_snippet="$1"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] bash -c $(printf '%q' "${script_snippet}")"
        return 0
    fi
    log_info "+ bash -c $(printf '%q' "${script_snippet}")"
    bash -c "${script_snippet}"
}

ensure_dir() {
    local target="$1"
    local mode="${2:-}"
    if [[ -d "${target}" ]]; then
        if [[ -n "${mode}" && "${DRY_RUN}" -eq 0 ]]; then
            chmod "${mode}" "${target}"
        fi
        return 0
    fi
    run_cmd mkdir -p "${target}"
    if [[ -n "${mode}" ]]; then
        run_cmd chmod "${mode}" "${target}"
    fi
}

install_file_if_changed() {
    local src="$1"
    local dest="$2"
    local mode="${3:-0644}"
    if [[ ! -f "${src}" ]]; then
        die "Source file not found: ${src}"
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] install -m ${mode} ${src} -> ${dest}"
        return 0
    fi
    local dest_dir
    dest_dir="$(dirname "${dest}")"
    mkdir -p "${dest_dir}"
    if [[ -f "${dest}" ]] && cmp -s "${src}" "${dest}"; then
        chmod "${mode}" "${dest}"
        log_info "Unchanged: ${dest}"
        return 0
    fi
    install -m "${mode}" "${src}" "${dest}"
    log_ok "Installed: ${dest} (mode ${mode})"
}

write_file_content() {
    local dest="$1"
    local mode="$2"
    local content="$3"
    local byte_len
    byte_len="$(printf '%s' "${content}" | wc -c | tr -d ' ')"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] write ${dest} (mode ${mode}, ${byte_len} bytes)"
        return 0
    fi
    local dest_dir tmp_file
    dest_dir="$(dirname "${dest}")"
    mkdir -p "${dest_dir}"
    tmp_file="$(mktemp "${dest_dir}/.emoe-tmp.XXXXXX")"
    printf '%s' "${content}" > "${tmp_file}"
    if [[ -f "${dest}" ]] && cmp -s "${tmp_file}" "${dest}"; then
        rm -f "${tmp_file}"
        chmod "${mode}" "${dest}"
        log_info "Unchanged: ${dest}"
        return 0
    fi
    chmod "${mode}" "${tmp_file}"
    mv -f "${tmp_file}" "${dest}"
    log_ok "Wrote: ${dest} (mode ${mode})"
}

confirm_action() {
    local prompt="$1"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] auto-accept prompt: ${prompt}"
        return 0
    fi
    if [[ "${ASSUME_YES}" -eq 1 ]]; then
        log_info "Auto-confirmed (--yes): ${prompt}"
        return 0
    fi
    if [[ ! -t 0 ]]; then
        die "Interactive confirmation required for '${prompt}', but stdin is not a TTY. Pass --yes to confirm."
    fi
    local reply=""
    printf '%s [y/N]: ' "${prompt}" >&2
    read -r reply
    case "$(to_lower "${reply}")" in
        y|yes)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

validate_uint() {
    local name="$1"
    local value="$2"
    local min_val="$3"
    local max_val="$4"
    case "${value}" in
        ''|*[!0-9]*)
            die "Invalid ${name}='${value}': expected integer in [${min_val}, ${max_val}]."
            ;;
    esac
    if (( value < min_val || value > max_val )); then
        die "Out-of-range ${name}='${value}': expected integer in [${min_val}, ${max_val}]."
    fi
}

csv_contains() {
    local csv="$1"
    local needle="$2"
    if [[ -z "${csv}" ]]; then
        return 1
    fi
    local padded=",${csv},"
    [[ "${padded}" == *",${needle},"* ]]
}

read_os_release_field() {
    local key="$1"
    local file="${2:-/etc/os-release}"
    if [[ ! -r "${file}" ]]; then
        return 1
    fi
    local line val
    while IFS= read -r line; do
        case "${line}" in
            "${key}="*)
                val="${line#"${key}="}"
                val="${val#\"}"
                val="${val%\"}"
                val="${val#\'}"
                val="${val%\'}"
                printf '%s' "${val}"
                return 0
                ;;
        esac
    done < "${file}"
    return 1
}

step_marker_path() {
    local step_id="$1"
    printf '%s/%s.done' "${STATE_DIR}" "${step_id}"
}

is_step_done() {
    local step_id="$1"
    [[ -f "$(step_marker_path "${step_id}")" ]]
}

mark_step_done() {
    local step_id="$1"
    local marker ts
    marker="$(step_marker_path "${step_id}")"
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] mark step complete: ${marker}"
        return 0
    fi
    mkdir -p "${STATE_DIR}"
    printf '%s\n' "${ts}" > "${marker}"
    log_ok "Recorded state marker: ${marker}"
}

check_kernel_min() {
    local min_major="$1"
    local min_minor="$2"
    local kver major minor rest
    kver="$(uname -r)"
    major="${kver%%.*}"
    rest="${kver#*.}"
    minor="${rest%%.*}"
    minor="${minor%%[!0-9]*}"
    case "${major}" in ''|*[!0-9]*) return 1 ;; esac
    case "${minor}" in ''|*[!0-9]*) return 1 ;; esac
    if (( major > min_major )); then
        return 0
    fi
    if (( major == min_major && minor >= min_minor )); then
        return 0
    fi
    return 1
}

resolve_appliance_paths
