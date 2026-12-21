#!/usr/bin/env bash
# 03-engines.sh: Build and install inference backends targeting Ada Lovelace sm_89:
#   - llama.cpp  (ggml-org/llama.cpp, --moe-cache-fit & -lm dio support)
#   - xolotl     (Indras-Mirror/Xolotl, Strata-derived 3-tier MoE engine)
#   - colibri    (JustVugg/colibri, 3-tier O_DIRECT + lookahead engine)
#   - open-jet   (L-Forster/open-jet, Qwen3.8-27B sm_89 CUDA megakernel)
#   - llama-swap (mostlygeek/llama-swap, hot exclusive-GPU model router)
#   - emoe       (local engine/ Rust workspace + engine/cuda sm_89 backend)
#
# Writes ${INSTALL_PREFIX}/manifest.json recording installed engines & versions.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

LOG_TAG="03-engines"
ONLY_LIST=""
JOBS=""
CUDA_ARCH="89"
ENABLE_LOCAL_CUDA="AUTO"

# Pinned-ref overrides via environment variables for reproducible builds.
: "${LLAMA_CPP_REPO:=https://github.com/ggml-org/llama.cpp.git}"
: "${LLAMA_CPP_REF:=master}"
: "${XOLOTL_REPO:=https://github.com/Indras-Mirror/Xolotl.git}"
: "${XOLOTL_REF:=main}"
: "${COLIBRI_REPO:=https://github.com/JustVugg/colibri.git}"
: "${COLIBRI_REF:=main}"
: "${OPEN_JET_REPO:=https://github.com/L-Forster/open-jet.git}"
: "${OPEN_JET_REF:=main}"
: "${LLAMA_SWAP_REPO:=https://github.com/mostlygeek/llama-swap.git}"
: "${LLAMA_SWAP_REF:=main}"

usage() {
    cat <<'EOF'
Usage: 03-engines.sh [OPTIONS]

Clones/updates and builds inference engines targeting CUDA sm_89 (RTX 4090),
plus the local custom tiered MoE engine prototype under engine/.

Options:
  --only <csv>          Build only selected engines:
                        llama.cpp,xolotl,colibri,open-jet,llama-swap,emoe
  --prefix <dir>        Install prefix (default: /opt/emoe)
  --cuda-arch <arch>    CUDA architecture target (default: 89)
  --jobs <n>            Parallel build jobs (default: CPU count)
  --no-cuda             Disable CUDA when building local engine/cuda
  --dry-run             Print build plan and manifest preview without compiling
  -y, --yes             Non-interactive mode
  -h, --help            Show this help message

Environment overrides:
  LLAMA_CPP_REF, XOLOTL_REF, COLIBRI_REF, OPEN_JET_REF, LLAMA_SWAP_REF
  LLAMA_CPP_REPO, XOLOTL_REPO, COLIBRI_REPO, OPEN_JET_REPO, LLAMA_SWAP_REPO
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
        --only)
            [[ $# -ge 2 ]] || die "--only requires a comma-separated engine list"
            ONLY_LIST="$2"
            shift 2
            ;;
        --prefix)
            [[ $# -ge 2 ]] || die "--prefix requires a directory path"
            INSTALL_PREFIX="$2"
            SRC_DIR="${INSTALL_PREFIX}/src"
            BIN_DIR="${INSTALL_PREFIX}/bin"
            shift 2
            ;;
        --cuda-arch)
            [[ $# -ge 2 ]] || die "--cuda-arch requires a numeric arch (e.g. 89)"
            CUDA_ARCH="$2"
            validate_uint "cuda-arch" "${CUDA_ARCH}" 50 120
            shift 2
            ;;
        --jobs)
            [[ $# -ge 2 ]] || die "--jobs requires an integer"
            JOBS="$2"
            validate_uint "jobs" "${JOBS}" 1 256
            shift 2
            ;;
        --no-cuda)
            ENABLE_LOCAL_CUDA="OFF"
            shift
            ;;
        *)
            die "Unknown option: $1 (run with --help)"
            ;;
    esac
done

detect_jobs() {
    if [[ -n "${JOBS}" ]]; then
        printf '%s' "${JOBS}"
        return 0
    fi
    if have_cmd nproc; then
        nproc
    elif is_macos && have_cmd sysctl; then
        sysctl -n hw.ncpu
    else
        printf '4'
    fi
}

BUILD_JOBS="$(detect_jobs)"
MANIFEST_ENTRIES=()
LAST_BUILD_STATUS="skipped"

setup_toolchains_env() {
    # Prepend invoking user's ~/.cargo/bin (handling sudo/SUDO_USER!) and /opt/cuda/bin.
    local invoking_home=""
    if [[ -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
        if have_cmd python3; then
            invoking_home="$(python3 -c 'import pwd, sys; print(pwd.getpwnam(sys.argv[1]).pw_dir)' "${SUDO_USER}" 2>/dev/null || true)"
        elif have_cmd getent; then
            invoking_home="$(getent passwd "${SUDO_USER}" | cut -d: -f6 || true)"
        fi
    fi

    local p
    for p in "/root/.cargo/bin" "${HOME:-}/.cargo/bin" "${invoking_home:+${invoking_home}/.cargo/bin}" "/usr/local/cuda/bin" "/opt/cuda/bin"; do
        if [[ -n "${p}" && -d "${p}" ]]; then
            case ":${PATH}:" in
                *":${p}:"*) ;;
                *) PATH="${p}:${PATH}" ;;
            esac
        fi
    done
    export PATH

    if [[ -z "${CUDA_PATH:-}" ]]; then
        if [[ -d "/opt/cuda" ]]; then
            export CUDA_PATH="/opt/cuda"
        elif [[ -d "/usr/local/cuda" ]]; then
            export CUDA_PATH="/usr/local/cuda"
        fi
    fi
    if [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
        export CUDACXX="${CUDACXX:-${CUDA_PATH}/bin/nvcc}"
        export CMAKE_CUDA_COMPILER="${CMAKE_CUDA_COMPILER:-${CUDA_PATH}/bin/nvcc}"
    elif have_cmd nvcc; then
        local nvcc_path
        nvcc_path="$(command -v nvcc)"
        export CUDACXX="${CUDACXX:-${nvcc_path}}"
        export CMAKE_CUDA_COMPILER="${CMAKE_CUDA_COMPILER:-${nvcc_path}}"
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] Toolchain env: CUDA_PATH=${CUDA_PATH:-<unset>} CUDACXX=${CUDACXX:-<unset>} CMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER:-<unset>}"
    else
        log_info "Toolchain env: CUDA_PATH=${CUDA_PATH:-<unset>} CUDACXX=${CUDACXX:-<unset>} cargo=$(command -v cargo || printf '<absent>') nvcc=$(command -v nvcc || printf '<absent>')"
    fi
}

should_build() {
    local name="$1"
    if [[ -z "${ONLY_LIST}" ]]; then
        return 0
    fi
    csv_contains "${ONLY_LIST}" "${name}"
}

is_commit_sha() {
    local ref="$1"
    [[ "${ref}" =~ ^[0-9a-f]{7,40}$ ]]
}

link_verified_binary() {
    local label="$1"
    local link_dest="$2"
    shift 2
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] verify executable candidate for ${label} and link -> ${link_dest}"
        LAST_BUILD_STATUS="dry-run"
        return 0
    fi
    local cand
    for cand in "$@"; do
        if [[ -x "${cand}" ]]; then
            run_cmd ln -sf "${cand}" "${link_dest}"
            LAST_BUILD_STATUS="built"
            return 0
        fi
    done
    log_error "Expected executable for ${label} not found among: $*"
    LAST_BUILD_STATUS="failed"
    return 1
}

record_manifest_entry() {
    local name="$1"
    local repo="$2"
    local ref="$3"
    local bin_path="$4"
    local status="$5"
    local rev="dry-run"
    if [[ "${DRY_RUN}" -eq 0 && -d "${SRC_DIR}/${name}/.git" ]]; then
        rev="$(git -C "${SRC_DIR}/${name}" rev-parse --short HEAD 2>/dev/null || printf 'unknown')"
    elif [[ "${DRY_RUN}" -eq 0 && "${name}" == "emoe" && -d "${REPO_ROOT}/.git" ]]; then
        rev="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || printf 'local')"
    fi
    MANIFEST_ENTRIES+=("{\"name\":\"${name}\",\"repo\":\"${repo}\",\"ref\":\"${ref}\",\"rev\":\"${rev}\",\"binary\":\"${bin_path}\",\"status\":\"${status}\"}")
}

clone_or_update() {
    local name="$1"
    local repo="$2"
    local ref="$3"
    local dest="${SRC_DIR}/${name}"
    if [[ -d "${dest}/.git" ]]; then
        run_cmd git -C "${dest}" fetch --depth 1 origin "${ref}"
        run_cmd git -C "${dest}" checkout --force FETCH_HEAD
    elif is_commit_sha "${ref}"; then
        # git clone --branch rejects raw commit SHAs; init + shallow fetch supports them.
        run_cmd mkdir -p "${dest}"
        run_cmd git -C "${dest}" init
        run_cmd git -C "${dest}" remote add origin "${repo}"
        run_cmd git -C "${dest}" fetch --depth 1 origin "${ref}"
        run_cmd git -C "${dest}" checkout --force FETCH_HEAD
    else
        ensure_dir "${SRC_DIR}" 0755
        run_cmd git clone --depth 1 --branch "${ref}" "${repo}" "${dest}"
    fi
}

build_llama_cpp() {
    log_step "Building llama.cpp (ggml-org/llama.cpp, CUDA sm_${CUDA_ARCH})"
    clone_or_update "llama.cpp" "${LLAMA_CPP_REPO}" "${LLAMA_CPP_REF}"
    local src="${SRC_DIR}/llama.cpp"
    local bld="${src}/build"
    local cmake_extra=()
    if [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; then
        cmake_extra+=("-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
    fi
    run_cmd cmake -S "${src}" -B "${bld}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        ${cmake_extra[@]+"${cmake_extra[@]}"} \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_CURL=OFF
    run_cmd cmake --build "${bld}" --config Release -j "${BUILD_JOBS}" --target llama-server llama-cli llama-bench
    local status="dry-run"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        local ok=1
        link_verified_binary "llama-server" "${BIN_DIR}/llama-server" "${bld}/bin/llama-server" || ok=0
        link_verified_binary "llama-cli" "${BIN_DIR}/llama-cli" "${bld}/bin/llama-cli" || ok=0
        link_verified_binary "llama-bench" "${BIN_DIR}/llama-bench" "${bld}/bin/llama-bench" || ok=0
        if (( ok == 1 )); then
            status="built"
        else
            status="failed"
        fi
    else
        link_verified_binary "llama-server" "${BIN_DIR}/llama-server" "${bld}/bin/llama-server"
    fi
    record_manifest_entry "llama.cpp" "${LLAMA_CPP_REPO}" "${LLAMA_CPP_REF}" "${BIN_DIR}/llama-server" "${status}"
}

build_xolotl() {
    log_step "Building Xolotl (Indras-Mirror/Xolotl, 3-tier MoE sm_${CUDA_ARCH})"
    clone_or_update "xolotl" "${XOLOTL_REPO}" "${XOLOTL_REF}"
    local src="${SRC_DIR}/xolotl"
    local bld="${src}/build"
    local cmake_extra=()
    if [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; then
        cmake_extra+=("-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
    fi
    run_cmd cmake -S "${src}" -B "${bld}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        ${cmake_extra[@]+"${cmake_extra[@]}"} \
        -DLLAMA_BUILD_SERVER=ON
    run_cmd cmake --build "${bld}" --config Release -j "${BUILD_JOBS}"
    LAST_BUILD_STATUS="failed"
    link_verified_binary "xolotl-server" "${BIN_DIR}/xolotl-server" \
        "${bld}/bin/xolotl-server" "${bld}/bin/llama-server" || true
    record_manifest_entry "xolotl" "${XOLOTL_REPO}" "${XOLOTL_REF}" "${BIN_DIR}/xolotl-server" "${LAST_BUILD_STATUS}"
}

build_colibri() {
    log_step "Building colibri (JustVugg/colibri, O_DIRECT + lookahead sm_${CUDA_ARCH})"
    clone_or_update "colibri" "${COLIBRI_REPO}" "${COLIBRI_REF}"
    local src="${SRC_DIR}/colibri"
    local bld="${src}/build"
    local status="skipped"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] detect CMakeLists.txt or Makefile in ${src} and build with CUDA_ARCH=${CUDA_ARCH}"
        log_info "[DRY-RUN] verify built colibri binary and link -> ${BIN_DIR}/colibri-server"
        status="dry-run"
    elif [[ -f "${src}/CMakeLists.txt" ]]; then
        local cmake_extra=()
        if [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; then
            cmake_extra+=("-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
        fi
        run_cmd cmake -S "${src}" -B "${bld}" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
            ${cmake_extra[@]+"${cmake_extra[@]}"}
        run_cmd cmake --build "${bld}" -j "${BUILD_JOBS}"
        link_verified_binary "colibri-server" "${BIN_DIR}/colibri-server" \
            "${bld}/colibri" "${bld}/bin/colibri" "${bld}/colibri-server" || true
        status="${LAST_BUILD_STATUS}"
    elif [[ -f "${src}/Makefile" ]]; then
        run_cmd make -C "${src}" -j "${BUILD_JOBS}" CUDA_ARCH="sm_${CUDA_ARCH}"
        link_verified_binary "colibri-server" "${BIN_DIR}/colibri-server" \
            "${src}/colibri" "${src}/build/colibri" || true
        status="${LAST_BUILD_STATUS}"
    else
        log_warn "colibri build system not auto-detected in ${src}; review upstream README (marking skipped)."
        status="skipped"
    fi
    record_manifest_entry "colibri" "${COLIBRI_REPO}" "${COLIBRI_REF}" "${BIN_DIR}/colibri-server" "${status}"
}

build_open_jet() {
    log_step "Building open-jet (L-Forster/open-jet, Qwen3.8-27B sm_${CUDA_ARCH} megakernel)"
    clone_or_update "open-jet" "${OPEN_JET_REPO}" "${OPEN_JET_REF}"
    local src="${SRC_DIR}/open-jet"
    local bld="${src}/build"
    local status="skipped"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] cmake/cargo build ${src} targeting CUDA sm_${CUDA_ARCH}"
        log_info "[DRY-RUN] verify built open-jet binary and link -> ${BIN_DIR}/open-jet-server"
        status="dry-run"
    elif [[ -f "${src}/CMakeLists.txt" ]]; then
        local cmake_extra=()
        if [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; then
            cmake_extra+=("-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
        fi
        run_cmd cmake -S "${src}" -B "${bld}" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
            ${cmake_extra[@]+"${cmake_extra[@]}"}
        run_cmd cmake --build "${bld}" -j "${BUILD_JOBS}"
        link_verified_binary "open-jet-server" "${BIN_DIR}/open-jet-server" \
            "${bld}/open-jet" "${bld}/bin/open-jet" "${bld}/open-jet-server" || true
        status="${LAST_BUILD_STATUS}"
    elif [[ -f "${src}/Cargo.toml" ]]; then
        run_cmd cargo build --manifest-path "${src}/Cargo.toml" --release
        link_verified_binary "open-jet-server" "${BIN_DIR}/open-jet-server" \
            "${src}/target/release/open-jet" "${src}/target/release/open-jet-server" || true
        status="${LAST_BUILD_STATUS}"
    else
        log_warn "open-jet build system not auto-detected in ${src}; review upstream README (marking skipped)."
        status="skipped"
    fi
    record_manifest_entry "open-jet" "${OPEN_JET_REPO}" "${OPEN_JET_REF}" "${BIN_DIR}/open-jet-server" "${status}"
}

build_llama_swap() {
    log_step "Building llama-swap (mostlygeek/llama-swap)"
    clone_or_update "llama-swap" "${LLAMA_SWAP_REPO}" "${LLAMA_SWAP_REF}"
    local src="${SRC_DIR}/llama-swap"
    local status="dry-run"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] (cd ${src} && go build -o ${BIN_DIR}/llama-swap .)"
    elif have_cmd go; then
        run_sh "cd $(printf '%q' "${src}") && go build -o $(printf '%q' "${BIN_DIR}/llama-swap") ."
        if [[ -x "${BIN_DIR}/llama-swap" ]]; then
            status="built"
        else
            log_error "go build did not produce executable ${BIN_DIR}/llama-swap"
            status="failed"
        fi
    else
        log_error "Go compiler not found; install 'go' via pacman or download llama-swap release binary to ${BIN_DIR}/llama-swap."
        status="failed"
    fi
    record_manifest_entry "llama-swap" "${LLAMA_SWAP_REPO}" "${LLAMA_SWAP_REF}" "${BIN_DIR}/llama-swap" "${status}"
}

build_local_emoe() {
    log_step "Building local custom tiered MoE engine (engine/ + engine/cuda)"
    local eng_dir="${REPO_ROOT}/engine"
    local cuda_dir="${eng_dir}/cuda"
    local cuda_bld="${cuda_dir}/build"
    local cmake_extra=()
    if [[ "${ENABLE_LOCAL_CUDA}" != "OFF" && -n "${CMAKE_CUDA_COMPILER:-}" ]]; then
        cmake_extra+=("-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}")
    fi
    if [[ "${ENABLE_LOCAL_CUDA}" != "OFF" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log_info "[DRY-RUN] verify nvcc --version and sm_${CUDA_ARCH} CUDA build (and check 'emoe-cuda-ffi --features cuda')"
        elif have_cmd nvcc; then
            run_cmd nvcc --version
        else
            log_warn "nvcc not found in PATH or /opt/cuda/bin; building engine/cuda without CUDA (CPU ref only)."
        fi
    fi

    run_cmd cmake -S "${cuda_dir}" -B "${cuda_bld}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DEMOE_ENABLE_CUDA="${ENABLE_LOCAL_CUDA}" \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        ${cmake_extra[@]+"${cmake_extra[@]}"}
    run_cmd cmake --build "${cuda_bld}" -j "${BUILD_JOBS}"
    run_cmd ctest --test-dir "${cuda_bld}" --output-on-failure

    local cargo_features=""
    if [[ "${ENABLE_LOCAL_CUDA}" != "OFF" ]] && have_cmd nvcc; then
        cargo_features="--features emoe-cuda-ffi/cuda"
    fi
    if [[ -n "${cargo_features}" ]]; then
        run_sh "EMOE_CUDA_BUILD_DIR=$(printf '%q' "${cuda_bld}") cargo build --manifest-path $(printf '%q' "${eng_dir}/Cargo.toml") --workspace --release ${cargo_features}"
        log_info "Verify sm_${CUDA_ARCH} FFI parity on GPU host: EMOE_CUDA_BUILD_DIR=${cuda_bld} cargo test --manifest-path ${eng_dir}/Cargo.toml -p emoe-cuda-ffi --features cuda"
    else
        run_cmd cargo build --manifest-path "${eng_dir}/Cargo.toml" --workspace --release
        if [[ "${ENABLE_LOCAL_CUDA}" != "OFF" ]]; then
            log_info "Once nvcc is installed: EMOE_CUDA_BUILD_DIR=${cuda_bld} cargo test --manifest-path ${eng_dir}/Cargo.toml -p emoe-cuda-ffi --features cuda"
        fi
    fi

    local status="dry-run"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        local ok=1
        link_verified_binary "emoe" "${BIN_DIR}/emoe" "${eng_dir}/target/release/emoe" || ok=0
        link_verified_binary "emoe-pack" "${BIN_DIR}/emoe-pack" "${eng_dir}/target/release/emoe-pack" || ok=0
        link_verified_binary "emoe-sim" "${BIN_DIR}/emoe-sim" "${eng_dir}/target/release/emoe-sim" || ok=0
        if (( ok == 1 )); then
            status="built"
        else
            status="failed"
        fi
    else
        link_verified_binary "emoe" "${BIN_DIR}/emoe" "${eng_dir}/target/release/emoe"
    fi
    record_manifest_entry "emoe" "local://engine" "workspace" "${BIN_DIR}/emoe" "${status}"
}

write_manifest() {
    local ts engines_json="" entry
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    for entry in "${MANIFEST_ENTRIES[@]}"; do
        if [[ -z "${engines_json}" ]]; then
            engines_json="${entry}"
        else
            engines_json="${engines_json},${entry}"
        fi
    done
    local manifest_body
    manifest_body="{\"schema_version\":1,\"generated_at\":\"${ts}\",\"cuda_arch\":\"sm_${CUDA_ARCH}\",\"install_prefix\":\"${INSTALL_PREFIX}\",\"engines\":[${engines_json}]}\n"
    write_file_content "${INSTALL_PREFIX}/manifest.json" 0644 "${manifest_body}"
}

main() {
    if [[ -n "${ONLY_LIST}" ]]; then
        local item
        local items=()
        IFS=',' read -r -a items <<< "${ONLY_LIST}"
        for item in "${items[@]}"; do
            case "${item}" in
                llama.cpp|xolotl|colibri|open-jet|llama-swap|emoe) ;;
                *) die "Unknown engine '${item}' in --only. Valid: llama.cpp,xolotl,colibri,open-jet,llama-swap,emoe" ;;
            esac
        done
    fi

    require_linux_unless_dry_run "03-engines.sh"
    require_root_unless_dry_run

    setup_toolchains_env

    ensure_dir "${INSTALL_PREFIX}" 0755
    ensure_dir "${SRC_DIR}" 0755
    ensure_dir "${BIN_DIR}" 0755

    should_build "llama.cpp"  && build_llama_cpp
    should_build "xolotl"     && build_xolotl
    should_build "colibri"    && build_colibri
    should_build "open-jet"   && build_open_jet
    should_build "llama-swap" && build_llama_swap
    should_build "emoe"       && build_local_emoe

    write_manifest
    mark_step_done "03-engines"
    log_ok "Engine build step complete (manifest: ${INSTALL_PREFIX}/manifest.json)."
}

main
