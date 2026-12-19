#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end demo for macOS and Linux.
# Packs a synthetic .emoe model into a temporary directory, runs verify/inspect,
# compares workloads & speculative policies in `emoe sim`, runs `emoe bench-io`,
# and runs `PYTHONPATH=appliance python3 -m bench --mock`. Cleans up on exit.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/emoe-demo.XXXXXX")"

cleanup() {
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

EMOE_BIN="${EMOE_BIN:-${REPO_ROOT}/engine/target/release/emoe}"
if [[ ! -x "${EMOE_BIN}" ]]; then
  echo "[demo] Building engine release binary..."
  cargo build --manifest-path "${REPO_ROOT}/engine/Cargo.toml" --workspace --release
fi

MODEL_PATH="${WORK_DIR}/demo-synth.emoe"
BENCH_DIR="${WORK_DIR}/bench"
mkdir -p "${BENCH_DIR}"

echo "=== 1. emoe pack (synthetic, mixed quant, 4096B-aligned) ==="
"${EMOE_BIN}" pack \
  --output "${MODEL_PATH}" \
  --name "demo-moe" \
  --layers 8 \
  --experts 64 \
  --top-k 2 \
  --slab-bytes 65536 \
  --mixed-quant

echo
echo "=== 2. emoe verify ==="
"${EMOE_BIN}" verify "${MODEL_PATH}"

echo
echo "=== 3. emoe inspect ==="
"${EMOE_BIN}" inspect "${MODEL_PATH}" --show-slabs 4

echo
echo "=== 4. emoe sim (32L x 64E, top_k=4: zipf-markov / phase-shift / uniform-adversarial) ==="
for workload in zipf-markov phase-shift uniform-adversarial; do
  echo "--- workload: ${workload} ---"
  "${EMOE_BIN}" sim --workload "${workload}" --tokens 256
done

echo
echo "=== 5. emoe bench-io ==="
IO_BACKEND="posix"
if [[ "$(uname -s)" == "Darwin" ]]; then
  IO_BACKEND="posix-nocache"
fi
"${EMOE_BIN}" bench-io --model "${MODEL_PATH}" --backend "${IO_BACKEND}" --iterations 128 --verify-crc

echo
echo "=== 6. PYTHONPATH=appliance python3 -m bench --mock ==="
PYTHONPATH="${REPO_ROOT}/appliance" python3 -m bench \
  --mock \
  --runs 2 \
  --warmup 0 \
  --emoe-bin "${EMOE_BIN}" \
  --output-dir "${BENCH_DIR}"
ls -1 "${BENCH_DIR}"
