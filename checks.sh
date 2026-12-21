#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 1. Protected file guard (check working tree diff against HEAD)
PROTECTED_REGEX='^(program\.md|checks\.sh|tools/|engine/crates/emoe-sim/|engine/crates/emoe-cli/|engine/cuda/|engine/crates/emoe-cuda-ffi/|appliance/)'
CHANGED="$(git diff --name-only HEAD; git ls-files --others --exclude-standard)"
if echo "$CHANGED" | grep -E "$PROTECTED_REGEX" >/dev/null 2>&1; then
  echo "ERROR: protected_file_touched:"
  echo "$CHANGED" | grep -E "$PROTECTED_REGEX"
  exit 2
fi

# 2. Full Rust workspace tests
cargo test --manifest-path engine/Cargo.toml --workspace --quiet

# 3. Release build
cargo build --manifest-path engine/Cargo.toml --workspace --release --quiet

# 4. Deterministic multi-workload benchmark
OUT_ARG=()
if [[ -n "${BENCH_OUT:-}" ]]; then
  OUT_ARG=(--out "${BENCH_OUT}")
fi
python3 tools/bench_ratchet.py "${OUT_ARG[@]}"
echo "checks passed"
