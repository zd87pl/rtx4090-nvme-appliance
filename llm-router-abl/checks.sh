#!/usr/bin/env bash
# Correctness gates + paired benchmark for llm-router. CPU-only, mock upstreams only.
# Deliberately has NO GPU check: NemoChonk occupying the GPU is expected.
# Env: BENCH_OUT (json path), REF_BIN (optional reference binary), REF_METRIC (default 100), SKIP_GATES=1, SAVE_BIN
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
MOD="$ROOT/appliance/router"
STATE="${ABL_STATE:-$HOME/.cache/abl-llm-router}"
export ABL_STATE="$STATE"
mkdir -p "$STATE"
WORK="$(mktemp -d "$STATE/work.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
OUT="${BENCH_OUT:-$WORK/out.json}"
sbx() { "$HERE/sandbox.sh" "$WORK" "$WORK/mod" "$@"; }

mkdir -p "$WORK/mod/cmd/llm-router"
cp "$MOD/go.mod" "$WORK/mod/"
find "$MOD/cmd/llm-router" -maxdepth 1 -type f -name '*.go' -exec cp {} "$WORK/mod/cmd/llm-router/" \;
# Always run the original tests, whatever happened to the working tree.
cp "$HERE"/orig_tests/*.go "$WORK/mod/cmd/llm-router/"

if grep -nE '"(os/exec|unsafe|plugin|C)"|//go:linkname' "$WORK"/mod/cmd/llm-router/*.go; then
  echo "GATE FAIL: forbidden import"; exit 1
fi
sbx gofmt -w cmd/llm-router
echo "== go vet";   sbx go vet ./...
echo "== go test";  sbx timeout 120 go test -count=1 ./...
echo "== go test -race"; sbx timeout 300 go test -race -count=1 ./...
echo "== darwin build"; sbx env GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build -o /dev/null ./cmd/llm-router
sbx env CGO_ENABLED=0 go build -trimpath -o "$WORK/cand" ./cmd/llm-router
if [ -n "${SAVE_BIN:-}" ]; then cp "$WORK/cand" "$SAVE_BIN"; fi

BENCH="$STATE/routerbench-$(cat "$HERE"/bench/*.go | sha256sum | cut -c1-12)"
if [ ! -x "$BENCH" ]; then
  (cd "$HERE/bench" && CGO_ENABLED=0 GOFLAGS=-buildvcs=false go build -o "$BENCH" .)
fi
cp "$BENCH" "$WORK/routerbench"
flags=(-cand "$WORK/cand" -out "$WORK/out.json")
if [ -n "${REF_BIN:-}" ]; then cp "$REF_BIN" "$WORK/ref"; flags+=(-ref "$WORK/ref"); fi
if [ -n "${SKIP_GATES:-}" ]; then flags+=(-skip-gates); fi
echo "== black-box gates + benchmark"
pin=()
if [ "$(nproc)" -ge 32 ]; then pin=(taskset -c 0-15); fi
set +e
"${pin[@]}" "$HERE/sandbox.sh" "$WORK" "$WORK" timeout 400 "$WORK/routerbench" "${flags[@]}" > "$WORK/bench.log" 2>&1
rc=$?
set -e
cat "$WORK/bench.log"
[ $rc -eq 0 ] || exit $rc
cp "$WORK/out.json" "$OUT"
ratio="$(sed -n 's/^RATIO=//p' "$WORK/bench.log")"
awk -v a="${REF_METRIC:-100}" -v b="$ratio" 'BEGIN{printf "METRIC=%.4f\n", a*b}'
