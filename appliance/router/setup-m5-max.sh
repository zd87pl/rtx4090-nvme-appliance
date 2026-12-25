#!/usr/bin/env bash
# Enable the M5 Max local mirror of the unified Tailscale LLM router.
#
# Run on the M5 Max (0x7d0s-macbook-pro) from a checkout of this repo:
#   bash appliance/router/setup-m5-max.sh
#
# Result: llm-router runs as a launchd user agent on 127.0.0.1:4000 and the Mac's
# Tailscale IPv4 :4000. M5/MLX models go to the local MLX server (default
# http://127.0.0.1:8081, mlx_vlm.server with Qwen4-35B; override with M5_UPSTREAM=...), rtx models go over
# Tailscale to the rtx router at http://rtx.taila9f75f.ts.net:4000 (one WAN hop).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M5_UPSTREAM="${M5_UPSTREAM:-http://127.0.0.1:8081}"
BIN_DIR="$HOME/.local/bin"
CFG_DIR="$HOME/.config/llm-router"
PLIST="$HOME/Library/LaunchAgents/com.zd87pl.llm-router.plist"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "setup-m5-max.sh must run on the M5 Max (macOS)." >&2
  exit 1
fi

mkdir -p "$BIN_DIR" "$CFG_DIR" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

if command -v go >/dev/null 2>&1; then
  echo "Building llm-router (darwin/arm64)..."
  (cd "$HERE" && CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -o "$BIN_DIR/llm-router" ./cmd/llm-router)
elif [[ -x "$HERE/dist/llm-router-darwin-arm64" ]]; then
  install -m 0755 "$HERE/dist/llm-router-darwin-arm64" "$BIN_DIR/llm-router"
else
  echo "Go is not installed and no prebuilt dist/llm-router-darwin-arm64 found." >&2
  echo "Install Go (brew install go) or copy the binary from rtx:" >&2
  echo "  scp saryd@rtx.taila9f75f.ts.net:~/.local/bin/llm-router-darwin-arm64 $BIN_DIR/llm-router" >&2
  exit 1
fi

python3 - "$HERE/config/router.mac.json" "$CFG_DIR/router.json" "$M5_UPSTREAM" <<'PY'
import json, sys
src, dst, upstream = sys.argv[1:]
cfg = json.load(open(src))
cfg["m5_upstream"] = upstream
json.dump(cfg, open(dst, "w"), indent=2)
PY
sed "s#__HOME__#$HOME#g" "$HERE/launchd/com.zd87pl.llm-router.plist" > "$PLIST"

launchctl bootout "gui/$(id -u)" "$PLIST" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
launchctl kickstart -k "gui/$(id -u)/com.zd87pl.llm-router"

sleep 2
echo "--- local mirror health ---"
curl -fsS http://127.0.0.1:4000/health || true
echo
echo "Unified endpoint on the M5 Max: http://127.0.0.1:4000/v1 (local) and http://0x7d0s-macbook-pro.taila9f75f.ts.net:4000/v1 (tailnet)"
