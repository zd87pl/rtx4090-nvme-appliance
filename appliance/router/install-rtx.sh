#!/usr/bin/env bash
# Install llama-swap + the unified llm-router as systemd --user services on rtx.
# No sudo required. Does not touch /models/deepseek-v4.1-flash or any download.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

mkdir -p "$HOME/.local/bin" "$HOME/.config/llama-swap" "$HOME/.config/llm-router" "$HOME/.config/systemd/user"

(cd "$HERE" && CGO_ENABLED=0 go build -trimpath -o "$HOME/.local/bin/llm-router" ./cmd/llm-router)
(cd "$HERE" && CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -o "$HOME/.local/bin/llm-router-darwin-arm64" ./cmd/llm-router)

install -m 0644 "$REPO/appliance/config/live/llama-swap.rtx.yaml" "$HOME/.config/llama-swap/llama-swap.rtx.yaml"
install -m 0644 "$HERE/config/router.rtx.json" "$HOME/.config/llm-router/router.json"
install -m 0644 "$HERE/systemd/llama-swap.service" "$HOME/.config/systemd/user/llama-swap.service"
install -m 0644 "$HERE/systemd/llm-router.service" "$HOME/.config/systemd/user/llm-router.service"

"$HOME/.local/bin/llama-swap" -config "$HOME/.config/llama-swap/llama-swap.rtx.yaml" -validate

systemctl --user daemon-reload
systemctl --user enable --now llama-swap.service llm-router.service
systemctl --user --no-pager --full status llama-swap.service llm-router.service || true
