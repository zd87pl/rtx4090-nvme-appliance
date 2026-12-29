#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="abl-dsv41-novel"
if screen -list | grep -q "\.${SESSION}"; then
  echo "Session ${SESSION} already running."
  exit 0
fi
screen -dmS "${SESSION}" bash -lc "export PATH=\$HOME/.local/bin:\$PATH; cd ${HERE}/..; python3 dsv41-novel/run_loop.py 2>&1 | tee -a dsv41-novel/runs/loop.log"
echo "Launched screen session ${SESSION}. Attach: screen -r ${SESSION} | Log: tail -f ${HERE}/runs/loop.log"
