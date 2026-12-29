#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="abl-llm-router"
if screen -list | grep -q "\.${SESSION}"; then
  echo "Session ${SESSION} already running."
  exit 0
fi
mkdir -p "$HERE/runs"
screen -dmS "$SESSION" bash -c "export PATH=\$HOME/.local/bin:\$PATH ABL_ATTEMPTS=${ABL_ATTEMPTS:-12}; cd $HERE/..; python3 -u llm-router-abl/run_loop.py 2>&1 | tee -a llm-router-abl/runs/loop.log"
echo "Launched screen session $SESSION. Attach: screen -r $SESSION | Log: tail -f $HERE/runs/loop.log"
