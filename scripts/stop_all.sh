#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AIRE_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
if [ -f "$ROOT/.env" ]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

RUNTIME="${AIRE_DATA_ROOT:-$ROOT/runtime}"
PIDS="$RUNTIME/pids"

for name in backend turngate jev llm tts asr; do
  pidfile="$PIDS/${name}.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "[STOP] $name (PID $pid)"
      kill "$pid" || true
      for _ in 1 2 3 4 5; do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
      if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" || true
      fi
    fi
    rm -f "$pidfile"
  fi
done
echo "All AIRE services stopped."
