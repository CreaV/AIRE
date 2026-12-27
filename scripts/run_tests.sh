#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AIRE_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PY="$ROOT/backend/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

cd "$ROOT"
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ROOT:$ROOT/backend" "$PY" -m pytest -q "$@"
