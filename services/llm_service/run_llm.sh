#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AIRE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
if [ -f "$ROOT/.env" ]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

RUNTIME="${AIRE_DATA_ROOT:-$ROOT/runtime}"
MODELS="${AIRE_MODELS_ROOT:-$ROOT/models}"
BIN_ROOT="${LLAMA_CPP_BIN_DIR:-$RUNTIME/bin/llama-cpp}"
MODEL_PATH="${LOCAL_LLM_MODEL_PATH:-$MODELS/Qwen3.5-2B-GGUF/Qwen3.5-2B-UD-Q5_K_XL.gguf}"
ALIAS="${LOCAL_LLM_ALIAS:-qwen3.5-2b-offline}"
HOST="${LOCAL_LLM_HOST:-127.0.0.1}"
PORT="${LOCAL_LLM_PORT:-8104}"
CTX_SIZE="${LOCAL_LLM_CTX:-8192}"
PARALLEL="${LOCAL_LLM_PARALLEL:-2}"

LLAMA_BIN="$(find "$BIN_ROOT" -maxdepth 3 -type f -name "llama-server" 2>/dev/null | head -n 1 || true)"
if [ -z "$LLAMA_BIN" ]; then
  LLAMA_BIN="$(command -v llama-server || true)"
fi
if [ -z "$LLAMA_BIN" ] || [ ! -x "$LLAMA_BIN" ]; then
  echo "[AIRE-LLM] ERROR: llama-server binary not found under $BIN_ROOT or PATH" >&2
  exit 1
fi
LLAMA_DIR="$(dirname "$LLAMA_BIN")"

EXTRA_LIBS="$LLAMA_DIR"
for base_venv in "$ROOT/services/tts_service/.venv_fast" "$ROOT/services/asr_service/.venv" "$ROOT/services/jev_service/.venv"; do
  for sub in cuda_runtime cublas cuda_nvrtc; do
    d="$base_venv/lib/python3.12/site-packages/nvidia/$sub/lib"
    if [ -d "$d" ]; then
      EXTRA_LIBS="$EXTRA_LIBS:$d"
    fi
  done
done
export LD_LIBRARY_PATH="${EXTRA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$LLAMA_BIN" \
  -m "$MODEL_PATH" \
  --alias "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  -ngl 99 \
  -c "$CTX_SIZE" \
  -np "$PARALLEL" \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  -fa on \
  --jinja \
  --reasoning off \
  --reasoning-budget 0 \
  --no-ui
