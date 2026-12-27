#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AIRE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

load_dotenv() {
  local env_file="$1"
  [ -f "$env_file" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [ -z "$line" ] && continue
    case "$line" in
      \#*) continue ;;
      export\ *) line="${line#export }" ;;
    esac
    case "$line" in
      *=*)
        local key="${line%%=*}"
        local val="${line#*=}"
        key="${key%"${key##*[![:space:]]}"}"
        if [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
          if [[ "$val" == \"*\" && ${#val} -ge 2 ]]; then
            val="${val:1:${#val}-2}"
          elif [[ "$val" == \'*\' && ${#val} -ge 2 ]]; then
            val="${val:1:${#val}-2}"
          fi
          export "$key=$val"
        fi
        ;;
    esac
  done < "$env_file"
}

load_dotenv "$ROOT/.env"

RUNTIME="${AIRE_DATA_ROOT:-$ROOT/runtime}"
MODELS="${AIRE_MODELS_ROOT:-$ROOT/models}"
BIN_ROOT="${LLAMA_CPP_BIN_DIR:-$RUNTIME/bin/llama-cpp}"
MODEL_PATH="${LOCAL_LLM_MODEL_PATH:-$MODELS/Qwen3.5-2B-GGUF/Qwen3.5-2B-UD-Q5_K_XL.gguf}"
ALIAS="${LOCAL_LLM_ALIAS:-qwen3.5-2b-offline}"
HOST="${LOCAL_LLM_HOST:-127.0.0.1}"
PORT="${LOCAL_LLM_PORT:-8104}"
CTX_SIZE="${LOCAL_LLM_CTX:-16384}"
PARALLEL="${LOCAL_LLM_PARALLEL:-2}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "[AIRE-LLM] ERROR: GGUF model file not found at $MODEL_PATH" >&2
  exit 1
fi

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
    for d in "$base_venv"/lib/python*/site-packages/nvidia/"$sub"/lib; do
      if [ -d "$d" ]; then
        EXTRA_LIBS="$EXTRA_LIBS:$d"
      fi
    done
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
