#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${AIRE_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

# Safely load .env line-by-line without shell execution (supports unquoted JSON values)
load_dotenv() {
  local env_file="$1"
  [ -f "$env_file" ] || return 0
  local line key val
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    [[ "$line" == export\ * ]] && line="${line#export }"
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    key="${key#"${key%%[![:space:]]*}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ "$val" =~ ^\"(.*)\"$ ]]; then
      val="${BASH_REMATCH[1]}"
    elif [[ "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    if [ -z "${!key+x}" ]; then
      export "${key}=${val}"
    fi
  done < "$env_file"
}

load_dotenv "$ROOT/.env"

RUNTIME="${AIRE_DATA_ROOT:-$ROOT/runtime}"
MODELS="${AIRE_MODELS_ROOT:-$ROOT/models}"
export AIRE_ROOT="$ROOT"
export AIRE_DATA_ROOT="$RUNTIME"
export AIRE_MODELS_ROOT="$MODELS"

ASR_PORT="${ASR_PORT:-8101}"
TTS_PORT="${TTS_PORT:-8102}"
TURN_PORT="${TURN_PORT:-8103}"
LOCAL_LLM_PORT="${LOCAL_LLM_PORT:-8104}"
PORT="${PORT:-8000}"

LOGS="$RUNTIME/logs"
PIDS="$RUNTIME/pids"
mkdir -p "$LOGS" "$PIDS"

start_proc() {
  local name="$1"
  local logfile="$LOGS/${name}.log"
  local pidfile="$PIDS/${name}.pid"
  shift
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "[SKIP] $name already running (PID $(cat "$pidfile"))"
    return
  fi
  echo "[START] $name -> $logfile"
  nohup "$@" >"$logfile" 2>&1 < /dev/null &
  echo $! >"$pidfile"
}

wait_health() {
  local name="$1"
  local url="$2"
  local tries="${3:-90}"
  local pidfile="$PIDS/${name}.pid"
  echo -n "[WAIT] $name ($url) "
  for ((i=1; i<=tries; i++)); do
    if curl -sf "$url" >/dev/null 2>&1; then
      echo "READY"
      return 0
    fi
    if [ -f "$pidfile" ]; then
      local pid
      pid="$(cat "$pidfile" 2>/dev/null || true)"
      if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
        echo "EXITED EARLY (PID $pid)! Last logs:"
        tail -n 30 "$LOGS/${name}.log" || true
        return 1
      fi
    fi
    echo -n "."
    sleep 1
  done
  echo "TIMEOUT! Last logs:"
  tail -n 30 "$LOGS/${name}.log" || true
  return 1
}

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME/cache/inductor"
export TRITON_CACHE_DIR="$RUNTIME/cache/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# 1. Start ASR (:8101, Qwen3-ASR-0.6B INT8 + CUDA Graph)
start_proc "asr" "$ROOT/services/asr_service/.venv/bin/python" "$ROOT/services/asr_service/server.py"
wait_health "asr" "http://127.0.0.1:${ASR_PORT}/health" 120

# 2. Start TTS (:8102, Qwen3-TTS-0.6B GGML CUDA FA Q8_0+Q8_0)
TTS_PY="$ROOT/services/tts_service/.venv_fast/bin/python"
if [ ! -x "$TTS_PY" ]; then
  TTS_PY="$ROOT/services/tts_service/.venv/bin/python"
fi
start_proc "tts" "$TTS_PY" "$ROOT/services/tts_service/server.py"
wait_health "tts" "http://127.0.0.1:${TTS_PORT}/health" 180

# 3. Start Local Offline LLM (:8104, Qwen3.5-2B-UD-Q5_K_XL llama.cpp CUDA FA)
if [ -x "$ROOT/services/llm_service/run_llm.sh" ]; then
  start_proc "llm" "$ROOT/services/llm_service/run_llm.sh"
  wait_health "llm" "http://127.0.0.1:${LOCAL_LLM_PORT}/health" 90
fi

# 4. Start CPU-Only TurnGate (:8103, Smart Turn v3.2 + ERes2Net Speaker + Qwen3.5-2B Semantic, 0 MiB VRAM!)
start_proc "turngate" env CUDA_VISIBLE_DEVICES="" "$ROOT/backend/.venv/bin/python" "$ROOT/services/turn_service/server.py"
wait_health "turngate" "http://127.0.0.1:${TURN_PORT}/health" 60

# 5. Start Main AIRE Backend + Web SPA + /ws/voice + /ws/edge (:8000, CPU-only)
start_proc "backend" env CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ROOT:$ROOT/backend" \
  "$ROOT/backend/.venv/bin/python" -m uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
wait_health "backend" "http://127.0.0.1:${PORT}/api/health" 60

echo "=== ALL AIRE SERVICES RUNNING ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader 2>/dev/null || true
