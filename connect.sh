#!/usr/bin/env bash
# Forward remote GPU host :8000 -> local http://localhost:8000 (enables browser microphone secure context!)
set -euo pipefail
HOST="${AIRE_REMOTE_HOST:-${AIRE_SSH_HOST:-user@your-gpu-host}}"
PORT="${AIRE_PORT:-8000}"
echo "Opening AIRE SSH tunnel: http://localhost:${PORT} -> ${HOST}:${PORT}"
echo "Tip: set AIRE_REMOTE_HOST=user@host before running if not configured in ~/.ssh/config"
exec ssh -4 -N -L "${PORT}:127.0.0.1:${PORT}" "${HOST}"
