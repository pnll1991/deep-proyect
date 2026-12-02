#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export PATH="/opt/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

HOST="${DEEP_PROYECT_HOST:-127.0.0.1}"
PORT="${DEEP_PROYECT_PORT:-18000}"
CONFIG="${DEEP_PROYECT_CONFIG:-docs/inkling2-mini/deep-proyect.json}"

exec "$PY" serve/server.py \
  --engine maya \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
