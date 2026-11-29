#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export PATH="/opt/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
elif [[ -x "/home/paolozky/bench-inkling/.venv/bin/python" ]]; then
  PY="/home/paolozky/bench-inkling/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

HOST="${PPROYECT_HOST:-127.0.0.1}"
PORT="${PPROYECT_PORT:-18000}"
CONFIG="${PPROYECT_CONFIG:-docs/inkling2-mini/pproyect.json}"

exec "$PY" serve/server.py \
  --engine maya \
  --config "$CONFIG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
