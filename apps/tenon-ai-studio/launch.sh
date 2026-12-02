#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP="$ROOT/apps/tenon-ai-studio"
TENON="${TENON_BIN:-$ROOT/target/release/tenon}"
MODEL="${TENON_MODEL:-/tmp/models/v6/Llama-3.2-1B-Instruct-Q4_0.gguf}"
AI_ADDR="${TENON_AI_ADDR:-127.0.0.1:8095}"
DIFF_PORT="${TENON_DIFF_PORT:-8096}"

echo "[launch] Building Tenon AI Studio native Metal binary..."
"$TENON" build --opt O2 -o /tmp/tenon_ai_studio "$APP/metal_server/main.tn"

DIFF_PID=""
cleanup() {
  if [ -n "$DIFF_PID" ]; then
    kill "$DIFF_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [ "${TENON_DISABLE_DIFFUSION:-0}" != "1" ] && [ -x "$APP/.venv/bin/python" ]; then
  echo "[launch] Starting Apple Silicon MPS Stable Diffusion worker on 127.0.0.1:$DIFF_PORT ..."
  "$APP/.venv/bin/python" "$APP/diffusion_worker.py" --host 127.0.0.1 --port "$DIFF_PORT" &
  DIFF_PID=$!
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:$DIFF_PORT/health" >/dev/null 2>&1; then
      echo "[launch] Diffusion worker READY!"
      break
    fi
    sleep 1
  done
  export TENON_IMAGE_WORKER="127.0.0.1:$DIFF_PORT"
fi

echo "[launch] Starting Tenon AI Studio at http://$AI_ADDR/ ..."
TENON_MODEL="$MODEL" TENON_AI_ADDR="$AI_ADDR" /tmp/tenon_ai_studio
