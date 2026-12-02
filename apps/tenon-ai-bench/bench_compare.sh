#!/usr/bin/env bash
# apps/tenon-ai-bench/bench_compare.sh
# Head-to-Head Benchmark: 100% Pure-Tenon Metal (`@kernel` MSL) vs. Python PyTorch MPS / Tenon-Python Interop
#
# Runs the EXACT SAME real weights & prompts on both engines:
#   1. LLM: /tmp/models/v14/Llama-3.2-1B-Instruct-Q8_0.gguf (1.24B, 16 layers, 128k vocab, 64 tok)
#   2. Image Gen: stabilityai/sd-turbo FP16 safetensors (CLIP ViT-H/14 + SD-2.1 UNet + AutoencoderKL VAE, 512x512, 1-step & 4-step)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TENON="${TENON:-$ROOT/target/release/tenon}"
PY="${PY:-$ROOT/apps/tenon-ai-studio/.venv/bin/python}"
LLM_MODEL="${PURE_LLAMA_MODEL:-/tmp/models/v14/Llama-3.2-1B-Instruct-Q8_0.gguf}"
SD_DIR="${PURE_SD_MODEL_DIR:-/Users/lijie/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2}"

PURE_BIN="/tmp/pure_tenon_ai"
PY_CLIENT="/tmp/tenon_py_client"

echo "=== [1/5] Building Pure-Tenon Unified AI Binary & Tenon-Python IPC Client ==="
"$TENON" build --opt O3 -o "$PURE_BIN" "$ROOT/apps/tenon-ai-bench/pure_tenon/main.tn"
"$TENON" build --opt O3 -o "$PY_CLIENT" "$ROOT/apps/tenon-ai-bench/python_interop/tenon_py_client.tn"
PURE_KB=$(( $(stat -f%z "$PURE_BIN") / 1024 ))
CLIENT_KB=$(( $(stat -f%z "$PY_CLIENT") / 1024 ))
echo "Pure-Tenon unified binary size: ${PURE_KB} KiB (LLM + SD-Turbo + PNG encoder)"
echo "Tenon->Python client size:      ${CLIENT_KB} KiB (+ Python/PyTorch/diffusers venv)"

echo ""
echo "=== [2/5] Running 100% Pure-Tenon Llama-3.2-1B-Instruct (Q8_0 GGUF) ==="
PURE_BENCH_MODE=llama PURE_LLAMA_MODEL="$LLM_MODEL" "$PURE_BIN" | tee /tmp/bench_pure_llama.log

echo ""
echo "=== [3/5] Running Python PyTorch MPS Llama-3.2-1B-Instruct (SAME Q8_0 GGUF -> FP16) ==="
"$PY" "$ROOT/apps/tenon-ai-bench/python_interop/py_llm_worker.py" --model "$LLM_MODEL" | tee /tmp/bench_py_llama.log

echo ""
echo "=== [4/5] Running 100% Pure-Tenon stabilityai/sd-turbo (512x512, 1-step & 4-step) ==="
PURE_BENCH_MODE=sd PURE_SD_MODEL_DIR="$SD_DIR" "$PURE_BIN" | tee /tmp/bench_pure_sd.log

echo ""
echo "=== [5/5] Running Python PyTorch MPS + diffusers stabilityai/sd-turbo & Tenon->Python HTTP IPC ==="
"$PY" "$ROOT/apps/tenon-ai-bench/python_interop/py_sd_worker.py" --model-dir "$SD_DIR" | tee /tmp/bench_py_sd.log

# End-to-End Tenon -> Python HTTP IPC verification (live workers on ports 18901 & 18902)
"$PY" "$ROOT/apps/tenon-ai-bench/python_interop/py_llm_worker.py" --model "$LLM_MODEL" --serve --port 18901 >/tmp/bench_llm_srv.log 2>&1 &
LLM_PID=$!
"$PY" "$ROOT/apps/tenon-ai-bench/python_interop/py_sd_worker.py" --model-dir "$SD_DIR" --serve --port 18902 >/tmp/bench_sd_srv.log 2>&1 &
SD_PID=$!
trap 'kill $LLM_PID $SD_PID 2>/dev/null || true' EXIT

for port in 18901 18902; do
    for _ in $(seq 1 60); do
        if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done
done

echo ""
echo "=== Tenon -> Python HTTP IPC End-to-End Run ==="
"$PY_CLIENT" | tee /tmp/bench_py_ipc.log

echo ""
echo "=== SUMMARY METRICS ==="
grep "JSON_METRIC=" /tmp/bench_pure_llama.log /tmp/bench_py_llama.log /tmp/bench_pure_sd.log /tmp/bench_py_sd.log || true
