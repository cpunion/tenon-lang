#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
APP="$ROOT/apps/taut-ai-bench/webgpu"
TAUT="${TAUT_BIN:-$ROOT/target/release/taut}"

mkdir -p "$APP/dist"
"$TAUT" build --target wasm32 --opt O2 -o "$APP/dist/webgpu_llama.wasm" "$APP/webgpu_llama.taut"
# Emit single-source WebGPU WGSL shaders from Pure-Taut `@kernel` definitions
"$TAUT" check "$ROOT/apps/taut-ai-bench/kernels/ai_kernels.taut" >/dev/null
"$TAUT" build --emit-wgsl "$APP/dist/ai_kernels.wgsl" -o "/tmp/taut_ai_kernels_stub_$$" "$ROOT/apps/taut-ai-bench/kernels/ai_kernels.taut" >/dev/null 2>&1 || true
rm -f "/tmp/taut_ai_kernels_stub_$$"
test -s "$APP/dist/webgpu_llama.wasm"
test -s "$APP/dist/ai_kernels.wgsl"

echo "[pure-taut-webgpu] Built Pure-Taut WebGPU LLM bundle:"
ls -lh "$APP/dist/webgpu_llama.wasm" "$APP/dist/ai_kernels.wgsl" "$APP/webgpu_hal.mjs"
