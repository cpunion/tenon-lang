#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
DIR="$(cd "$(dirname "$0")" && pwd)"
TAUT="${ROOT}/target/release/taut"
if [ ! -x "$TAUT" ]; then
  (cd "$ROOT" && cargo build --release --bin taut)
fi
mkdir -p "$DIR/dist"
"$TAUT" build --target wasm32 --emit-mjs "$DIR/dist/openui.mjs" -o "$DIR/dist/openui.wasm" "$ROOT/examples/dogfood/openui_wasm_kernel.taut"
echo "Taut Web Playground ready -> http://127.0.0.1:8791/"
cd "$DIR" && python3 -m http.server 8791 --bind 127.0.0.1
