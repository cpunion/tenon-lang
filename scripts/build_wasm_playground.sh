#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/site/playground"
OUT_WASM="${OUT_DIR}/tenon_playground.wasm"

cd "${ROOT_DIR}"

if ! rustup target list --installed | grep -qx "wasm32-unknown-unknown"; then
  echo "Installing wasm32-unknown-unknown target..."
  rustup target add wasm32-unknown-unknown
fi

echo "Building tenon-wasm-playground (wasm32-unknown-unknown, profile=wasm-release)..."
cargo build -p tenon-wasm-playground --target wasm32-unknown-unknown --profile wasm-release

SRC_WASM="${ROOT_DIR}/target/wasm32-unknown-unknown/wasm-release/tenon_wasm_playground.wasm"
mkdir -p "${OUT_DIR}"
cp "${SRC_WASM}" "${OUT_WASM}"

if command -v wasm-opt >/dev/null 2>&1; then
  echo "Optimizing with wasm-opt -Oz..."
  wasm-opt -Oz --enable-bulk-memory --enable-sign-ext --enable-mutable-globals -o "${OUT_WASM}.opt" "${OUT_WASM}"
  mv "${OUT_WASM}.opt" "${OUT_WASM}"
fi

SIZE_BYTES=$(wc -c < "${OUT_WASM}" | tr -d ' ')
SIZE_KB=$(awk "BEGIN { printf \"%.1f\", ${SIZE_BYTES} / 1024 }")
echo "Built ${OUT_WASM} (${SIZE_KB} KiB)"
