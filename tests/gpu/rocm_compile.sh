#!/usr/bin/env bash
set -euo pipefail

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
rocm=${ROCM_PATH:-/opt/rocm}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

cd "$repo"
"${CC:-cc}" -O2 -Wall -Wextra -I"$rocm/include" tests/gpu/rocm_compile.c \
  tests/gpu/rocm_kernel_source.c -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" \
  -lhiprtc -ldl -lm -o "$work/rocm-compile"

for arch in gfx900 gfx942 gfx1100 gfx1200; do
  code="$work/$arch.hsaco"
  "$work/rocm-compile" "$arch" > "$code"
  count=$(readelf --wide --dyn-syms "$code" | awk '$NF ~ /\.kd$/ { count++ } END { print count + 0 }')
  if [[ "$count" -ne 1 ]]; then
    printf '%s: expected 1 kernel entry (tn_rocm_saxpy_probe), found %s\n' "$arch" "$count" >&2
    exit 1
  fi
  printf '%s: verified %s kernel entries\n' "$arch" "$count"
done
