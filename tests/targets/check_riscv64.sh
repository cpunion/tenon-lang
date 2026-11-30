#!/usr/bin/env bash
# Execute the LLVM-generated RISC-V Linux program without a cross libc.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${TENON:-./target/release/tenon}" build tests/gpu/wasm_precision.tn --target linux-riscv64 \
    --lib obj --opt O0 -o "$tmp/precision.o"
cat > "$tmp/start.S" <<'ASM'
.text
.global _start
_start:
    call tenon_fn_main
    li a7, 93
    ecall
ASM
clang --target=riscv64-linux-gnu -march=rv64gc -mabi=lp64d -c "$tmp/start.S" -o "$tmp/start.o"
ld.lld -static "$tmp/start.o" "$tmp/precision.o" -o "$tmp/precision"
qemu-riscv64 "$tmp/precision"
