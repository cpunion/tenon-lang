#!/usr/bin/env bash
# Execute freestanding Tenon objects on a Cortex-M4 and RV32 machine in QEMU.
set -euo pipefail
tenon=${TENON:-./target/release/tenon}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for cpu in cortex-m4 riscv32; do
    "$tenon" build tests/targets/wide_branches.tn --lib obj --opt O0 --target "$cpu" -o "$tmp/$cpu.o"
done
# Cortex-M semihosting SYS_EXIT_EXTENDED carries the return value to the host.
cat > "$tmp/arm.s" <<'ASM'
.syntax unified
.cpu cortex-m4
.thumb
.section .vectors,"a",%progbits
.word 0x20010000
.word reset
.text
.thumb_func
.global reset
reset:
    bl tenon_fn_main
    push {r0}
    ldr r2, =0x20026
    push {r2}
    mov r1, sp
    movs r0, #0x20
    bkpt 0xab
ASM
cat > "$tmp/arm.ld" <<'LINKER'
ENTRY(reset)
SECTIONS {
  . = 0;
  .vectors : { *(.vectors) }
  .text : { *(.text*) *(.rodata*) }
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) }
}
LINKER
clang --target=thumbv7em-none-eabi -c "$tmp/arm.s" -o "$tmp/arm.o"
ld.lld -T "$tmp/arm.ld" "$tmp/arm.o" "$tmp/cortex-m4.o" -o "$tmp/arm.elf"
# The RV32 virt board exposes the SiFive test finisher at 0x100000.
cat > "$tmp/rv.s" <<'ASM'
.text
.global _start
_start:
   li sp, 0x80040000
   call tenon_fn_main
   li t0, 0x100000
   beqz a0, success
   slli a0, a0, 16
   li t1, 0x3333
   or t1, t1, a0
   j finish
success:
   li t1, 0x5555
finish:
   sw t1, 0(t0)
   j finish
ASM
clang --target=riscv32-none-elf -march=rv32imac -mabi=ilp32 -c "$tmp/rv.s" -o "$tmp/rv.o"
ld.lld -Ttext=0x80000000 -e _start "$tmp/rv.o" "$tmp/riscv32.o" -o "$tmp/rv.elf"

python3 - "$tmp" <<'PY'
import subprocess
import sys

directory = sys.argv[1]
for program, options, elf in (
    ("qemu-system-arm", ["-M", "mps2-an386", "-semihosting"], "arm.elf"),
    ("qemu-system-riscv32", ["-M", "virt", "-bios", "none"], "rv.elf"),
):
    subprocess.run([program, *options, "-nographic", "-kernel", elf],
                   cwd=directory, check=True, timeout=20)
    print(program, "passed signed 64-bit arithmetic, branch and call checks")
PY
