#!/usr/bin/env bash
# Run from the repository root. Requires Node, glslc, Vulkan and IREE.
set -euo pipefail
taut=${TAUT:-./target/release/taut}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

run_wasm() {
    node -e '
        const module_ = new WebAssembly.Module(require("fs").readFileSync(process.argv[1]));
        const imports = WebAssembly.Module.imports(module_);
        if (imports.length) throw Error(JSON.stringify(imports));
        const actual = new WebAssembly.Instance(module_).exports.main();
        if (actual !== 0n) throw Error(process.argv[1] + " returned " + actual);
    ' "$1"
}
for opt in O0 O2 O3; do
    "$taut" build tests/gpu/scalar_math.taut --target wasm32 --opt "$opt" -o "$tmp/math.wasm"
    run_wasm "$tmp/math.wasm"
done
"$taut" build-wasm tests/gpu/wasm_precision.taut -o "$tmp/mvp.wasm"
run_wasm "$tmp/mvp.wasm"
"$taut" build tests/gpu/wasm_precision.taut --target wasm32 -o "$tmp/full.wasm"
run_wasm "$tmp/full.wasm"
# A sqrt-only program needs no target C math archive.
echo 'pub fn main() Int { (gpu_sqrt(9.0 as Float32) as Int) - 3 }' > "$tmp/sqrt.taut"
WASI_SYSROOT="$tmp/missing" "$taut" build "$tmp/sqrt.taut" --target wasm32 -o "$tmp/sqrt.wasm"
run_wasm "$tmp/sqrt.wasm"

"$taut" build tests/gpu/pointwise_sub.taut -o "$tmp/host" \
    --emit-spirv-glsl "$tmp/pointwise.comp" --emit-stablehlo "$tmp/pointwise.mlir"
glslc -fshader-stage=compute -mfmt=c "$tmp/pointwise.comp" -o "$tmp/pointwise.spv.inc"
cc -g -O2 -I"$tmp" tests/gpu/pointwise_vulkan.c -lm -ldl -o "$tmp/vulkan"
if ! "$tmp/vulkan"; then
    if command -v gdb >/dev/null; then
        gdb --batch -ex run -ex bt --args "$tmp/vulkan" >&2 || true
    fi
    exit 1
fi
iree-compile "$tmp/pointwise.mlir" --iree-hal-target-backends=llvm-cpu \
    --iree-llvmcpu-target-cpu=host -o "$tmp/pointwise.vmfb"
iree-run-module --module="$tmp/pointwise.vmfb" --device=local-task --function=difference \
    '--input=8xf32=3 4 5 6 7 8 9 10' '--input=8xf32=-2 0 2 4 6 8 10 12' \
    '--expected_output=8xf32=10 0 -6 -8 -6 0 10 24'

check_rejection() {
    if "$@" > "$tmp/diagnostic" 2>&1; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
    grep -F 'StableHLO cannot lower @gpu.kernel `bounded`' "$tmp/diagnostic"
}
check_rejection "$taut" build tests/gpu/bounded_copy.taut -o "$tmp/host" --emit-stablehlo "$tmp/gather.mlir"
test ! -e "$tmp/gather.mlir"
sed 's/pub fn main() Int { 0 }/pub fn main() Int { let data = gpu_embedded_stablehlo(); 0 }/' tests/gpu/bounded_copy.taut > "$tmp/embedded.taut"
check_rejection "$taut" run "$tmp/embedded.taut"
check_rejection "$taut" build "$tmp/embedded.taut" -o "$tmp/embedded"
