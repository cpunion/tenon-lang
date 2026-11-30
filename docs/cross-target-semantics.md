# Cross-target semantics and device measurements

The same Tenon source can take several different execution paths. This audit used independent expected outputs, checked the selected device on hosted graphs, and inspected the extents written by a bounded shader. Measurements were collected on 2026-11-30 on an Apple M4 Max. The comparison baseline was `97f30dc`. The CUDA compile checks used NVRTC 12.9.86. The StableHLO execution check used IREE 3.14.0 with its LLVM CPU backend.

## Execution evidence

| Path | What ran | Scope of the result |
| --- | --- | --- |
| Cranelift JIT and LLVM AOT | Fourteen seeded shader control-flow cases, Float32 math and rounding, one- and two-layer Float32 MLPs | Covers signed division/remainder, short-circuit side effects, lexical scope, matches, scalar math and the sampled graphs. The MLP suite also checks backend selection, fallback policy, output elements and live object counts. |
| Metal and WebGPU on Apple M4 Max | Both shader languages executed the same fourteen cases. Metal also executed the two hosted MLPs and the separate multi-row QKV projection fixture. | Independent control-flow results on both APIs. The QKV fixture covers the projection stage with odd feature width and extra launch groups. |
| Vulkan | Emitted GLSL went through glslc and the Vulkan runtime on MoltenVK. Linux CI runs the same test with Mesa software Vulkan. | Eight exact Float32 results at two invocations per group. All 248 output guard elements survived. This catches over-dispatch caused by an incorrect shader group size. |
| Standalone WebAssembly | Node instantiated and executed both the scalar MVP emitter and LLVM Wasm. The full math fixture ran at O0, O2 and O3. | Float32 rounding at 2²⁴, native-width arithmetic, calls and returns. Seven scalar math builtins include negative-domain NaNs and a nontrivial exponent. The tested modules have zero imports. |
| StableHLO | IREE compiled and executed a bounded raw kernel containing reversed operand order, subtraction, a local value and multiplication. | All eight elements matched. A gather outside the supported pointwise subset is rejected both at file export and when embedding the shader through JIT or AOT. Physical TPU execution remains open. |
| RISC-V Linux | QEMU executed the LLVM RV64GC LP64D object at O0 with a minimal Linux entry point. | A typed Float32 argument, arithmetic, comparisons, casts and the return ABI were exercised. This measures functional semantics under emulation. |
| Cortex-M4 and RV32 | Booted O0 freestanding Tenon objects in QEMU's MPS2-AN386 and RISC-V virt machines, with independent host exit readback. | Covers signed 64-bit arithmetic above 2³⁶ on 32-bit registers, positive and negative inputs, lexical shadowing, loops and calls. |
| Android and Windows | Emitted the precision fixture as Android AArch64 ELF and Windows ARM64 COFF. | Object emission and file headers only. Device execution, system ABI integration and efficiency still require target-specific runs. |
| NVIDIA CUDA | NVRTC produced PTX for both the bounded arithmetic shader and the multi-row QKV projection for compute capabilities 7.5, 8.9 and 12.0. | The updated QKV projection still needs device readback. Separate historical T4, L4 and Blackwell receipts cover the hosted MLPs on real hardware. |
| AMD ROCm | Existing CI compiles HIPRTC kernels for four architectures. The prior Radeon Cloud session loaded sixteen kernels and compared FP16 GEMM with a CPU reference. | The follow-up session timed out during HIP stream creation. This audit adds no new AMD numerical or performance measurement. |

Run `python3 tests/gpu/differential.py --webgpu --require-metal` and `python3 tests/gpu/check_mlp.py --expect metal` on a Metal device. Use `bash tests/gpu/check_cross_target.sh` for Wasm, Vulkan and IREE and `bash tests/targets/check_riscv64.sh` and `bash tests/targets/check_freestanding.sh` for the emulated CPUs. These scripts accept a `TENON` binary. LLVM Wasm links a target C math archive for exp, cos, sin, pow and tanh. Install wasi-libc and, if clang cannot discover its sysroot, set `WASI_SYSROOT` to the target root. Square root and reciprocal square root use the Wasm sqrt instruction. [CI setup](../.github/workflows/ci.yml)

## Hardware efficiency

The hosted benchmark alternates the CPU/Metal order across five fresh processes per configuration. Warm latency is the median of five per-process medians, each comprising seven calls. Times include the work the application pays for, including packing, launch and readback. All outputs and the selected backend are checked. [Runner](../benchmarks/gpu/hosted_mlp/run.py) · [Individual samples](../benchmarks/gpu/hosted_mlp/results_m4_max_97f30dc.json)

| Float32 square MLP | Warm CPU | Warm Metal | Cold CPU | Cold Metal |
| --- | ---: | ---: | ---: | ---: |
| One layer, width 64 | 0.144 ms | 0.447 ms | 0.149 ms | 75.795 ms |
| One layer, width 128 | 1.396 ms | 0.589 ms | 1.355 ms | 66.253 ms |
| One layer, width 256 | 13.944 ms | 1.279 ms | 15.894 ms | 64.287 ms |
| Two layers, width 128 | 2.626 ms | 0.894 ms | 2.755 ms | 72.077 ms |
| Two layers, width 256 | 29.842 ms | 1.665 ms | 31.008 ms | 72.332 ms |

CPU won every sampled cold comparison on this host. The first sampled width where warm Metal won was 128 at both depths. Earlier L4 measurements found a crossover by width 64 on its host. Backend choice therefore depends on workload, device, host and expected reuse. [Earlier NVIDIA receipts and timings](gpu-bounded-execution.md)

Separately, the standalone Metal RMSNorm benchmark compared the handwritten kernel with the generated Tile-IR kernel over 21 alternating pairs per shape. At 512 × 8192 the medians were 68.78 and 58.40 µs respectively, with a paired speedup of 1.19×. Tile-IR achieved 575.2 GB/s using the benchmark's logical byte count. At 32 × 1027 the medians were 4.09 and 4.27 µs, with a paired speedup of 0.95×. The largest Tile-IR absolute error across the 13 shapes against the FP64 reference was 5.199e-7. The host's public Metal counter set exposed GPU timestamps. Occupancy, physical DRAM bandwidth and tensor-core utilization were not measured. [Per-shape results](../benchmarks/gpu/metal_rmsnorm_m4_max_97f30dc.txt) · [Benchmark](../benchmarks/gpu/metal_rmsnorm_ab.m)

## Outstanding semantic and device coverage

* Raw kernels previously accepted explicit binary64 arithmetic and emitted 32-bit operations. For lanes 0 through 3, converting 2²⁴ + lane to Float64 and subtracting 2²⁴ gave [0, 1, 2, 3] on JIT/AOT and [0, 0, 2, 4] on physical Metal and WebGPU. E0844 now rejects binary64 parameters, local bindings, casts and arithmetic requiring double precision in portable raw kernels. WGSL still maps BFloat16 to f32. Its portable buffer ABI needs explicit conversion or capability rejection and byte-layout tests. [Shader type mapping](../crates/tenon-codegen/src/gpu_shader.rs)
* The separate tensor-graph exporters need end-to-end coverage for attention and quantization. The Metal and CUDA GQA branches contain fixed 64/4096 strides, and the fused-RoPE flag changes their label without emitting the rotation there. The Metal fused RMSNorm/Gate/Up/SwiGLU reduction uses a subgroup sum over a threadgroup-distributed row. Full-model or arbitrary-shape equivalence is unqualified. The ordinary hosted MLP and the isolated QKV projection tests exercise different code. [Tensor graph stages](../crates/tenon-codegen/src/tensor_graph.rs)
* StableHLO raw pointwise coverage is separate from tensor-graph export. That path selects the first compiled graph and its standalone-stage emitter handles a subset of operators. Qualified graphs need executable differential coverage per stage, including intermediate rounding, exceptional values and quantized payloads.
* For a concentrated device session, run the QKV fixture on NVIDIA at 32, 37 and 128 threads, check all projections and guard values, then rerun ROCm stream creation and numerical fixtures. Physical Intel Vulkan and TPU still need readback. Capture device, driver, actual backend, input/reference and timing distribution for each run. [CUDA QKV test](../tests/gpu/cuda_qkv.py) · [Previous device receipts](../benchmarks/gpu/hosted_mlp/qualification)
