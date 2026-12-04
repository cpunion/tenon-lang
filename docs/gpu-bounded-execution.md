# Bounded kernel checks and hosted Float32 graph execution

## Write verification

Declare the global invocation count along each axis. For example, this grid contains two rows of eight invocations.

```taut
import std.nn.gpu

@gpu.kernel(grid_x = 8, grid_y = 2, grid_z = 1)
pub fn clear(inout out List[Float32]) {
    out[gpu_global_id_y() * 8 + gpu_global_id_x()] = 0.0 as Float32
}
```

For each output binding, E0843 checks every pair of write sites, including a site paired with itself. Z3 checks whether two distinct invocations can reach the sites with the same index. A collision reports both coordinates, the write index and the source lines. For the example above, using only the x coordinate for the index causes an overlap between rows. Successful proofs appear in `taut check` and CodeLens. `taut check --emit-proofs DIR FILE` exports the SMT obligations.

The scope is the declared grid, entry contracts and one output binding at a time. When using local or group IDs, also specify the actual `group_x`, `group_y`, and `group_z`. Managed launches enforce the declared geometry and validate buffer bindings as described below. The write-pair proof does not cover reads racing with writes inside the same buffer. Overlapping writes separated by a barrier are conservatively reported. E0842 handles participation in workgroup barriers independently.

The modeled subset includes signed 32-bit shader arithmetic with overflow checks, wrapping UInt32 arithmetic, casts between these widths, scalar parameters, lexical bindings and conditional statements. Missing partial dimensions, unsupported index calculations and solver limits produce an unproved diagnostic for an explicitly bounded kernel. Existing kernels without dispatch dimensions retain the E0843 precheck and show their unproved status in the CLI and LSP.

## Launching a bounded kernel

The generated WebGPU host's `dispatch` takes **workgroup counts**. Each count times the generated WGSL workgroup dimension must equal the proven grid. Explicit group dimensions are used as declared. Otherwise the emitter uses the largest divisor of the grid width up to 64 and one thread on each other axis. Buffers can be supplied directly or as `{buffer, offset, size}` views. For each modeled read and write the compiler derives a minimum binding extent from the accessible indices. The host checks the supplied range and rejects overlapping bindings whenever either is writable.

The standard Metal bridge reads the same manifest from the emitted MSL. `tn_metal_dispatch_compute4` takes global thread counts. `tn_metal_dispatch_threadgroups4` takes group counts and threads per group. Both check whole-buffer lengths, exclusive bindings and geometry before encoding a command. Scalar entry predicates, unsupported layouts, or a fused entry without a matching bounded proof prevent managed bounded dispatch. Raw driver calls made directly by the application are outside this contract.

Export certificates with `taut check --emit-proofs DIR FILE` and replay them with `taut verify-proofs DIR --solver z3`. The v2 manifest hashes the exact bytes supplied to the solver. The auditor also supports v1 query hashes. When cvc5 reports an unsupported Z3 resource or seed option, the auditor replays the obligations again with only those tuning lines removed and requires a clean result. If default Z3 returns `unknown`, the auditor can retry its final check using equality elimination on the same assertions. A digest mismatch or failure to obtain a single successful `unsat` fails the audit. The manifest must come from a trusted build.

## Automatic hosted Float32 execution

Import `std.gpu.runtime` and `std.gpu.tensor`. A single-use chain of one or two dense Float32 layers in an ordinary `@gpu.graph` function can run through both Cranelift JIT and LLVM AOT. For example:

```taut
import std.gpu.runtime
import std.gpu.tensor
import std.nn.gpu

@gpu.graph
pub fn two_layer_mlp(
    a tensor.Tensor2D,
    w tensor.Tensor2D,
    bias tensor.Tensor2D,
    w2 tensor.Tensor2D,
    bias2 tensor.Tensor2D,
) tensor.Tensor2D
    requires a.rows <= 4096 && a.cols <= 4096 && w.cols <= 4096 && w2.cols <= 4096
    requires a.cols == w.rows && (bias.rows == 1 || bias.rows == a.rows) && bias.cols == w.cols
    requires w.cols == w2.rows && (bias2.rows == 1 || bias2.rows == a.rows) && bias2.cols == w2.cols
    requires len(a.data) == a.rows * a.cols && len(w.data) == w.rows * w.cols && len(bias.data) == bias.rows * bias.cols
    requires len(w2.data) == w2.rows * w2.cols && len(bias2.data) == bias2.rows * bias2.cols
{
    let h = tensor.tg_relu(tensor.tg_add(tensor.tensor2d_matmul(a, w), bias))
    tensor.tensor2d_add_relu(tensor.tensor2d_matmul(h, w2), bias2)
}
```

The compiler recognizes the standard implementations in nested or named-intermediate form. Each layer accepts a row bias `[1,N]` or a full bias `[M,N]`. It checks the backing lengths and supports dimensions from 1 to 4096. The GPU performs a separate Float32 multiply and add for each dot-product term. Generic `tg_matmul` retains its wider CPU accumulator. The two-layer path keeps the intermediate on device and reads back only the final output.

`gpu_run_linear_relu` and `gpu_run_mlp` accept an explicit policy. `CpuOnly` runs the reference. `AllowCpuFallback` attempts the device and records the reason for fallback. `RequireGpu` returns an error when the backend cannot execute the graph under its numerical contract. The result includes the actual backend and completed GPU passes. An ordinary graph call exposes the same information through `gpu_last_linear_relu_trace()`. The Metal backend checks inputs and intermediates for ranges where subnormal flushing could change the result. The Linux CUDA backend dynamically loads the driver and retains the primary context. It uses PTX with explicit rounding and separate multiply and add.

## M4 Max timing

These are end-to-end LLVM AOT `-O3` medians on Apple M4 Max, including host packing, device transfer, compute and final readback. Each cell uses five fresh processes. Cold measures the first call in each process. Warm takes the median of seven further calls in each process, then the median across processes. CPU and GPU order alternates by round. Each iteration checks every element against an independent value.

| Layers | Square size | Cold CPU / Metal (ms) | Warm CPU / Metal (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 64 | 0.105 / 39.360 | 0.100 / 0.267 |
| 1 | 128 | 0.976 / 44.061 | 0.965 / 0.382 |
| 1 | 256 | 10.202 / 39.600 | 10.133 / 0.741 |
| 2 | 64 | 0.213 / 42.479 | 0.202 / 0.334 |
| 2 | 128 | 2.011 / 40.394 | 1.886 / 0.542 |
| 2 | 256 | 20.623 / 43.068 | 20.364 / 1.057 |

128 was the first sampled width with faster warm GPU execution for either depth. CPU won the cold comparison at all six sampled widths from 4 to 256. The runtime exposes the choice through its policy. Applications can use the cold and warm results for their expected number of calls. [All raw samples](../benchmarks/gpu/hosted_mlp/results_m4_max.json) and [benchmark runner](../benchmarks/gpu/hosted_mlp/run.py).

## NVIDIA Tesla T4 timing

The same benchmark ran on a Google Colab Tesla T4 (compute capability 7.5, NVIDIA driver 580.82.07) and its Intel Xeon 2.00 GHz host. These are end-to-end milliseconds at revision `95b454f`. The benchmark alternated CPU and CUDA order over five rounds and checked all outputs after each call. The CUDA column includes host packing, transfers and readback. Cold also includes initializing the CUDA runtime in a fresh process.

| Layers | Square size | Cold CPU / CUDA (ms) | Warm CPU / CUDA (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 64 | 0.265 / 153.222 | 0.251 / 0.219 |
| 1 | 128 | 2.597 / 153.626 | 2.431 / 0.419 |
| 1 | 256 | 22.083 / 158.668 | 21.152 / 0.981 |
| 2 | 64 | 0.572 / 154.849 | 0.533 / 0.272 |
| 2 | 128 | 5.376 / 156.581 | 5.062 / 0.512 |
| 2 | 256 | 43.113 / 171.800 | 42.220 / 1.200 |

For both depths, 64 was the first sampled width with faster warm CUDA execution on this VM. CPU won the cold comparison at every sampled width (4, 16, 32, 64, 128 and 256). These measurements apply to the recorded VM and workload. [All T4 samples](../benchmarks/gpu/hosted_mlp/results_colab_t4.json)

## NVIDIA RTX PRO 6000 Blackwell Server Edition timing

On a second Colab VM, the same Taut revision ran with an AMD EPYC 9B45 host and an RTX PRO 6000 Blackwell Server Edition (compute capability 12.0, driver 580.82.07). The VM ran the prebuilt Linux AOT benchmark binary. The runner used the same sizes, process rotation, timing boundaries and output checks as the T4 run.

| Layers | Square size | Cold CPU / CUDA (ms) | Warm CPU / CUDA (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 64 | 0.089 / 118.866 | 0.083 / 0.114 |
| 1 | 128 | 0.844 / 120.171 | 0.817 / 0.160 |
| 1 | 256 | 13.815 / 123.036 | 13.717 / 0.304 |
| 2 | 64 | 0.178 / 119.996 | 0.166 / 0.135 |
| 2 | 128 | 1.711 / 120.393 | 1.667 / 0.197 |
| 2 | 256 | 27.914 / 120.821 | 27.412 / 0.369 |

The first sampled width with faster warm CUDA execution was 128 for one layer and 64 for two. CPU won the cold comparison at all six widths. The CPU and GPU measurements both change with the VM, so these thresholds describe each host and workload together. [All Blackwell samples](../benchmarks/gpu/hosted_mlp/results_colab_blackwell.json)

## NVIDIA L4 timing

A Google Compute Engine `g2-standard-4` VM in `us-central1-b` ran the same prebuilt Linux AOT benchmark at revision `95b454f`. The VM reported an NVIDIA L4 (Ada, compute capability 8.9, driver 615.71.09) and an Intel Xeon 2.20 GHz host. Five fresh processes per configuration measured one cold call and seven warm calls each. Every call checked the selected backend and all output elements.

| Layers | Square size | Cold CPU / CUDA (ms) | Warm CPU / CUDA (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 64 | 0.295 / 158.347 | 0.277 / 0.223 |
| 1 | 128 | 2.717 / 157.586 | 2.616 / 0.384 |
| 1 | 256 | 22.686 / 160.684 | 22.379 / 0.922 |
| 2 | 64 | 0.622 / 157.449 | 0.569 / 0.262 |
| 2 | 128 | 5.401 / 159.980 | 5.189 / 0.461 |
| 2 | 256 | 45.308 / 162.815 | 44.693 / 1.118 |

For both depths, 64 was the first sampled width where warm CUDA was faster on this VM. CPU was faster on the first call at all six widths. [All L4 samples](../benchmarks/gpu/hosted_mlp/results_gce_l4.json)

## Differential checks

`python3 tests/gpu/differential.py --webgpu --require-metal` runs fourteen seeded cases on JIT, AOT, emitted WGSL and emitted MSL on a Metal-capable host. Each case carries an independent scalar oracle and encodes hypothetical barrier visit counts in its output. Divergent barriers are submitted only to the verifier. Reproduce an individual case with `--seed 17 --case guard --output-dir /tmp/taut-guard`. Linux CI executes WGSL using Mesa's software Vulkan driver.

Run `python3 tests/gpu/check_mlp.py --expect metal` on an Apple GPU, `--expect cuda` on Linux with a physical NVIDIA GPU, or `--expect cpu` on a CPU-only host. It executes the identical one- and two-layer programs through JIT and AOT and checks the backend, numerical results, strict policy and live object counts. Both programs passed on physical M4 Max, Tesla T4, L4 and RTX PRO 6000 Blackwell Server Edition. On T4, the standard suite rebuilt the AOT examples on the VM with Clang 20.1.2. Eight additional seeded shapes checked both bias layouts against independent expected values, and a precision fixture exercised FP32 cancellation and subnormal inputs. Both JIT and AOT passed those fixtures with CUDA selected and zero live Taut objects. L4 and Blackwell each ran all four fixtures through the JIT and the prebuilt Linux AOT binaries. All eight executions on each GPU reported CUDA and zero live objects. The receipts include raw outputs and fixture digests. [T4 receipt](../benchmarks/gpu/hosted_mlp/qualification/tesla_t4.json) · [L4 receipt](../benchmarks/gpu/hosted_mlp/qualification/l4.json) · [Blackwell receipt](../benchmarks/gpu/hosted_mlp/qualification/blackwell.json)

To reproduce the additional cases from the repository root on a CUDA host, use a release CLI on `PATH` and compare both JIT and AOT outputs with the receipt:

```sh
work=$(mktemp -d)
python3 benchmarks/gpu/hosted_mlp/qualification/rectangular.py > "$work/eight_shapes.taut"
cp benchmarks/gpu/hosted_mlp/qualification/precision.taut "$work/precision.taut"
export TAUT_PRINT_STATS=1 TAUT_NO_CACHE=1 TAUT_NO_DISK_CACHE=1
for case in eight_shapes precision; do
    taut run "$work/$case.taut"
    taut build "$work/$case.taut" --opt O2 -o "$work/$case"
    "$work/$case"
done
```

The cross-target audit records executable coverage for Wasm, SPIR-V, StableHLO and RISC-V alongside the device measurements. [Cross-target semantics and timing](cross-target-semantics.md)
