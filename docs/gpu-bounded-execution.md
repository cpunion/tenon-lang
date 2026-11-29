# Bounded kernel checks and hosted Float32 graph execution

## Write verification

Declare the global invocation count along each axis. For example, this grid contains two rows of eight invocations.

```tenon
@kernel(grid_x = 8, grid_y = 2, grid_z = 1)
pub fn clear(inout out List[Float32]) {
    out[gpu_global_id_y() * 8 + gpu_global_id_x()] = 0.0 as Float32
}
```

For each output binding, E0843 checks every pair of write sites, including a site paired with itself. Z3 checks whether two distinct invocations can reach the sites with the same index. A collision reports both coordinates, the write index and the source lines. For the example above, using only the x coordinate for the index causes an overlap between rows. Successful proofs appear in `tenon check` and CodeLens. `tenon check --emit-proofs DIR FILE` exports the SMT obligations.

The scope is the declared grid, entry contracts and one output binding at a time. When using local or group IDs, also specify the actual `group_x`, `group_y`, and `group_z`. The host launching the shader must supply those dimensions. External binding aliases, read/write hazards and buffer capacity require separate checks. Overlapping writes separated by a barrier are conservatively reported. E0842 handles participation in workgroup barriers independently.

The modeled subset includes signed 32-bit shader arithmetic with overflow checks, wrapping UInt32 arithmetic, casts between these widths, scalar parameters, lexical bindings and conditional statements. Missing partial dimensions, unsupported index calculations and solver limits produce an unproved diagnostic for an explicitly bounded kernel. Existing kernels without dispatch dimensions retain the E0843 precheck and show their unproved status in the CLI and LSP.

## Automatic Metal execution

Import `std/gpu/runtime.tn`. A hosted `@gpu_graph` using the following Float32 composition is lowered by the common JIT/AOT pass.

```tenon
let product = tensor2d_matmul(a, b)
tensor2d_add_relu(product, bias)
```

The inputs have shapes `[M,K]`, `[K,N]` and `[M,N]`, with dimensions from 1 to 4096. The bias is elementwise. A caller with a row bias expands it to `[M,N]` before the call. The runtime uploads FP32 buffers and executes one fused Metal kernel on an available device. Pipeline and command queue creation are cached. A completed call exposes a thread-local receipt through `gpu_last_linear_relu_trace()`. The equivalent CPU reference is available on every hosted platform in this slice.

`gpu_run_linear_relu(a,b,bias,policy)` returns `Result[GraphExecution,Text]`. `AllowCpuFallback` attempts Metal and records a reason when CPU computes the result. `CpuOnly` runs the reference implementation. `RequireGpu` returns an error if Metal is unavailable or execution fails. Metal can flush FP32 subnormals. During upload the runtime checks the binary precision of each input and selects the IEEE CPU reference if it cannot guarantee normal nonzero intermediates. Non-finite inputs use the same policy. The trace or strict-mode error identifies the numerical reason. The pass matches the standard library implementations and a single immutable intermediate with direct tensor arguments. Other graph shapes follow their existing execution paths. Host transport currently stages through double-width scalar lists shared by the JIT and AOT ABIs.

The complete example is `examples/gpu/linear_relu.tn`. Run it with `tenon run` or build it with `tenon build --opt O2`. It checks the actual backend, the strict policy and all four elements of a rectangular matrix result.

## Differential checks

`python3 tests/gpu/differential.py --webgpu --require-metal` runs ten seeded cases on JIT, AOT, emitted WGSL and emitted MSL on a Metal-capable host. Each case carries an independent scalar oracle and encodes hypothetical barrier visit counts in its output. Divergent barriers are submitted only to the verifier. Reproduce an individual case with `--seed 17 --case guard --output-dir /tmp/tenon-guard`. Linux CI executes WGSL using Mesa's software Vulkan driver.
