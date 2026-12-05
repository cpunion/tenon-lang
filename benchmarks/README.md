# Taut benchmarks

This directory contains compiler regression checks and reproducible comparisons with C, Rust, and Go. The workloads cover core language operations, standard-library collections, SIMD, packed data, and concurrency. A separate HTTP/1.1 benchmark measures loopback throughput on a four-worker `kqueue` server.

> **Latest Reproducible Dashboard**: See [PERFORMANCE.md](PERFORMANCE.md) ([`latest_perf.json`](latest_perf.json)) and the live continuous tracking issue **#86** (`taut-lang/taut#86`).

## Run the unified reproducible tracker

```sh
# Build release compiler
cargo build --release --bin taut --locked

# Run all 15 CPU/binary-size benchmarks, 10k-LOC compiler scalability, dev-loop latency & Stage-3 fixed point
python3 benchmarks/track.py --reps 5 --include-stage3

# Optionally sync the latest dashboard to GitHub Issue #86 and append a history comment
python3 benchmarks/track.py --reps 5 --include-stage3 --sync-issue 86 --comment-issue

# Fast schema & artifact integrity check (also enforced in PR CI)
python3 benchmarks/track.py --verify-schema
```

## Run individual suites

From the repository root:

```sh
# Check compilation, verification, and result parity between languages.
python3 benchmarks/run.py --check-only

# Measure interleaved trials, check results, and save raw data.
python3 benchmarks/run.py --warmup 1 --reps 7 --save benchmarks/results.json

# Measure selected workloads.
python3 benchmarks/run.py --only 04_hashmap 05_json
```

The workspace tests also include `benchmarks_taut_compile_and_verify_regression`, which checks parsing, imports, and L0/L1 verification for the Taut benchmark sources when the compiler or standard library changes.

## Measure verification latency with CodSpeed

Install Z3 on Linux and record `z3 --version`. Use the same solver version for both revisions. Build the compiler and run the workspace tests before preparing the warm cache.

```sh
cargo generate-lockfile
cargo test --locked --workspace
cargo build --locked --release --bin taut
sh benchmarks/codspeed/check.sh cold
sh benchmarks/codspeed/check.sh warm
sh benchmarks/codspeed/check.sh warm
codspeed run --mode walltime
```

Each cold run starts in an empty directory. The warm runs use a separate cache under `target/codspeed/warm`. Confirm that the second warm invocation prints `cache=HIT`. Both benchmarks measure the complete CLI invocation, including startup, imports, and verification.

## Verify ROCm on a single device

Run the following commands on the target GPU host. Record the device model, driver, and ROCm version alongside the result. For a Radeon device, replace `gfx942` with the target architecture reported by that device.

```sh
clang -O2 -Wall -Wextra benchmarks/gpu/rocm_smoke.c \
  std/gpu/rocm/rocm_stream_shim.c -ldl -lm -o /tmp/taut-rocm-smoke
/tmp/taut-rocm-smoke gfx942
```

The program runs the ROCm backend self-test and checks every output element of a rectangular FP16 GEMM. It exits with a nonzero status if the device is missing, the architecture differs, dispatch fails, or an output differs from the CPU reference.

### Compile the ROCm kernels offline

On Linux with HIPRTC, a C compiler, and `readelf` installed, run the same check used by CI. Set `ROCM_PATH` if the SDK is installed outside `/opt/rocm` and set `CC` to select a C compiler.

```sh
bash tests/gpu/rocm_compile.sh
```

The check compiles the embedded HIP source for `gfx900`, `gfx942`, `gfx1100`, and `gfx1200` and checks each code object for all 16 kernel entries. CI uses ROCm 7.2.4 on a CPU runner. The on-device smoke test above checks numerical results on the installed GPU.

## Recorded CPU baseline on Apple M4 Max

| Language | Toolchain |
| --- | --- |
| C | Homebrew Clang 22.1.8, `clang -O3` |
| Rust | rustc 1.100.0, `rustc -C opt-level=3` |
| Go | Go 1.27.3 on darwin/arm64 |
| Taut | L0/L1 verification and LLVM 22 `-O3` with ThinLTO |

The table reports median process CPU time, measured with `os.wait4` as user plus system time. Each benchmark uses one warmup and seven interleaved trials. All four languages must produce the exact integer checksum. Taut also checks that `live_objects == 0` at exit.

| Benchmark | Workload | C | Rust | Go | Taut | Taut / C | Taut / Go | Taut binary | Checksum |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_fib` | Recursive `fib(40)` with `@no_heap_alloc` | 184.00 ms | 181.34 ms | 239.91 ms | 178.22 ms | 0.97× | 0.74× | 33.1 KB | `102334155` |
| `02_compute_loop` | 100 million scalar SplitMix64 iterations | 66.20 ms | 66.60 ms | 92.77 ms | 66.68 ms | 1.01× | 0.72× | 33.1 KB | `4378771939937074704` |
| `03_sieve` | Five in-place sieves of Eratosthenes up to one million | 8.44 ms | 8.54 ms | 13.64 ms | 9.05 ms | 1.07× | 0.66× | 33.4 KB | `392490` |
| `04_hashmap` | Insert, update, look up, and remove keys in a 50,000-entry `Map[Text, Text]` | 16.09 ms | 15.00 ms | 16.30 ms | 15.75 ms | 0.98× | 0.97× | 34.4 KB | `708334` |
| `05_json` | Parse, read, update, and serialize 5,000 nested JSON values | 6.47 ms | 6.49 ms | 15.78 ms | 6.31 ms | 0.98× | 0.40× | 51.0 KB | `483984` |
| `06_dyn_dispatch` | Five million heterogeneous `dyn Op` calls | 5.57 ms | 5.86 ms | 7.85 ms | 5.51 ms | 0.99× | 0.70× | 33.7 KB | `840988148304462647` |
| `07_simd_dot` | 51.2 million four-lane `Float64x4` dot-product steps | 38.04 ms | 39.81 ms | 40.49 ms | 38.62 ms | 1.02× | 0.95× | 33.5 KB | `11520000000` |
| `08_packet_codec` | Encode and decode 20 million `@packed` network frames with bitfields | 38.06 ms | 38.16 ms | 28.59 ms | 38.13 ms | 1.00× | 1.33× | 33.7 KB | `3935987352753430774` |
| `09_mpmc_threads` | Four OS threads perform 100 million SplitMix64 iterations with an MPMC `Channel[Int]` | 66.41 ms | 66.25 ms | 93.70 ms | 66.08 ms | 1.00× | 0.71× | 34.6 KB | `7190949260404137825` |

The geometric mean over all nine workloads was 1.00× the runtime of C. The separate [HTTP loopback benchmark](taut/http_rps_bench.taut) handled 4,000 requests in 67–70 ms, or 56.5–59.6 thousand requests per second, with an 88.9 KB native binary and 94 static proofs.

### Recorded binary sizes

| Build | Size |
| --- | ---: |
| C workloads, `-O3` | 32.7–33.2 KB |
| Taut compute and standard-library workloads, `-O3` with ThinLTO | 33.1–50.6 KB |
| Taut [standard-library suite](../examples/stdlib_test.taut) | 118 KB |
| Taut [HTTPS/SSE agent example](../examples/agent/cli_agent.taut) | 154 KB |
| Rust workloads, `-O3` | 460–481 KB |
| Go workloads | 2.37–3.68 MB |

### Compiler and runtime details

- LLVM inlines reference-count, field, virtual dispatch, and list helpers into the generated module. Type-based alias analysis distinguishes object headers from field storage.
- Uniqueness analysis avoids copies for eligible local mutations. The compiler can carry verified array length information into LLVM to eliminate some bounds checks and enable vectorization.
- Unboxed contiguous `List[Float64x4]` storage and a native LLVM vector reduction reduced an earlier SIMD dot-product measurement from 78.11 ms to 38.62 ms.
- String literals and payload-free variants can use read-only immortal objects. The AOT runtime reuses small allocations through a freelist and retains the live-object check.
- The standard library uses monomorphized maps with parallel storage and a cursor-based JSON parser. The AOT build links system libraries on demand for HTTP and SSE.

See the [GPU execution guide](../docs/gpu-bounded-execution.md) for recorded device results and the [benchmark directory](.) for historical reports and raw samples.
