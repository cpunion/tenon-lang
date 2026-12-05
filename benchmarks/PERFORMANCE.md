# Taut Continuous Performance, Compiler Speed & Binary Size Dashboard

> Auto-generated from reproducible in-repo benchmarks via `python3 benchmarks/track.py`. Live tracking issue: **#86**.

## Latest Snapshot Metadata

- **Commit**: `e99364e` (`main`)
- **Measured At (UTC)**: `2026-12-05T06:39:57Z`
- **Host**: `Apple M4 Max` (16 cores, 128.0 GB RAM) · `macOS-27.0.1-arm64-arm-64bit-Mach-O`
- **C Toolchain**: `Homebrew clang version 22.1.8` (`clang -O3`)
- **Rust Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)` (`rustc -C opt-level=3`)
- **Go Toolchain**: `go version go1.27.4 darwin/arm64` (`go build`)
- **Taut Toolchain**: `Taut LLVM 22 -O3 ThinLTO AOT (taut)` (L0/L1 verified + LLVM 22 `-O3` ThinLTO)

## Executive Summary

| Dimension | Latest Measured Result | Reference / Comparison |
| --- | --- | --- |
| **Core Language Runtime (9 benchmarks geomean)** | **`1.02×` C (`-O3`)** | `1.02×` Rust · **`0.77×` Go** (1.30× faster than Go) |
| **Stdlib Containers & Cyclic Graph Runtime (7 benchmarks geomean)** | **`1.35×` C (`-O3`)** | `1.32×` Rust · **`0.53×` Go** (1.89× faster than Go) |
| **Full 16-Benchmark Runtime Geomean** | **`1.16×` C (`-O3`)** | `1.14×` Rust · **`0.65×` Go** (1.53× faster than Go) |
| **Compiled Binary Size (16 workloads)** | **`32.9 KB – 51.5 KB`** (median `33.8 KB`) | C: `32.7 KB–49.1 KB` · Rust: `460.7 KB–557.6 KB` · Go: `2.32 MB–3.59 MB` |
| **Compiler Verification Throughput (10,675 LOC, 4,118 L0/L1 proofs)** | **`241.7 ms` cold parallel** (44,160 LOC/s) | `161.9 ms` 1-fn edit · **`73.5 ms` warm cache** |
| **Compiler Native AOT Build (10,675 LOC, `-O2`)** | **`1869.5 ms` cold** (5,710 LOC/s) | **`108.1 ms` warm `fastbin_v1`** (17.3× faster) |
| **Single-File Dev Loop (`01_fib.taut`)** | check `7.0 ms` cold / `6.2 ms` warm · JIT `6.5 ms` | AOT `-O2`: `305.1 ms` · `-O3`: `232.6 ms` |
| **Taut Compiler Binary (`target/release/taut`)** | **`19.38 MB`** | Includes parser, verifier, Z3 bridge, proof kernel, Cranelift JIT, LLVM 22 AOT, GPU Tile IR & LSP |

## 1. Cross-Language Runtime & Binary Size (C vs Rust vs Go vs Taut)

Metric: median process CPU time (`os.wait4` user+sys, ms), interleaved rounds (`warmup=1`, `reps=5`). Exact 64-bit checksums match across all 4 languages; Taut verifies L0/L1 proofs and `live_objects == 0` on exit.

| Benchmark | C (`-O3`) | Rust (`-O3`) | Go | Taut (`-O3`) | Taut / C | Taut / Rust | Taut / Go | C Size | Rust Size | Go Size | **Taut Size** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_fib` | 196.58 ms | 192.29 ms | 247.22 ms | **197.81 ms** | `1.01×` | `1.03×` | `0.80×` | 32.7 KB | 461.1 KB | 2.32 MB | **32.9 KB** |
| `02_compute_loop` | 72.09 ms | 72.35 ms | 101.87 ms | **72.29 ms** | `1.00×` | `1.00×` | `0.71×` | 32.7 KB | 460.7 KB | 2.32 MB | **32.9 KB** |
| `03_sieve` | 8.71 ms | 9.04 ms | 14.60 ms | **9.31 ms** | `1.07×` | `1.03×` | `0.64×` | 32.8 KB | 477.3 KB | 2.32 MB | **33.4 KB** |
| `04_hashmap` | 16.45 ms | 16.32 ms | 17.79 ms | **16.17 ms** | `0.98×` | `0.99×` | `0.91×` | 33.1 KB | 480.8 KB | 2.32 MB | **50.6 KB** |
| `05_json` | 6.86 ms | 6.65 ms | 16.39 ms | **7.48 ms** | `1.09×` | `1.12×` | `0.46×` | 33.2 KB | 479.4 KB | 3.59 MB | **51.4 KB** |
| `06_dyn_dispatch` | 5.64 ms | 5.79 ms | 8.32 ms | **5.61 ms** | `0.99×` | `0.97×` | `0.67×` | 32.9 KB | 461.9 KB | 2.32 MB | **33.7 KB** |
| `07_simd_dot` | 39.29 ms | 40.36 ms | 41.78 ms | **42.58 ms** | `1.08×` | `1.06×` | `1.02×` | 32.7 KB | 461.2 KB | 2.32 MB | **33.4 KB** |
| `08_packet_codec` | 40.14 ms | 40.75 ms | 30.60 ms | **40.10 ms** | `1.00×` | `0.98×` | `1.31×` | 32.7 KB | 460.7 KB | 2.32 MB | **33.6 KB** |
| `09_mpmc_threads` | 66.91 ms | 68.04 ms | 95.49 ms | **67.39 ms** | `1.01×` | `0.99×` | `0.71×` | 32.9 KB | 557.6 KB | 2.32 MB | **51.5 KB** |
| `11_int_hashmap` | 14.89 ms | 16.15 ms | 24.46 ms | **24.40 ms** | `1.64×` | `1.51×` | `1.00×` | 49.0 KB | 479.8 KB | 2.32 MB | **34.1 KB** |
| `12_list_sort` | 14.66 ms | 5.96 ms | 21.88 ms | **11.70 ms** | `0.80×` | `1.96×` | `0.53×` | 49.0 KB | 478.2 KB | 2.32 MB | **50.0 KB** |
| `13_deque_queue` | 2.41 ms | 5.14 ms | 7.37 ms | **4.16 ms** | `1.73×` | `0.81×` | `0.56×` | 32.7 KB | 461.7 KB | 2.32 MB | **33.7 KB** |
| `14_binary_heap` | 14.81 ms | 17.93 ms | 48.18 ms | **18.63 ms** | `1.26×` | `1.04×` | `0.39×` | 48.9 KB | 461.6 KB | 2.32 MB | **33.8 KB** |
| `15_ordered_map` | 19.17 ms | 14.61 ms | 33.27 ms | **25.86 ms** | `1.35×` | `1.77×` | `0.78×` | 49.1 KB | 478.6 KB | 2.32 MB | **50.6 KB** |
| `16_pod_record_vec` | 4.31 ms | 4.96 ms | 17.01 ms | **6.27 ms** | `1.45×` | `1.26×` | `0.37×` | 48.9 KB | 461.6 KB | 2.32 MB | **33.7 KB** |
| `17_cyclic_graph_churn` | 7.75 ms | 8.91 ms | 33.24 ms | **11.42 ms** | `1.47×` | `1.28×` | `0.34×` | 32.8 KB | 478.3 KB | 2.32 MB | **50.2 KB** |

## 2. Compiler Scalability (10,675 LOC · 21 Files · 642 Functions · 4,118 Proofs)

| Phase | Mode / Cache State | Wall Time | Throughput / Speedup |
| --- | --- | ---: | ---: |
| 1. Cold serial `taut check` | No cache, single-thread Z3 | `919.7 ms` | 11,607 LOC/s (`1.00×`) |
| 2. Cold parallel `taut check` | Multi-core LPT work-stealing + persistent Z3 | **`241.7 ms`** | 44,160 LOC/s (**`3.80×`**) |
| 3. 1-fn edit incremental `taut check` | Span-shifting edit in 1/20 modules (`fn_v1`) | **`161.9 ms`** | **`5.68×`** vs serial (`1.49×` vs cold parallel) |
| 4. Full warm unchanged `taut check` | Module-level cache hit (median of 3) | **`73.5 ms`** | **`12.51×`** vs cold serial |
| 5. Cold `taut build --opt O2` | Full IR emission + LLVM `-O2` + link | `1869.5 ms` | 5,710 LOC/s (`1.00×`) |
| 6. Warm `fastbin_v1` `taut build --opt O2` | Whole-build AOT fast cache hit (checksum `142041`) | **`108.1 ms`** | **`17.30×`** vs cold build |

## 3. Single-File Dev Loop, Real Application Artifacts & Self-Host Bootstrap

| Target / Workload | Metric | Measured Result |
| --- | --- | ---: |
| `target/release/taut` | Compiler release binary size | **19.38 MB** |
| `benchmarks/taut/01_fib.taut` | Cold / Warm `taut check` | `7.0 ms` / `6.2 ms` |
| `jit_smoke.taut` (`fib(10)`) | Cold Cranelift JIT compile + run (`taut run`) | `6.5 ms` |
| `benchmarks/taut/01_fib.taut` | Cold LLVM AOT `-O2` / `-O3` build | `305.1 ms` / `232.6 ms` |
| `benchmarks/taut/01_fib.taut` | Standalone `-O3` native binary size | **32.9 KB** (stripped `32.8 KB`) |
| `examples/stdlib_test.taut` (Full standard-library regression suite) | Cold `-O3` build / binary size | `1117.2 ms` / **69.2 KB** |
| `benchmarks/taut/http_rps_bench.taut` (4-worker native HTTP/1.1 loopback server) | Cold `-O3` build / binary size | `983.5 ms` / **104.6 KB** |
| `examples/agent/cli_agent.taut` (HTTPS/SSE LLM CLI agent) | Cold `-O3` build / binary size | `926.5 ms` / **238.7 KB** |
| Stage-3 0%-Rust Self-Host Fixed Point (`verify_fixed_point.sh`) | Full Stage-3 == Stage-4 bit-exact SHA-256 build + verify | **`5119.7 ms`** (PASS) |

## 4. Physical GPU Device Baselines (Recorded Qualification Receipts)

End-to-end hosted Float32 2-layer MLP (`256×256`, including host packing, H2D/D2H transfers, compute & exact output verification; see [`docs/gpu-bounded-execution.md`](../docs/gpu-bounded-execution.md) and [`benchmarks/gpu/hosted_mlp/`](../benchmarks/gpu/hosted_mlp/)):

| Physical Device | Backend | Warm CPU (`256×256` 2-layer) | Warm GPU (`256×256` 2-layer) | GPU Speedup | Receipt |
| --- | --- | ---: | ---: | ---: | --- |
| Apple M4 Max | Metal | `20.364 ms` | **`1.057 ms`** | **`19.3×`** | `benchmarks/gpu/hosted_mlp/results_m4_max.json` |
| NVIDIA Tesla T4 (SM 7.5) | CUDA PTX | `42.220 ms` | **`1.200 ms`** | **`35.2×`** | `benchmarks/gpu/hosted_mlp/results_colab_t4.json` |
| NVIDIA L4 (Ada, SM 8.9) | CUDA PTX | `44.693 ms` | **`1.118 ms`** | **`40.0×`** | `benchmarks/gpu/hosted_mlp/results_gce_l4.json` |
| NVIDIA RTX PRO 6000 Blackwell (SM 12.0) | CUDA PTX | `27.412 ms` | **`0.369 ms`** | **`74.3×`** | `benchmarks/gpu/hosted_mlp/results_colab_blackwell.json` |

### Mojo-Parity Hardware-Ceiling Kernels (Apple M4 Max)

| Kernel | Shape | Taut Tile-IR | Baseline / Ref | Throughput | Efficiency / Parity |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 `simdgroup_float8x8` Double-Buf + `uint4` + L2-Swizzle GEMM | `1024×1024×1024` | `0.8776 ms` | MPS `0.7065 ms` | **`2.45 TFLOPS`** (MPS `3.04`) | **`80.5%` of MPS** (err `0.0000`) |
| FP16 `simdgroup_float8x8` Double-Buf + `uint4` + L2-Swizzle GEMM | `2048×2048×2048` | `1.2776 ms` | MPS `1.1494 ms` | **`13.45 TFLOPS`** (MPS `14.95`) | **`90.0%` of MPS** (err `0.0000`) |
| Fused FP32 `float4` SIMD RMSNorm (`tile_rmsnorm_generated.h`) | `4096x4096` | `0.2862 ms` | FP64 CPU ref | **`469.1 GB/s`** | err `0.000000` |
| Quantized `Q4_0` GEMV (`tile_q4_0_gemv_generated.h`) | `8192x4096` | `0.0313 ms` | Memory-BW ceiling | **`604.7 GB/s`** | finite verified |

### PEP 703 Free-Threaded No-GIL Python Native Extension Benchmark

- **Python**: `3.14.7 free-threading build (main, Aug 25 2026, 13:50:14) [Clang 22.1.3 ]` · `Py_GIL_DISABLED=True` · `gil_after_import=False` · `mod.gil_not_used()=True`
- **Extension**: `93.3 KB` native `.so` · `live_objects=0` · 1T Compute: **`207.7×` faster than Pure Python** (`1944.5 ms` -> `9.36 ms`) · Zero-Copy Dot Product: **`52.6×` faster** (`f64 0.140 ms` / `f32 0.199 ms`)

| Threads | Compute Wall | Throughput | Scaling vs 1T | Shared RC + Tensor Stress |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `9.36 ms` | `1602.6 Mops/s` | **`1.00×`** | `7.32 ms` |
| 2 | `9.32 ms` | `3218.9 Mops/s` | **`2.01×`** | `7.90 ms` |
| 4 | `9.19 ms` | `6528.8 Mops/s` | **`4.07×`** | `7.70 ms` |
| 8 | `9.76 ms` | `12295.1 Mops/s` | **`7.67×`** | `8.70 ms` |

## 5. Language Capabilities & Ergonomics Comparison

| Dimension | **Taut** | **Rust** | **Go** | **Swift** | **Zig / C** | **MoonBit / Verus / Lean 4** | **Python / Mojo** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Memory Model** | **MVS + Perceus RC + FBIP + `@mem.arena` + Generational `Store`/`Handle` + `phase(store)`** (zero GC, zero `'a`, `live_objects == 0` verified) | Borrow checker + explicit `'a` lifetimes (zero GC) | Concurrent tri-color GC | ARC (shared mutable reference types) | Manual / explicit allocators | MoonBit: GC; Verus: Rust borrows; Lean 4: Perceus RC | Python: GC; Mojo: Origin ownership |
| **Refinements & Formal Contracts** | **First-class built-in** (`where`, `requires`/`ensures`/`old()`, loop `invariant`/`decreases`, **Fail-Closed**) | External only (Verus / Flux) | None | None | None | Lean 4 / Verus strongest (high proof burden); MoonBit via Why3 | None |
| **Proof Kernel & Protocol Checking** | **L0 fast + L1 Z3 + zero-dep minimal-TCB proof kernel** + **first-class Quint `.qnt` export** | External tools | None | None | None | Lean 4 has minimal kernel; Quint is spec-only | None |
| **Effects & Capability Security** | **Explicit `pure` + fine-grained `io[Fs, Net, Clock, Db, ...]`** + lexical `phase(store)` | None | None | None | None | Koka/Lean effects; Verus/MoonBit lack `io[Cap]` | None |
| **Schema / SemVer Evolution** | **Built-in `taut evolve` & `taut pkg` SemVer gate** + SMT-proved bidirectional lenses | Manual | Manual | Manual | Manual | None | None |
| **Single-Source CPU + GPU / AI** | **`@gpu.kernel` / `@gpu.graph`** with E0843 race-free proofs → Metal / CUDA PTX / ROCm HIP / WGSL / SPIR-V / StableHLO | External (`rust-gpu` / `cudarc`) | CGO only | Separate MSL shader language | Manual bindings | Limited (Bend 2 pure compute) | Mojo strong on MLIR GPU/MAX |
| **Typical Binary Size** | **`32.9–51.5 KB`** (matches C `-O3`) | `460–558 KB` | `2.3–3.6 MB` | `~1–5 MB` (runtime libs) | `32.7–49.1 KB` | Varies (WASM/native) | Interpreter / large MAX runtime |
| **Dev Ergonomics & Feedback** | Go/TS-like syntax, `6 ms` single-file check/JIT, `205 ms` 10k-LOC parallel verify (4,118 proofs) | High borrow-checker learning curve; slower builds | Very fast builds, simple syntax, GC & verbose errors | Clean syntax, Apple-centric tooling | Fast compile, manual memory | High proof syntax overhead (Lean/Verus) | Python: top UX; Mojo: >1s compiles |
| **Ecosystem Maturity (Honest Trade-off)** | **Early** (pure-Taut stdlib + C/Python/DLPack/ObjC FFI; small 3P registry) | Very mature | Very mature | Mature (Apple) | Very mature (C) / growing (Zig) | Academic (Lean) / growing (MoonBit) | Python: #1 ecosystem |

## 6. How to Reproduce & Update This Tracker

```sh
# 1. Build release compiler
cargo build --release --bin taut --locked

# 2. Run the full reproducible suite (updates benchmarks/latest_perf.json + benchmarks/PERFORMANCE.md)
python3 benchmarks/track.py --reps 5 --include-stage3

# 3. Optional: sync the latest dashboard to GitHub Issue #86 and append a commit snapshot comment
python3 benchmarks/track.py --reps 5 --include-stage3 --sync-issue 86 --comment-issue
```

CI workflow: [`.github/workflows/perf-tracker.yml`](../.github/workflows/perf-tracker.yml) (runs on `workflow_dispatch` and weekly schedule).
