# Taut Continuous Performance, Compile Speed, Binary Size, Formal Verification & GPU/AI Dashboard

> Auto-generated from reproducible in-repo benchmarks via `python3 benchmarks/track.py`. Live tracking issue: **#86**.

## Latest Snapshot Metadata

- **Commit**: `645f450` (`main`)
- **Measured At (UTC)**: `2026-12-05T13:49:48Z`
- **Host**: `Apple M4 Max` (16 cores, 128.0 GB RAM) · `macOS-27.0.1-arm64-arm-64bit-Mach-O`
- **C Toolchain**: `Homebrew clang version 22.1.8` (`clang -O3`)
- **Rust Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)` (`rustc -C opt-level=3`)
- **Go Toolchain**: `go version go1.27.4 darwin/arm64` (`go build`)
- **Taut Toolchain**: `Taut LLVM 22 -O3 ThinLTO AOT (taut)` (L0/L1 verified + LLVM 22 `-O3` ThinLTO)

## Executive Summary

| Dimension | Latest Measured Result | Reference / Comparison |
| --- | --- | --- |
| **Core Language Runtime (9 benchmarks geomean)** | **`1.01×` C (`-O3`)** | `1.01×` Rust · **`0.79×` Go** (1.27× faster than Go) |
| **Stdlib Containers & Cyclic Graph Runtime (7 benchmarks geomean)** | **`0.82×` C (`-O3`)** | `0.80×` Rust · **`0.32×` Go** (3.14× faster than Go) |
| **Full 16-Benchmark Runtime Geomean** | **`0.92×` C (`-O3`)** | `0.91×` Rust · **`0.53×` Go** (1.89× faster than Go) |
| **Compiled Binary Size (16 workloads)** | **`32.8 KB – 51.7 KB`** (median `33.9 KB`) | C: `32.7 KB–49.1 KB` · Rust: `460.7 KB–557.6 KB` · Go: `2.32 MB–3.59 MB` |
| **Cold Compile Time (16 benchmarks median)** | Taut check **`34.4 ms`** · AOT `-O3` (incl. formal verify) **`314.4 ms`** | C `-O3`: `127.3 ms` · Rust `-O3`: `114.9 ms` · Go: `99.0 ms` |
| **Compiler Verification Throughput (10,675 LOC, 4,129 L0/L1 proofs)** | **`440.5 ms` cold parallel** (24,232 LOC/s) | `146.9 ms` 1-fn edit · **`66.9 ms` warm cache** |
| **Compiler Native AOT Build (10,675 LOC, `-O2`)** | **`1796.9 ms` cold** (5,940 LOC/s) | **`98.0 ms` warm `fastbin_v1`** (18.3× faster) |
| **Zero-Annotation Formal Verification** | Benchmarks (16 files, `0.00%` annot): **`1538` auto-proved** (`581` bounds, `859` nsw) | Stdlib (5 files): **`1021` auto + `929` contract** (`134` Farkas kernel-audited) |
| **GPU / AI Tile-IR Utilization (Apple M4 Max)** | FP16 GEMM **`14.70 TFLOPS`** (`98.4%` MPS) · FlashAttn-2 `D=128` **`10.09 TFLOPS`** | RMSNorm `473.1 GB/s` (`86.6%` of 546 GB/s M4 Max peak) · Q4_0 GEMV `622.1 GB/s` |
| **Single-File Dev Loop (`01_fib.taut`)** | check `6.5 ms` cold / `5.8 ms` warm · JIT `5.7 ms` | AOT `-O2`: `266.7 ms` · `-O3`: `216.6 ms` |
| **Taut Compiler Binary (`target/release/taut`)** | **`19.74 MB`** | Includes parser, verifier, Z3 bridge, Farkas kernel, Cranelift JIT, LLVM 22 AOT, GPU Tile IR & LSP |

## 1. Cross-Language Runtime & Binary Size (C vs Rust vs Go vs Taut)

Metric: median process CPU time (`os.wait4` user+sys, ms), interleaved rounds (`warmup=1`, `reps=5`). Exact 64-bit checksums match across all 4 languages; Taut verifies L0/L1 proofs and `live_objects == 0` on exit.

| Benchmark | C (`-O3`) | Rust (`-O3`) | Go | Taut (`-O3`) | Taut / C | Taut / Rust | Taut / Go | C Size | Rust Size | Go Size | **Taut Size** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_fib` | 180.75 ms | 180.61 ms | 232.72 ms | **183.20 ms** | `1.01×` | `1.01×` | `0.79×` | 32.7 KB | 461.1 KB | 2.32 MB | **32.8 KB** |
| `02_compute_loop` | 67.00 ms | 66.58 ms | 92.09 ms | **66.75 ms** | `1.00×` | `1.00×` | `0.72×` | 32.7 KB | 460.7 KB | 2.32 MB | **32.8 KB** |
| `03_sieve` | 7.89 ms | 8.15 ms | 12.70 ms | **8.31 ms** | `1.05×` | `1.02×` | `0.65×` | 32.8 KB | 477.3 KB | 2.32 MB | **33.4 KB** |
| `04_hashmap` | 15.11 ms | 14.10 ms | 13.65 ms | **14.31 ms** | `0.95×` | `1.01×` | `1.05×` | 33.1 KB | 480.8 KB | 2.32 MB | **50.9 KB** |
| `05_json` | 6.03 ms | 6.00 ms | 14.40 ms | **6.22 ms** | `1.03×` | `1.04×` | `0.43×` | 33.2 KB | 479.4 KB | 3.59 MB | **51.7 KB** |
| `06_dyn_dispatch` | 5.12 ms | 5.36 ms | 7.38 ms | **5.11 ms** | `1.00×` | `0.95×` | `0.69×` | 32.9 KB | 461.9 KB | 2.32 MB | **33.9 KB** |
| `07_simd_dot` | 37.03 ms | 37.50 ms | 38.66 ms | **39.72 ms** | `1.07×` | `1.06×` | `1.03×` | 32.7 KB | 461.2 KB | 2.32 MB | **33.6 KB** |
| `08_packet_codec` | 37.23 ms | 37.81 ms | 27.77 ms | **36.84 ms** | `0.99×` | `0.97×` | `1.33×` | 32.7 KB | 460.7 KB | 2.32 MB | **32.8 KB** |
| `09_mpmc_threads` | 66.69 ms | 66.81 ms | 92.63 ms | **66.46 ms** | `1.00×` | `0.99×` | `0.72×` | 32.9 KB | 557.6 KB | 2.32 MB | **51.6 KB** |
| `11_int_hashmap` | 13.11 ms | 13.48 ms | 20.07 ms | **12.21 ms** | `0.93×` | `0.91×` | `0.61×` | 49.0 KB | 479.8 KB | 2.32 MB | **34.4 KB** |
| `12_list_sort` | 13.36 ms | 5.17 ms | 19.98 ms | **5.71 ms** | `0.43×` | `1.10×` | `0.29×` | 49.0 KB | 478.2 KB | 2.32 MB | **33.9 KB** |
| `13_deque_queue` | 2.00 ms | 4.78 ms | 6.24 ms | **2.20 ms** | `1.10×` | `0.46×` | `0.35×` | 32.7 KB | 461.7 KB | 2.32 MB | **33.9 KB** |
| `14_binary_heap` | 13.23 ms | 16.17 ms | 42.40 ms | **10.39 ms** | `0.79×` | `0.64×` | `0.25×` | 48.9 KB | 461.6 KB | 2.32 MB | **33.8 KB** |
| `15_ordered_map` | 17.24 ms | 13.19 ms | 30.61 ms | **11.17 ms** | `0.65×` | `0.85×` | `0.36×` | 49.1 KB | 478.6 KB | 2.32 MB | **50.5 KB** |
| `16_pod_record_vec` | 3.66 ms | 4.24 ms | 14.14 ms | **4.38 ms** | `1.20×` | `1.03×` | `0.31×` | 48.9 KB | 461.6 KB | 2.32 MB | **33.5 KB** |
| `17_cyclic_graph_churn` | 6.56 ms | 7.86 ms | 33.16 ms | **6.36 ms** | `0.97×` | `0.81×` | `0.19×` | 32.8 KB | 478.3 KB | 2.32 MB | **33.9 KB** |
| **Summary (16 benchmarks: Geomean / Median Size)** | — | — | — | — | **`0.92×`** | **`0.91×`** | **`0.53×`** | `32.9 KB` | `469.6 KB` | `2.32 MB` | **`33.9 KB`** |

## 2. Compile-Time Comparison, Scalability & Artifacts

### 2A. Per-Benchmark Cold Compile Time (C vs Rust vs Go vs Taut)

Cold single-file compile times measured end-to-end (`TAUT_NO_CACHE=1`). Note that Taut's `taut build --opt O3` includes **Fail-Closed L0/L1 formal verification** + LLVM 22 `-O3` ThinLTO codegen + native linking; `taut check` shows pure parse + typecheck + formal verification latency.

| Benchmark | C (`clang -O3`) | Rust (`rustc -O3`) | Go (`go build`) | Taut (`taut check`) | **Taut (`build -O3`)** | Build vs C | Build vs Rust | Build vs Go |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_fib` | 115.5 ms | 85.3 ms | 97.0 ms | `6.5 ms` | **206.5 ms** | `1.79×` | `2.42×` | `2.13×` |
| `02_compute_loop` | 111.9 ms | 89.8 ms | 99.0 ms | `6.5 ms` | **215.4 ms** | `1.92×` | `2.40×` | `2.18×` |
| `03_sieve` | 141.3 ms | 116.9 ms | 94.0 ms | `16.6 ms` | **242.7 ms** | `1.72×` | `2.08×` | `2.58×` |
| `04_hashmap` | 133.5 ms | 174.3 ms | 103.5 ms | `59.6 ms` | **445.9 ms** | `3.34×` | `2.56×` | `4.31×` |
| `05_json` | 156.2 ms | 171.9 ms | 121.1 ms | `41.1 ms` | **479.8 ms** | `3.07×` | `2.79×` | `3.96×` |
| `06_dyn_dispatch` | 119.0 ms | 100.4 ms | 99.1 ms | `6.2 ms` | **235.3 ms** | `1.98×` | `2.34×` | `2.37×` |
| `07_simd_dot` | 116.3 ms | 103.6 ms | 97.4 ms | `14.4 ms` | **229.6 ms** | `1.97×` | `2.21×` | `2.36×` |
| `08_packet_codec` | 112.7 ms | 88.7 ms | 97.6 ms | `6.8 ms` | **219.8 ms** | `1.95×` | `2.48×` | `2.25×` |
| `09_mpmc_threads` | 117.1 ms | 209.2 ms | 98.9 ms | `6.6 ms` | **319.3 ms** | `2.73×` | `1.53×` | `3.23×` |
| `11_int_hashmap` | 138.6 ms | 188.2 ms | 96.5 ms | `62.5 ms` | **434.3 ms** | `3.13×` | `2.31×` | `4.50×` |
| `12_list_sort` | 139.4 ms | 159.1 ms | 101.7 ms | `1272.7 ms` | **1613.7 ms** | `11.57×` | `10.14×` | `15.87×` |
| `13_deque_queue` | 124.8 ms | 106.5 ms | 97.5 ms | `153.7 ms` | **522.7 ms** | `4.19×` | `4.91×` | `5.36×` |
| `14_binary_heap` | 127.2 ms | 112.9 ms | 101.0 ms | `45.8 ms` | **309.4 ms** | `2.43×` | `2.74×` | `3.06×` |
| `15_ordered_map` | 145.5 ms | 232.3 ms | 101.2 ms | `317.2 ms` | **792.8 ms** | `5.45×` | `3.41×` | `7.83×` |
| `16_pod_record_vec` | 127.4 ms | 108.8 ms | 99.0 ms | `27.6 ms` | **264.4 ms** | `2.08×` | `2.43×` | `2.67×` |
| `17_cyclic_graph_churn` | 149.1 ms | 135.9 ms | 99.2 ms | `48.4 ms` | **356.7 ms** | `2.39×` | `2.63×` | `3.60×` |
| **Median (16 files)** | `127.3 ms` | `114.9 ms` | `99.0 ms` | **`34.4 ms`** | **`314.4 ms`** | `2.78×` (geo) | `2.76×` (geo) | `3.58×` (geo) |
| **Total (16 files)** | `2076 ms` | `2184 ms` | `1604 ms` | **`2092 ms`** | **`6888 ms`** | — | — | — |

### 2B. Compiler Scalability (10,675 LOC · 21 Files · 642 Functions · 4,129 Proofs)

| Phase | Mode / Cache State | Wall Time | Throughput / Speedup |
| --- | --- | ---: | ---: |
| 1. Cold serial `taut check` | No cache, single-thread Z3 | `2619.2 ms` | 4,075 LOC/s (`1.00×`) |
| 2. Cold parallel `taut check` | Multi-core LPT work-stealing + persistent Z3 | **`440.5 ms`** | 24,232 LOC/s (**`5.95×`**) |
| 3. 1-fn edit incremental `taut check` | Span-shifting edit in 1/20 modules (`fn_v1`) | **`146.9 ms`** | **`17.83×`** vs serial (`3.00×` vs cold parallel) |
| 4. Full warm unchanged `taut check` | Module-level cache hit (median of 3) | **`66.9 ms`** | **`39.17×`** vs cold serial |
| 5. Cold `taut build --opt O2` | Full IR emission + LLVM `-O2` + link | `1796.9 ms` | 5,940 LOC/s (`1.00×`) |
| 6. Warm `fastbin_v1` `taut build --opt O2` | Whole-build AOT fast cache hit (checksum `142041`) | **`98.0 ms`** | **`18.33×`** vs cold build |

### 2C. Single-File Dev Loop, Real Application Artifacts & Self-Host Bootstrap

| Target / Workload | Metric | Measured Result |
| --- | --- | ---: |
| `target/release/taut` | Compiler release binary size | **19.74 MB** |
| `benchmarks/taut/01_fib.taut` | Cold / Warm `taut check` | `6.5 ms` / `5.8 ms` |
| `jit_smoke.taut` (`fib(10)`) | Cold Cranelift JIT compile + run (`taut run`) | `5.7 ms` |
| `benchmarks/taut/01_fib.taut` | Cold LLVM AOT `-O2` / `-O3` build | `266.7 ms` / `216.6 ms` |
| `benchmarks/taut/01_fib.taut` | Standalone `-O3` native binary size | **32.8 KB** (stripped `32.8 KB`) |
| `examples/stdlib_test.taut` (Full standard-library regression suite) | Cold `-O3` build / binary size | `1128.1 ms` / **69.3 KB** |
| `benchmarks/taut/http_rps_bench.taut` (4-worker native HTTP/1.1 loopback server) | Cold `-O3` build / binary size | `840.0 ms` / **104.8 KB** |
| `examples/agent/cli_agent.taut` (HTTPS/SSE LLM CLI agent) | Cold `-O3` build / binary size | `826.3 ms` / **222.9 KB** |
| Stage-3 0%-Rust Self-Host Fixed Point (`verify_fixed_point.sh`) | Full Stage-3 == Stage-4 bit-exact SHA-256 build + verify | **`3776.5 ms`** (PASS) |

## 3. Formal Verification Coverage, Zero-Annotation Burden & Competitor Comparison

**Design Philosophy — Zero-Annotation Automatic Verification First**: Taut automatically proves array/list bounds (forward, countdown, and offset loops), overflow-free integer arithmetic (`nsw` on `+`, `-`, `*`, `+=`, `-=`), non-zero divisors, and infallible casts on **ordinary code with zero annotations**, while offering opt-in progressive contracts (`where`, `requires`/`ensures`/`old()`, `invariant`/`decreases`, `@verify.model_check`, `@evolve.migration`) only where domain invariants matter.

### 3A. Measured Live Verification Telemetry (`taut check --json`, Cold `TAUT_NO_CACHE=1`)

| Target Suite / Module | LOC | Explicit Annot. | Annot. Density | Cold `check` | L0-Fast | L1-Z3 | **Zero-Annot. Auto** | Bounds Elided | `nsw` No-Ov | Div != 0 | Contracts | Farkas Kernel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 16 Benchmarks (Ordinary Code)** | 619 | 0 | **`0.00%`** | `34.9 ms` med (`2121 ms` tot) | 1369 | 819 | **1538** | 581 | 859 | 98 | 1507 | 213 |
| **Core Stdlib Collections (5 modules)** | 3,448 | 39 | `1.13%` | `164.0 ms` med (`1866 ms` tot) | 794 | 616 | **1021** | 430 | 540 | 51 | 929 | **134** |
| &nbsp;&nbsp;`std/collections/deque.taut` | 338 | 5 | `1.48%` | `164.0 ms` | 231 | 153 | **181** | 45 | 121 | 15 | 324 | 9 |
| &nbsp;&nbsp;`std/collections/algo.taut` | 983 | 9 | `0.92%` | `1281.1 ms` | 106 | 147 | **269** | 131 | 124 | 14 | 108 | 22 |
| &nbsp;&nbsp;`std/collections/map.taut` | 617 | 1 | `0.16%` | `63.2 ms` | 196 | 55 | **139** | 25 | 101 | 13 | 213 | 9 |
| &nbsp;&nbsp;`std/collections/ordered_map.taut` | 986 | 16 | `1.62%` | `313.4 ms` | 156 | 175 | **309** | 153 | 154 | 2 | 176 | 73 |
| &nbsp;&nbsp;`std/collections/heap.taut` | 524 | 8 | `1.53%` | `44.5 ms` | 105 | 86 | **123** | 76 | 40 | 7 | 108 | 21 |

### 3B. Formal Verification Scope & Developer Burden vs Industry Tools

| Capability / Trade-Off | **Taut** | **Rust** | **Verus (Rust)** | **Flux (Rust)** | **Lean 4** | **Dafny** | **Ada / SPARK** | **Zig / Go / Mojo** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Zero-Annotation Safety on Ordinary Code** | **Built-in L0+L1** (auto bounds elision on forward/countdown/offset loops, `nsw` overflow proofs, div!=0, directly feeds LLVM AOT) | Ownership/memory safety only; bounds/overflow runtime checks (LLVM opt best-effort) | Needs `requires`/loop invariants for most code | Refinement types on signatures; lightweight | Manual tactics/proofs for indexing | Needs loop invariants | Strong auto-VC (AoRTE) in SPARK subset | Runtime panics / UB (Zig debug) |
| **Type & Record Invariants (`where` / `mutate`)** | **First-class in language**: `type Port = Int where ...`, cross-field `record ... where`, transactional `mutate` + subtype `refine_cast` | Newtype runtime validation | Spec functions + `invariant` | First-class liquid refinements (`#[flux::sig]`) | Dependent types (`Subtype`, Sigma) | Subset types + class invariants | Dynamic/static `Type_Invariant` & `Dynamic_Predicate` | None |
| **Contracts, Termination & Ghost Code** | **Native** `requires`/`ensures`/`old()`, loop `invariant`/`decreases`, `@ghost` (0-byte erasure + `E0703` non-interference) | None built-in | **Very strong** (full ghost/tracked/proof modes + quantifiers) | Pre/post refinements (no general ghost proofs) | **Strongest** (full dependent type theory + mathlib) | **Very strong** (full Hoare logic + ghost + lemmas) | **Strong** (`Pre`/`Post`/`Ghost`/`Loop_Variant`) | None |
| **Failure Semantics & Soundness** | **Fail-Closed** (unproved obligation blocks AOT build; MIR + AST hybrid verifier) | Type/borrow errors fail compile; arithmetic/bounds checked at runtime | Fail-Closed (Z3) | Fail-Closed (Fixpoint/Z3) | Fail-Closed (kernel) | Fail-Closed (Boogie/Z3) | Fail-Closed in GOLD/PLATINUM SPARK | Runtime checks only |
| **Independent Proof Kernel / TCB** | **In-process zero-dep `FarkasUnsat` kernel** + `.smt2` certificate export & replay (`taut verify-proofs`) | N/A | Trusts Z3 + Verus encoder | Trusts Fixpoint/Z3 | **Gold standard** tiny dependent kernel | Trusts Boogie + Z3 | Trusts Why3 + Alt-Ergo/Z3/CVC5 | N/A |
| **Counterexample & IDE Ergonomics** | **Sanitized Z3 counterexamples** (user vars only), structured LSP `data.counterexample`, 1-click `@test` repro synthesis, per-fn hover/inlay/codelens | Top-tier borrow-checker diagnostics | Improving; SMT timeouts/triggers require expertise | Good liquid type error spans | Interactive tactic state (best for math/proofs) | Good VS Code counterexamples | GNATprove IDE integration | Standard IDE diagnostics |
| **Protocol Model Checking & Concurrency** | **Built-in** `impl StateMachine` + `@verify.model_check` (BFS + Tarjan-SCC liveness + Quint/TLA+ export) + `@lock.lattice` deadlock freedom | `Send`/`Sync` race freedom; no built-in model checker | Ghost concurrency tokens (very expressive, high effort) | None | External | None built-in | Ravenscar tasking analysis | Go race detector (runtime) |
| **GPU Kernel & Schema Evolution Proofs** | **Built-in** `@gpu.kernel` `E0842` barrier uniformity + `E0843` disjoint-write proofs; `@evolve.migration` SMT bidirectional lenses | None | None | None | None | None | None | None |
| **Developer Burden & Compile-Time Cost** | **Low (progressive)**: ~0% annotations for safety; `6.5 ms` single-file / `441 ms` 10k-LOC parallel (L0 handles majority before Z3) | Medium (`'a` lifetimes), slow release builds | **High** (2–5× proof-to-code ratio, trigger tuning) | **Low–Medium** (lightweight annotations, Rust-only) | **High** for systems code (proof engineering) | **Medium–High** (verification-first language, GC/slow runtime) | **Medium** (restricted SPARK Ada subset) | **Very Low** (no formal proofs) |
| **Honest Remaining Formal Gaps in Taut** | Complex nonlinear/quantified data-structure functional correctness (full RB-tree/heap permutation proofs) & full SMT-proof-checker coverage remain narrower than Verus/Lean 4/Dafny | No contract prover | High proof burden, Rust ecosystem coupling | Limited to linear refinements | Systems runtime/FFI ergonomics | Runtime perf lags C/Rust/Taut | Niche Ada ecosystem | No formal guarantees |

## 4. AI Capability, GPU Utilization (% Roofline) & GPU Efficiency Comparison

### 4A. Apple Silicon Metal Tile-IR Kernels — Roofline Utilization & Efficiency (Apple M4 Max)

Compiler-generated Tile-IR headers (`crates/taut-gpu/src/tile_ir/emit_metal.rs` -> `std/gpu/metal/tile_*_generated.h`, zero hand edits, CI drift-guarded) autotuned on physical hardware with persistent hardware cache (`~/.cache/taut/gpu_autotune_v1.json`) and steady-state GPU DVFS pre-heat. Apple M4 Max unified memory bandwidth ceiling = **`546 GB/s`**.

| Kernel (Tile-IR Compiler Output) | Shape | Taut Latency | Baseline / Ref | Measured Throughput | GPU Utilization / Efficiency |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 `simdgroup_float8x8` Autotuned GEMM (`tile_gemm_f16_generated.h`) | `1024×1024×1024` | `0.1660 ms` | Apple MPS `0.1528 ms` | **`12.94 TFLOPS`** (MPS `14.05`) | **`92.1%` of Apple MPS** (err `0.0000`) |
| FP16 `simdgroup_float8x8` Autotuned GEMM (`tile_gemm_f16_generated.h`) | `2048×2048×2048` | `1.1687 ms` | Apple MPS `1.1499 ms` | **`14.70 TFLOPS`** (MPS `14.94`) | **`98.4%` of Apple MPS** (err `0.0000`) |
| FP16 Causal FlashAttention-2 (`tile_flash_attn_generated.h`) | `16x2048x64` | `0.8636 ms` | FP64 CPU exact ref | **`9.95 TFLOPS`** | **`66.6%` of dense MPS GEMM peak** (err `0.00003`) |
| FP16 Causal FlashAttention-2 (`tile_flash_attn_generated.h`) | `16x2048x128` | `1.7025 ms` | FP64 CPU exact ref | **`10.09 TFLOPS`** | **`67.5%` of dense MPS GEMM peak** (err `0.00002`) |
| Fused FP32 `float4` SIMD RMSNorm (`tile_rmsnorm_generated.h`) | `4096x4096` | `0.2837 ms` | FP64 CPU exact ref | **`473.1 GB/s`** | **`86.6%` of 546 GB/s M4 Max BW** (err `0.000000`) |
| Quantized `Q4_0` GEMV (`tile_q4_0_gemv_generated.h`) | `8192x4096` | `0.0304 ms` | M4 Max DRAM/SLC BW | **`622.1 GB/s`** | **`113.9%` of DRAM peak (SLC-assisted)** |

### 4B. Multi-Vendor Physical GPU Receipts, Pure-Taut LLM Inference & Backend Matrix

End-to-end hosted Float32 2-layer MLP (`256×256`, including host packing, H2D/D2H transfers, compute & exact output verification; see [`docs/gpu-bounded-execution.md`](../docs/gpu-bounded-execution.md) and [`benchmarks/gpu/hosted_mlp/`](../benchmarks/gpu/hosted_mlp/)):

| Physical Device / Workload | Backend | Warm CPU / Ref | Warm GPU / Taut | Speedup / Utilization | Verification Receipt |
| --- | --- | ---: | ---: | ---: | --- |
| Apple M4 Max (2-layer FP32 MLP `256×256`) | Metal | `20.364 ms` | **`1.057 ms`** | **`19.3×` vs CPU** | `benchmarks/gpu/hosted_mlp/results_m4_max.json` |
| Apple M4 Max (`Llama-3.2-1B` 100% Pure-Taut LLM) | Metal (`std/ai/llm`) | Legacy 20k-LOC ObjC engine | **`415+ tok/s` Q4_0 · `290 tok/s` Q8_0** | `5.4 ms` TTFT · `157 ms` load (0 AI C/ObjC shims) | `std/ai/llm.taut` + `std/ai/kernels.taut` |
| NVIDIA Tesla T4 (SM 7.5, 2-layer FP32 MLP) | CUDA PTX | `42.220 ms` | **`1.200 ms`** | **`35.2×` vs CPU** (`live_objects == 0`) | `benchmarks/gpu/hosted_mlp/results_colab_t4.json` |
| NVIDIA L4 (Ada SM 8.9, 2-layer FP32 MLP + QKV) | CUDA PTX | `44.693 ms` | **`1.118 ms`** | **`40.0×` vs CPU** + 12/12 QKV readback | `benchmarks/gpu/hosted_mlp/results_gce_l4.json` |
| NVIDIA RTX PRO 6000 Blackwell (SM 12.0, MLP) | CUDA PTX | `27.412 ms` | **`0.369 ms`** | **`74.3×` vs CPU** (`live_objects == 0`) | `benchmarks/gpu/hosted_mlp/results_colab_blackwell.json` |
| CUDA Tile-IR Dense GEMM (SM89 Ada / SM90 Hopper / SM120 Blackwell) | CUDA (`tile_gemm_generated.cuh`) | `nvcc`/cuBLASLt | Codegen + CI syntax verified | Hardware-gated (pending SM90/SM120 runner) | `std/gpu/cuda/tile_gemm_generated.cuh` |
| AMD ROCm / Google TPU StableHLO & MLIR | HIPRTC / StableHLO / MLIR | IREE CPU / 4-arch HIPRTC | CI compile & IREE numeric PASS | Hardware-gated (pending physical ROCm/TPU) | `benchmarks/gpu/compare_tpu.py` + CI HIPRTC job |

### 4C. AI Capability, GPU Utilization & Efficiency Comparison vs Industry Frameworks

| Dimension | **Taut** | **Apple MPS / MLX** | **PyTorch + Triton** | **Mojo / MAX** | **CUDA / cuBLASLt** | **llama.cpp** | **JAX / XLA** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Single-Source CPU + GPU + Autograd** | **Native single language**: `@gpu.kernel`, `@gpu.graph`, `std/nn` AMP/VJP, `std/ai/llm`, CPU+GPU same syntax | C++/ObjC/Python + separate MSL shaders | Python host + Triton DSL / C++ CUDA extensions | Single-source Mojo + MAX engine | C++ host + CUDA C++ | C/C++ + hand-tuned Metal/CUDA/CPU backends | Python + XLA HLO compiler |
| **Compile-Time Shape & GPU Safety Proofs** | **Built-in Fail-Closed**: dependent `Matrix[M, K]`/`Tensor` shape proofs, `E0842` barrier uniformity, `E0843` disjoint-write race proofs | Runtime shape checks | Runtime shape errors (some `torch.compile` guards) | Compile-time parameterized shapes (no SMT race/barrier proofs) | None (manual synchronization) | None | Static trace-time shape check (no kernel race proofs) |
| **Apple M4 Max GPU Utilization (Measured)** | **98.4% of MPS** FP16 GEMM (`14.70 TFLOPS`), **67.5% dense peak** Causal FlashAttn-2 (`10.09 TFLOPS`), **86.6% BW** RMSNorm (`473.1 GB/s`), **622.1 GB/s** Q4_0 GEMV | 100% MPS baseline (`14.94 TFLOPS` GEMM); MLX ~90–98% MPS | MPS backend lags native Metal on fused kernels; no Triton Metal | Metal GPU support early/evolving | N/A (NVIDIA only) | Top-tier hand-written Metal Q4_0/FlashAttn | CPU/limited Metal plugin |
| **Automated Kernel Closed Loop (Tile-IR + Autotune)** | **Compiler-generated Tile-IR** (Metal + CUDA SM89/90/120) + physical-hardware autotuner + persistent JSON cache + FP64 ref check | Closed-source vendor kernels (MPS) / hand-written (MLX) | Triton autotuner (excellent on CUDA/ROCm) | MAX Graph + Mojo autotuning | CUTLASS / cuBLASLt heuristics (NVIDIA ceiling) | Hand-tuned per-arch C++/Metal/CUDA | XLA autotuner (strongest on TPU/CUDA) |
| **LLM Inference & Training** | **415+ tok/s** Q4_0 `Llama-3.2-1B` pure-Taut Metal + AMP/VJP/AdamW + multi-rank AllReduce (small model coverage so far) | Strong Apple Silicon LLM inference & LoRA (MLX) | **Industry #1** for training & model breadth | Strong MAX serving engine | **Industry #1** peak NVIDIA kernel perf | **Industry #1** local quantized LLM breadth | **Industry #1** TPU & large-scale SPMD training |
| **Python Ecosystem Bridge** | **Native PEP 703 No-GIL `.so` + PEP 517 `.whl` + `.pyi` + PEP 3118 & DLPack zero-copy** (`taut build --export python`) | MLX native Python bindings | Native Python | Python interop via MAX/Mojo | PyCUDA / CuPy / PyTorch bindings | `llama-cpp-python` bindings | Native Python |
| **Honest Remaining AI/GPU Gaps in Taut** | Physical SM90/SM120 CUDA dense sweeps, physical ROCm/TPU runs, and broader model/operator catalog still maturing | Apple-only | Python overhead, GIL (outside 3.14t), weak static safety | Closed compiler/runtime pieces, slow compile times | Vendor-locked, manual C++ complexity | Inference-focused (no general compiler/training) | TPU/XLA compile latency, Python-bound |

## 5. PEP 703 Free-Threaded Python 3.14t No-GIL Extension & PEP 517 Wheel Packaging

- **Python**: `3.14.7 free-threading build (main, Aug 25 2026, 13:50:14) [Clang 22.1.3 ]` · `Py_GIL_DISABLED=True` · `gil_after_import=False` · `mod.gil_not_used()=True`
- **Extension & Wheel**: `93.4 KB` native `.so` · self-contained PEP 517 package (`pyproject.toml`, `setup.py`, `MANIFEST.in`, `.pyi`) verified with `uv pip install --no-build-isolation` on Python 3.14t · `live_objects=0`
- **Single-Thread & Zero-Copy Speedups**: 1T Compute **`212.6×` faster than Pure Python** (`1824.2 ms` -> `8.58 ms`) · Zero-Copy Dot Product **`44.5×` faster** (`f64 0.150 ms` / `f32 0.155 ms`)

| Threads | Compute Wall | Throughput | Scaling vs 1T | Shared RC + Tensor Stress |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `8.58 ms` | `1748.3 Mops/s` | **`1.00×`** | `6.28 ms` |
| 2 | `8.56 ms` | `3504.7 Mops/s` | **`2.00×`** | `6.28 ms` |
| 4 | `8.62 ms` | `6960.6 Mops/s` | **`3.98×`** | `6.58 ms` |
| 8 | `8.64 ms` | `13888.9 Mops/s` | **`7.94×`** | `6.83 ms` |

## 6. Overall Language Capabilities & Ergonomics Comparison

| Dimension | **Taut** | **Rust** | **Go** | **Swift** | **Zig / C** | **MoonBit / Verus / Lean 4** | **Python / Mojo** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Memory Model** | **MVS + Perceus RC + FBIP + `@mem.arena` + Generational `Store`/`Handle` + `phase(store)`** (zero GC, zero `'a`, `live_objects == 0` verified) | Borrow checker + explicit `'a` lifetimes (zero GC) | Concurrent tri-color GC | ARC (shared mutable reference types) | Manual / explicit allocators | MoonBit: GC; Verus: Rust borrows; Lean 4: Perceus RC | Python: GC; Mojo: Origin ownership |
| **Refinements & Formal Contracts** | **Zero-annotation auto safety + first-class opt-in** (`where`, `requires`/`ensures`/`old()`, loop `invariant`/`decreases`, **Fail-Closed**) | External only (Verus / Flux) | None | None | None | Lean 4 / Verus strongest (high proof burden); MoonBit via Why3 | None |
| **Proof Kernel & Protocol Checking** | **L0 fast + L1 Z3 + zero-dep `FarkasUnsat` proof kernel** + **first-class Quint/TLA+ export** | External tools | None | None | None | Lean 4 has minimal kernel; Quint is spec-only | None |
| **Effects & Capability Security** | **Explicit `pure` + fine-grained `io[Cap]`** + lexical `phase(store)` | None | None | None | None | Koka/Lean effects; Verus/MoonBit lack `io[Cap]` | None |
| **Schema / SemVer Evolution** | **Built-in `taut evolve` & `taut pkg` SemVer gate** + SMT-proved bidirectional lenses | Manual | Manual | Manual | Manual | None | None |
| **Hardware SIMD & Vectorization** | **First-class `Float32x4`/`Float32x8`/`Float64x4`/`Int32x4`/`Int64x4`/`UInt8x16` + 16B zero-alloc bitmasks** across **LLVM AOT, Cranelift JIT & Wasm32 `v128`**; powers 16-way SwissTable `Map` & SIMD JSON/Text | `std::arch` stable; portable `std::simd` nightly | Experimental `simd/archsimd` (`swissmap` in 1.24+) | `SIMD4`/`SIMD16` in stdlib | Zig `@Vector` first-class; C intrinsics | Wasm `v128` (MoonBit) | Mojo `SIMD[DType, width]` first-class |
| **Single-Source CPU + GPU / AI** | **`@gpu.kernel` / `@gpu.graph` + Tile-IR Autotuner** with E0842/E0843 proofs → Metal (98.4% MPS GEMM, 10 TFLOPS FlashAttn-2) / CUDA / ROCm / WGSL / SPIR-V / StableHLO / MLIR | External (`rust-gpu` / `cudarc`) | CGO only | Separate MSL shader language | Manual bindings | Limited | Mojo strong on MLIR GPU/MAX |
| **Typical Binary Size** | **`32.8 KB–51.7 KB`** (matches C `-O3`) | `460.7 KB–557.6 KB` | `2.32 MB–3.59 MB` | `~1–5 MB` (runtime libs) | `32.7 KB–49.1 KB` | Varies (WASM/native) | Interpreter / large MAX runtime |
| **Dev Ergonomics & Feedback** | Go/TS-like syntax, per-fn LSP proof hover/inlay/codelens + sanitized Z3 counterexamples, `6.5 ms` check/JIT, `441 ms` 10k-LOC parallel verify | High borrow-checker learning curve; slower builds | Very fast builds, simple syntax, GC | Clean syntax, Apple-centric tooling | Fast compile, manual memory | High proof syntax overhead (Lean/Verus) | Python: top UX; Mojo: >1s compiles |
| **Ecosystem Maturity (Honest Trade-off)** | **Early** (pure-Taut stdlib + PEP 517 Python 3.14t No-GIL wheels + C/Node/Swift/Java/Rust/Zig FFI; small 3P registry) | Very mature | Very mature | Mature (Apple) | Very mature (C) / growing (Zig) | Academic (Lean) / growing (MoonBit) | Python: #1 ecosystem |

## 7. How to Reproduce & Update This Tracker

```sh
# 1. Build release compiler
cargo build --release --bin taut --locked

# 2. Run the full reproducible suite (updates benchmarks/latest_perf.json + benchmarks/PERFORMANCE.md)
TAUT_NO_CACHE=1 python3 benchmarks/track.py --reps 5 --include-stage3

# 3. Optional: sync the latest dashboard to GitHub Issue #86 and append a commit snapshot comment
TAUT_NO_CACHE=1 python3 benchmarks/track.py --reps 5 --include-stage3 --sync-issue 86 --comment-issue
```

CI workflow: [`.github/workflows/perf-tracker.yml`](../.github/workflows/perf-tracker.yml) (runs on `workflow_dispatch` and weekly schedule).
