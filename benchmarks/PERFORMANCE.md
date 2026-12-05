# Taut Continuous Performance, Compiler Speed & Binary Size Dashboard

> Auto-generated from reproducible in-repo benchmarks via `python3 benchmarks/track.py`. Live tracking issue: **#86**.

## Latest Snapshot Metadata

- **Commit**: `49490c8` (`main`)
- **Measured At (UTC)**: `2026-12-05T05:46:34Z`
- **Host**: `Apple M4 Max` (16 cores, 128.0 GB RAM) · `macOS-27.0.1-arm64-arm-64bit-Mach-O`
- **C Toolchain**: `Homebrew clang version 22.1.8` (`clang -O3`)
- **Rust Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)` (`rustc -C opt-level=3`)
- **Go Toolchain**: `go version go1.27.4 darwin/arm64` (`go build`)
- **Taut Toolchain**: `Taut LLVM 22 -O3 ThinLTO AOT (taut)` (L0/L1 verified + LLVM 22 `-O3` ThinLTO)

## Executive Summary

| Dimension | Latest Measured Result | Reference / Comparison |
| --- | --- | --- |
| **Core Language Runtime (9 benchmarks geomean)** | **`1.02×` C (`-O3`)** | `1.03×` Rust · **`0.80×` Go** (1.26× faster than Go) |
| **Stdlib Containers Runtime (6 benchmarks geomean)** | **`1.33×` C (`-O3`)** | `1.34×` Rust · **`0.57×` Go** (1.76× faster than Go) |
| **Full 15-Benchmark Runtime Geomean** | **`1.14×` C (`-O3`)** | `1.14×` Rust · **`0.70×` Go** (1.44× faster than Go) |
| **Compiled Binary Size (15 workloads)** | **`32.9 KB – 51.5 KB`** (median `33.7 KB`) | C: `32.7 KB–49.1 KB` · Rust: `460.7 KB–557.6 KB` · Go: `2.32 MB–3.59 MB` |
| **Compiler Verification Throughput (10,675 LOC, 4,118 L0/L1 proofs)** | **`204.8 ms` cold parallel** (52,136 LOC/s) | `141.1 ms` 1-fn edit · **`64.6 ms` warm cache** |
| **Compiler Native AOT Build (10,675 LOC, `-O2`)** | **`1519.1 ms` cold** (7,027 LOC/s) | **`93.5 ms` warm `fastbin_v1`** (16.2× faster) |
| **Single-File Dev Loop (`01_fib.taut`)** | check `6.2 ms` cold / `5.5 ms` warm · JIT `5.7 ms` | AOT `-O2`: `278.6 ms` · `-O3`: `226.6 ms` |
| **Taut Compiler Binary (`target/release/taut`)** | **`19.36 MB`** | Includes parser, verifier, Z3 bridge, proof kernel, Cranelift JIT, LLVM 22 AOT, GPU Tile IR & LSP |

## 1. Cross-Language Runtime & Binary Size (C vs Rust vs Go vs Taut)

Metric: median process CPU time (`os.wait4` user+sys, ms), interleaved rounds (`warmup=1`, `reps=5`). Exact 64-bit checksums match across all 4 languages; Taut verifies L0/L1 proofs and `live_objects == 0` on exit.

| Benchmark | C (`-O3`) | Rust (`-O3`) | Go | Taut (`-O3`) | Taut / C | Taut / Rust | Taut / Go | C Size | Rust Size | Go Size | **Taut Size** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_fib` | 181.14 ms | 177.48 ms | 227.42 ms | **183.05 ms** | `1.01×` | `1.03×` | `0.80×` | 32.7 KB | 461.1 KB | 2.32 MB | **32.9 KB** |
| `02_compute_loop` | 64.32 ms | 65.15 ms | 91.53 ms | **65.14 ms** | `1.01×` | `1.00×` | `0.71×` | 32.7 KB | 460.7 KB | 2.32 MB | **32.9 KB** |
| `03_sieve` | 8.19 ms | 8.05 ms | 12.64 ms | **8.44 ms** | `1.03×` | `1.05×` | `0.67×` | 32.8 KB | 477.3 KB | 2.32 MB | **33.4 KB** |
| `04_hashmap` | 14.79 ms | 14.22 ms | 13.51 ms | **14.40 ms** | `0.97×` | `1.01×` | `1.07×` | 33.1 KB | 480.8 KB | 2.32 MB | **50.6 KB** |
| `05_json` | 6.15 ms | 5.95 ms | 14.45 ms | **6.82 ms** | `1.11×` | `1.15×` | `0.47×` | 33.2 KB | 479.4 KB | 3.59 MB | **51.4 KB** |
| `06_dyn_dispatch` | 5.35 ms | 5.31 ms | 7.62 ms | **5.16 ms** | `0.96×` | `0.97×` | `0.68×` | 32.9 KB | 461.9 KB | 2.32 MB | **33.7 KB** |
| `07_simd_dot` | 36.37 ms | 37.24 ms | 37.64 ms | **38.79 ms** | `1.07×` | `1.04×` | `1.03×` | 32.7 KB | 461.2 KB | 2.32 MB | **33.4 KB** |
| `08_packet_codec` | 36.15 ms | 35.79 ms | 27.47 ms | **36.84 ms** | `1.02×` | `1.03×` | `1.34×` | 32.7 KB | 460.7 KB | 2.32 MB | **33.6 KB** |
| `09_mpmc_threads` | 65.07 ms | 65.49 ms | 91.79 ms | **65.32 ms** | `1.00×` | `1.00×` | `0.71×` | 32.9 KB | 557.6 KB | 2.32 MB | **51.5 KB** |
| `11_int_hashmap` | 12.67 ms | 13.38 ms | 19.63 ms | **20.42 ms** | `1.61×` | `1.53×` | `1.04×` | 49.0 KB | 479.8 KB | 2.32 MB | **34.1 KB** |
| `12_list_sort` | 13.51 ms | 5.09 ms | 20.06 ms | **10.48 ms** | `0.78×` | `2.06×` | `0.52×` | 49.0 KB | 478.2 KB | 2.32 MB | **50.0 KB** |
| `13_deque_queue` | 2.02 ms | 4.69 ms | 6.45 ms | **3.70 ms** | `1.83×` | `0.79×` | `0.57×` | 32.7 KB | 461.7 KB | 2.32 MB | **33.7 KB** |
| `14_binary_heap` | 13.58 ms | 16.57 ms | 43.45 ms | **16.65 ms** | `1.23×` | `1.00×` | `0.38×` | 48.9 KB | 461.6 KB | 2.32 MB | **33.8 KB** |
| `15_ordered_map` | 17.32 ms | 13.07 ms | 29.93 ms | **22.76 ms** | `1.31×` | `1.74×` | `0.76×` | 49.1 KB | 478.6 KB | 2.32 MB | **50.6 KB** |
| `16_pod_record_vec` | 3.83 ms | 4.36 ms | 15.42 ms | **5.78 ms** | `1.51×` | `1.33×` | `0.37×` | 48.9 KB | 461.6 KB | 2.32 MB | **33.7 KB** |

## 2. Compiler Scalability (10,675 LOC · 21 Files · 642 Functions · 4,118 Proofs)

| Phase | Mode / Cache State | Wall Time | Throughput / Speedup |
| --- | --- | ---: | ---: |
| 1. Cold serial `taut check` | No cache, single-thread Z3 | `729.7 ms` | 14,630 LOC/s (`1.00×`) |
| 2. Cold parallel `taut check` | Multi-core LPT work-stealing + persistent Z3 | **`204.8 ms`** | 52,136 LOC/s (**`3.56×`**) |
| 3. 1-fn edit incremental `taut check` | Span-shifting edit in 1/20 modules (`fn_v1`) | **`141.1 ms`** | **`5.17×`** vs serial (`1.45×` vs cold parallel) |
| 4. Full warm unchanged `taut check` | Module-level cache hit (median of 3) | **`64.6 ms`** | **`11.29×`** vs cold serial |
| 5. Cold `taut build --opt O2` | Full IR emission + LLVM `-O2` + link | `1519.1 ms` | 7,027 LOC/s (`1.00×`) |
| 6. Warm `fastbin_v1` `taut build --opt O2` | Whole-build AOT fast cache hit (checksum `142041`) | **`93.5 ms`** | **`16.25×`** vs cold build |

## 3. Single-File Dev Loop, Real Application Artifacts & Self-Host Bootstrap

| Target / Workload | Metric | Measured Result |
| --- | --- | ---: |
| `target/release/taut` | Compiler release binary size | **19.36 MB** |
| `benchmarks/taut/01_fib.taut` | Cold / Warm `taut check` | `6.2 ms` / `5.5 ms` |
| `jit_smoke.taut` (`fib(10)`) | Cold Cranelift JIT compile + run (`taut run`) | `5.7 ms` |
| `benchmarks/taut/01_fib.taut` | Cold LLVM AOT `-O2` / `-O3` build | `278.6 ms` / `226.6 ms` |
| `benchmarks/taut/01_fib.taut` | Standalone `-O3` native binary size | **32.9 KB** (stripped `32.8 KB`) |
| `examples/stdlib_test.taut` (Full standard-library regression suite) | Cold `-O3` build / binary size | `1028.0 ms` / **69.1 KB** |
| `benchmarks/taut/http_rps_bench.taut` (4-worker native HTTP/1.1 loopback server) | Cold `-O3` build / binary size | `868.0 ms` / **104.6 KB** |
| `examples/agent/cli_agent.taut` (HTTPS/SSE LLM CLI agent) | Cold `-O3` build / binary size | `868.6 ms` / **238.6 KB** |
| Stage-3 0%-Rust Self-Host Fixed Point (`verify_fixed_point.sh`) | Full Stage-3 == Stage-4 bit-exact SHA-256 build + verify | **`1875.1 ms`** (PASS) |

## 4. Physical GPU Device Baselines (Recorded Qualification Receipts)

End-to-end hosted Float32 2-layer MLP (`256×256`, including host packing, H2D/D2H transfers, compute & exact output verification; see [`docs/gpu-bounded-execution.md`](../docs/gpu-bounded-execution.md) and [`benchmarks/gpu/hosted_mlp/`](../benchmarks/gpu/hosted_mlp/)):

| Physical Device | Backend | Warm CPU (`256×256` 2-layer) | Warm GPU (`256×256` 2-layer) | GPU Speedup | Receipt |
| --- | --- | ---: | ---: | ---: | --- |
| Apple M4 Max | Metal | `20.364 ms` | **`1.057 ms`** | **`19.3×`** | `benchmarks/gpu/hosted_mlp/results_m4_max.json` |
| NVIDIA Tesla T4 (SM 7.5) | CUDA PTX | `42.220 ms` | **`1.200 ms`** | **`35.2×`** | `benchmarks/gpu/hosted_mlp/results_colab_t4.json` |
| NVIDIA L4 (Ada, SM 8.9) | CUDA PTX | `44.693 ms` | **`1.118 ms`** | **`40.0×`** | `benchmarks/gpu/hosted_mlp/results_gce_l4.json` |
| NVIDIA RTX PRO 6000 Blackwell (SM 12.0) | CUDA PTX | `27.412 ms` | **`0.369 ms`** | **`74.3×`** | `benchmarks/gpu/hosted_mlp/results_colab_blackwell.json` |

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
