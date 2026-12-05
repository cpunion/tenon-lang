# Changelog

All notable changes to **Taut** are documented in this file.

## [v0.4.0] — 2026-12-06

Major milestone release spanning **45 PRs (#65–#110)**: **`0.91× C (-O3)`** / **`0.90× Rust (-O3)`** / **`0.52× Go`** across all 16 CPU, container & zero-GC cyclic-graph benchmarks (with **33.9 KB** median native binaries), **zero-annotation L0 DBM + minimal-TCB `FarkasUnsat` proof kernel** (`26×` cold-check speedup, `37.3 ms` median), **hardware-ceiling Metal & CUDA Tile-IR LLM operators** (GEMM `98.4%` MPS, FlashAttention-2 Fwd/Bwd, GQA FlashDecoding, MoE SwiGLU, RMSNorm, Q4_0 GEMV), **first-class SIMD across LLVM/JIT/Wasm32**, **PEP 703 Python 3.14t No-GIL wheels**, **Go-style shared global cache with per-package LRU GC**, and **auto-synced documentation website & browser WASM Playground**.

### Highlights
- **Zero-Annotation Formal Verification Depth, Minimal-TCB `FarkasUnsat` Kernel & 26× Cold-Check Speedup (PR #80, #81, #98, #101, #108)**:
  - Added fine-grained capability effect sets `io[Fs, Net, Clock, Db, Env, Process, Stdio, Gpu]` (`E0860`) and lexical `phase(store)` access blocks (`E0861`–`E0863`).
  - Built zero-external-dependency, WASM-compatible `crates/taut-prove/src/proof_kernel.rs` (`taut verify-proofs --solver kernel|all`) with in-process `FarkasUnsat` proof auditing across offset-indexed multi-hop list bounds, `nsw` overflow freedom (`+`/`-`/`*`), and NonZero divisors (`811` stdlib kernel-audited proofs; `1,599` zero-annotation auto-proofs across all 16 benchmarks at `0.00%` annotation density).
  - Added 4-hop L0 DBM relational bounds, difference-alias tracking (`m = hi - lo + 1`) with sound mutation invalidation, binary-search midpoint synthesis, exact pure-LIA shift encoding (`(mod (* x 2^k) 2^64)`), and speculative fast-budget bounds elision — cutting `12_list_sort` cold check `26.7×` (`1,650 ms -> 61.8 ms`) and median benchmark cold check to **`37.3 ms`**.
  - Added first-class Quint (`.qnt` + `.scope.json`) protocol export (`taut modelcheck --export-quint`) and per-function LSP proof/counterexample diagnostics (PR #103).
- **C-Class Native Performance & Zero-GC Stdlib Containers — `0.91× C (-O3)` Geomean (PR #90, #92–#97, #99, #101, #110)**:
  - **First-Class Hardware SIMD**: Added `Float32x8`, zero-alloc 16B bitmask probes, vector load/select/shuffle, first-class SIMD operators, and hardware FMA (`@llvm.fma.v2f64` / `mul_add`) across **LLVM 22 AOT, Cranelift JIT, and Wasm32 `v128` (`-msimd128`)** (`07_simd_dot` at `1.01× C`, `0.98× Rust`).
  - **LLVM AOT & Memory Optimizations**: Interprocedural uniqueness, stack-promoted `@ffi.packed` SROA, mutable record SROA, 64B-aligned Flat POD `List[Pod]` with loop-level `(len, cap)` register caching (`16_pod_record_vec` at `1.02× C`, `0.90× Rust`, `cow_clones=0`, `live_objects=0`), Apple Silicon ThinLTO `-mcpu=native`, and `cold noreturn` trap declarations (`@taut_rt_panic`/`@taut_rt_assert_fail`/`@taut_rt_overflow_trap`).
  - **High-Performance Stdlib**: 16-way SwissTable `Map` (`0.90× C`), 32-way flat-arena B-Tree `OrderedMap` (`0.64× C`), 4-ary `MinHeap` (`0.77× C`), branchless Lomuto `pdqsort` (`0.44× C`), SIMD JSON/Text scanners, zero-GC generational `CyclicGraph` (`0.98× C`, `5.5×` faster than Go GC), and Slowloris-hardened C10K HTTP server.
- **GPU / AI Tile-IR Closed Loop Across Apple Metal & NVIDIA CUDA (PR #78, #85, #91, #100, #102, #109)**:
  - Added compiler-generated zero-hand-edit Metal & CUDA Tile-IR headers (7 Metal + 4 CUDA headers guarded by byte-exact CI drift checks) plus persistent hardware autotuning cache & pluggable Linalg+GPU MLIR dialect export.
  - Physical Apple M4 Max parity: FP16 `simdgroup_float8x8` GEMM **`14.72 TFLOPS` (`98.4%` of Apple MPS)**, Causal FlashAttention-2 Fwd **`10.06 TFLOPS`**, zero-atomic FlashAttention-2 Bwd `dQ/dK/dV` **`2.48 TFLOPS`**, register-promoted GQA KV-Cache FlashDecoding **`393.6 GB/s`**, fused SwiGLU + Sparse MoE Top-K **`476.1 GB/s`**, fused FP32 RMSNorm **`463.7 GB/s`**, and quantized `Q4_0` GEMV **`634.3 GB/s`**.
  - Added multi-device SPMD collectives (Ring-AllReduce/AllGather, DP/TP) and BF16 checkpoint parity verification.
- **PEP 703 Free-Threaded Python 3.14t No-GIL & Self-Contained PEP 517 Wheels (PR #89, #103)**:
  - Added `taut build --export python` producing self-contained PEP 517 wheels and PEP 703 No-GIL extensions with atomic shared RC and zero-copy Buffer/DLPack tensors (**`219.7×`** 1T speedup vs pure Python, **`7.76×`** 8-thread weak scaling, **`44.8×`** zero-copy dot product, `live_objects=0`).
- **Go-Style Unified Global Cache & Auto-Synced Website / Playground (PR #87, #88, #104–#107)**:
  - Added unified global cache root (`taut cache dir|status|gc|clean`) with two-tier per-package version LRU, variant buckets (`rt_mask` + monomorphized symbols) to prevent multi-repo thrashing, 24h working-set grace window, and detached async background GC.
  - Added `scripts/sync_site.py` + `scripts/verify_site_and_examples.py` keeping `site/` (27 stdlib namespaces / 107 modules, 36 keywords, 48 domain attrs, 20 CLI commands, 83 error codes, 16 benchmarks), `README.md`, and the browser WASM Playground automatically synced and verified on every CI run.
- **Compiler Architecture, Unified SSA-IR, Stage-3 Self-Hosting & Ecosystem Tooling (PR #65–#77, #79, #82–#84)**:
  - Unified Perceus RC core (`taut_perceus_core.c`) and Typed SSA Lowered-IR (`taut-lower::ssa_ir`) with FIP drop-reuse across Cranelift JIT and LLVM AOT, split `taut-prove` / `taut-lower` / `taut-cli` modules, and added TSan-verified async OS reactor (`select2`/`select_n_timeout`, `AsyncIterator`).
  - Expanded 0%-Rust Stage-3 self-hosting compiler (`ADTs`, monomorphized generics, closures, `mutate`, `phase(store)`, LIFO `defer`, L0 checks) maintaining bit-exact SHA-256 Stage-3 == Stage-4 fixed point (`4.8s`).
  - Added MIR Verifier Milestone 4–5, fault-tolerant LSP parser recovery & `SemanticIndex`, contract-aware `taut doc`, `taut pkg verify --evolve-against` SemVer gate, Raft-KV substrate, Seatbelt/rlimit OS sandbox, and native Windows CI.

---

## [v0.3.0] — 2026-12-05

Major compiler throughput, multi-core async structured concurrency, unlimited >64-field overflow Perceus RC, LSP IDE ergonomics, and standalone ecosystem repository launch.

### Highlights
- **Compiler Architecture Split & Build Acceleration (PR #56, #58, #59)**:
  - Split `crates/taut-evolve` (19.3k LOC), `crates/taut-gpu` (16k LOC + `naga`), `crates/taut-llvm` (36k LOC, zero Cranelift deps), and `crates/taut-wasm-client` (zero external deps, decoupling `taut-dist` from `taut-codegen`/`cranelift-*`).
  - Modularized `taut-verify` (`checker/`, `evolve/`), `taut-codegen` (`jit/`), `taut-llvm` (`llvm_aot/`, `lower_interfaces/`), and externalized `verifier_suite.rs` and `llvm_aot_suite.rs`.
  - Added `[profile.dev]` (`line-tables-only`, unpacked split-debuginfo) and `[profile.dev-opt]` for ~2–7s incremental compiler rebuilds.
- **Verification Scalability: LPT Parallelism, `fn_v2` Transitive Dep-Graph Cache & L0 Float Propagation (PR #54, #61)**:
  - Multi-core LPT parallel per-function verification, sound COI + non-FP SMT fast path (`8.1×–12.8×` cold speedup), and `fastbin_v1` whole-build AOT cache (`18.1×–29.2×` warm O2 rebuilds).
  - Upgraded per-function early-cutoff cache to `fn_v2` transitive call-graph dependency tracking so editing a `pure fn` only invalidates its transitive callers (`10,675 LOC` / 642 fns / 4,118 proofs: `368.8ms` cold parallel, `173.2ms` 1-`pure fn` edit, `81.0ms` warm).
  - Added L0 float `pure fn` summary & bounded non-recursive body unfolding (discharging finite float pipelines with 0 L1 Z3 FP proofs while remaining Fail-Closed on unproved `NaN`).
- **Multi-Core Work-Stealing Async & Unlimited `>64`-Field Overflow RC (PR #55, #60)**:
  - Implemented `RC_MASK_OVERFLOW` (`u64::MAX - 1`) overflow RC bitmap descriptors across both Cranelift JIT and LLVM AOT with zero header bloat (`ObjHeader` stays 40B) and zero overhead for `<=64`-field objects; verified 70-field COW clone + overwrite with `live_objects=0` on both JIT & LLVM AOT.
  - Added static `Send`/`Cell[T]`/`E0611`/`E0810` checks across `thread_spawn`, `task_spawn`, `TaskScope.spawn`, and `AsyncScope.spawn_async`.
  - Added bounded backpressure `Channel[T]`, O(1) persistent-registration `AsyncExecutor`, hierarchical `CancelToken.child()`, `async_sleep_cancellable`, `AsyncExecutor.run_all_cancellable`, multi-core work-stealing `AsyncScope`, `run_all_parallel`, and `TaskScope.cancel_and_join`.
- **Self-Hosting Stage-3, Pure-Taut Comptime, LSP & Debuggers (PR #57, #61, #62)**:
  - Expanded Stage-3 self-hosting compiler (`examples/bootstrap/stage3/taut_selfhost.taut`) with `for ..`/`..=`, `while invariant decreases`, `impl` record methods, and mutable field assignment (`p.field = val`) with bit-exact SHA-256 Stage-3 == Stage-4 `.ll` & `.o` fixed point.
  - Added pure-Taut `@comptime.check` frontends in `std/mem/mem.taut` and `std/ffi/ffi.taut`.
  - Added cross-file LSP Rename/References/Implementation/Call Hierarchy, inferred `let`/`var` type inlay hints, `Debug` & `Emit @test Repro` Code Lenses, `documentHighlight`, and `foldingRange`.
  - Upgraded `editors/lldb_taut.py` and `editors/gdb_taut.py` for `RC_MASK_OVERFLOW` (>64-field bitmaps) and LLDB `TautObjChildrenProvider` synthetic children.
- **Standalone Ecosystem Repos & Packaging (PR #53, #58, #62)**:
  - Published and CI-verified standalone repos [`taut-lang/taut-ai`](https://github.com/taut-lang/taut-ai), [`taut-lang/taut-web`](https://github.com/taut-lang/taut-web), [`taut-lang/taut-desktop`](https://github.com/taut-lang/taut-desktop), and [`taut-lang/taut-game`](https://github.com/taut-lang/taut-game) with portable `taut.lock` (`source = "path:."`).
  - Added Windows Scoop manifest (`packaging/scoop/taut.json`), Arch AUR `PKGBUILD` (`packaging/aur/PKGBUILD`), Git-backed Package Registry index (`packaging/registry/index.json`), and Homebrew tap [`taut-lang/homebrew-tap`](https://github.com/taut-lang/homebrew-tap).

---

## [v0.2.0] — 2026-12-04

Major language convergence, extensible pure-Taut metaprogramming, zero-shim AI/GPU cleanup, and IDE/LSP polish release.

### Highlights & Breaking Changes (Clean Break, Zero Legacy Compat)
- **36-Keyword Core Syntax & Importable `@domain.name` Attributes (PR #44, #45)**:
  - Pruned legacy domain DSL keywords (`gpu_kernel`, `gpu_graph`, `gpu_struct`, `lock_lattice`, `acquires`, `evolution`, `view`, `stream`, `subscriber`, `channel`, `client`, `lemma`, `checkfree`, `no_heap`, `arena`, `fip`, `repr`, `packed`, `align`, `export`, `link`, `c_src`, `test`, `ghost`, `must_use`, `bitfield`, `bits`, `strict_match`, `model_check`).
  - Converged all domain annotations into importable module-qualified attributes:
    - `import std.nn.gpu` (or `import std.gpu.attr as gpu`) → `@gpu.kernel`, `@gpu.graph`, `@gpu.struct`
    - `import std.ffi` → `@ffi.repr(C)`, `@ffi.packed`, `@ffi.align(N)`, `@ffi.export`, `@ffi.link`, `@ffi.c_src`
    - `import std.mem` → `@mem.no_heap`, `@mem.arena`, `@mem.fip`
    - `import std.verify` → `@verify.model_check`, `@verify.lemma`, `@verify.checkfree`, `@verify.strict_match`
    - `import std.evolve` → `@evolve.schema`, `@evolve.field`, `@evolve.migration`, `@evolve.archive`, `@evolve.retain`, `@evolve.allow_loss`, `@evolve.from`, `@evolve.alias`, `@evolve.requires_cap`, `@evolve.supports_cap`
    - `import std.lock` → `@lock.lattice`, `@lock.acquires(...)`
    - `import std.sync.topology as sync` → `@sync.view`, `@sync.stream`, `@sync.subscriber`, `@sync.channel`, `@sync.client`, `@sync.axis`
  - Unimported domain attributes fail closed with `E0216` (with one-click LSP Quick Fix!).
- **Pure-Taut User-Extensible Metaprogramming (`pub attr`, `@comptime.check`, `callees_of`) (PR #45, #48)**:
  - Added first-class `pub attr`, `attr_id(...)`, `@comptime.check`, `callees_of(...)`, `compile_error_at(...)`, and `comptime_emit_artifact(...)`.
  - Replaced hardcoded Rust `@lock.*` and `@sync.*` verifiers with pure-Taut `std/lock/lock.taut` and `std/sync/topology.taut`.
  - Added pure-Taut `@comptime.check` metadata & slot-uniqueness frontends in `std/evolve/evolve.taut` and `std/verify/verify.taut`.
- **`pub import` Module Re-Exports & LSP Attribute UX (PR #47)**:
  - Added `pub import pkg [as alias]`, `pub import pkg.*`, and `pub import pkg.{A, B as C}` re-exporting both symbols and `pub attr`s across project loading and WASM virtual stdlib resolution (private `import`s never leak).
  - Deduplicated `@gpu.*` across `std/gpu/{metal,vulkan}/gpu.taut` and `std/nn/gpu.taut` via `pub import std.gpu.attr as gpu`.
  - Added LSP `E0216` Quick Fix auto-import, context-aware `@` / `@mod.` attribute completion, and exact cross-file `pub attr` Go-to-Definition and Hover.
- **Strict Qualified Imports, Variadics, Function Overloading & Literate Markdown (PR #37–#43)**:
  - Default-qualified dotted imports (`E0108`), removed string-path imports (`E0109`), variadic parameters (`...xs T`), static overloading, implicit discard + `@must_use` (`E0822`), Literate Markdown (`.md` / `.taut.md`) & `taut doctest`.
- **Pure-Taut AI Engine & GPU HAL Consolidation (-58,000+ LOC Native Shims) (PR #38, #40, #46)**:
  - Replaced C/ObjC LLM/ASR/TTS/VLM shims with Pure-Taut `std/ai/` engine + unified Metal/CUDA/ROCm/Vulkan generic HALs (zero embedded AI kernels in any GPU backend).
- **Compiler Throughput, Unified Persistent Caching & Parallel 10-Job CI (PR #49)**:
  - Eliminated O(N²) AST deep-cloning in `L0Env`/`SmtQuery` via `Arc` symbol tables and O(N) `Checker::new()` setup, reset `ssa_counter` per function for position-independent VC hashing, and cached deterministic `:rlimit`-bounded Z3 `unknown` results (dropping 1-line-edit VC-warm `taut check std/nn/nn_test.taut` from **2.91s → 0.11s**, **26.5× faster**).
  - Upgraded verification cache to O(1) sharded `.taut-cache/verify_v16/<hash>.json`, added sharded model-checking cache `.taut-cache/mc_v1/<hash>.json`, added linked-binary cache `bin_<hash>.out` in LLVM AOT, and unified caching across `check`, `run`, `test`, `build`, `build-wasm`, `bench`, `doctest`, and `modelcheck` (**93.7× faster** warm `taut test`, **80.0× faster** warm `taut modelcheck`, **10.4× faster** warm `taut build`).
  - Split serial macOS CI into 4 parallel jobs with compiler-version-keyed `.taut-cache`, cutting CI wall-clock time from **27m24s → ~7m45s** (**3.5× faster** even on cold cache).
- **Verifier, Formatter, Stage-3 Bootstrap & Ecosystem Hardening (PR #48, #50)**:
  - Upgraded `crates/taut-verify` branch merging to sound multi-variable `if / else if` + nested-`if` SSA phi-nodes (proving `examples/dogfood/quant_backtest.taut` loop invariants with zero source changes).
  - Upgraded `taut fmt` for balanced `{} / () / []` indentation, `"""..."""` preservation, and `pub import` / `pub attr` / `@domain.name(...)` normalization.
  - Synced Stage-3 self-hosting bootstrap (`examples/bootstrap/stage3`) for `pub import`, `@domain.attr`, and `unsafe { ... }` while preserving bit-exact SHA-256 Stage-3 == Stage-4 fixed point.
  - Hardened CI & workspace tests to verify every `taut pkg export-repo` standalone package (`taut-ai`, `taut-web`, `taut-desktop`, `taut-game`) independently outside the monorepo (including external consumer imports).

### Migration Guide (`v0.1.0` → `v0.2.0`)
| `v0.1.0` Syntax | `v0.2.0` Replacement | Required Import |
|---|---|---|
| `import "./foo.taut"` | `import pkg.foo` / `import pkg.foo.*` | — |
| `gpu_kernel fn k(...)` | `@gpu.kernel fn k(...)` | `import std.nn.gpu` |
| `lock_lattice L { A < B }` | `@lock.lattice enum L { A, B }` | `import std.lock` |
| `fn f() acquires(A, B)` | `@lock.acquires(A, B) fn f()` | `import std.lock` |
| `@repr(C)` / `@export` | `@ffi.repr(C)` / `@ffi.export` | `import std.ffi` |
| `@no_heap` / `@fip` | `@mem.no_heap` / `@mem.fip` | `import std.mem` |
| `@model_check(...)` / `@checkfree` | `@verify.model_check(...)` / `@verify.checkfree` | `import std.verify` |
| `evolution E from v1 to v2 { ... }` | `@evolve.migration(...) pure fn ...` | `import std.evolve` |
| `view V { ... }` / `stream S { ... }` | `@sync.view record V { ... }` / `@sync.stream` | `import std.sync.topology as sync` |

---

## [v0.1.0] — 2026-12-04

Initial multi-platform stable release (9 targets across macOS, Linux, Windows, Homebrew, WinGet, Gemfury APT/YUM, `setup-taut`, and WASM Playground).
