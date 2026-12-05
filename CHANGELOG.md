# Changelog

All notable changes to **Taut** are documented in this file.

## [Unreleased] — `v0.3.1` Prep

Compiler architecture hardening, unified Typed SSA Lowered-IR, MIR Verifier Milestone 4–5, Stage-3 self-hosting expansion, TSan-verified concurrency runtime, GPU buffer-reuse & auto-tiling, and contract-aware API docs.

### Highlights
- **Compiler Architecture & Modularity (PR #71, #72)**:
  - Deduplicated lowering verification (`inline_embedded_gpu_shaders_with_mir`, `prepare_program_for_codegen_with_mir`), pruned `taut-codegen` normal dependencies, and externalized `taut_wasm32_rt.c` & `taut_freestanding_rt.c` with Clang `-Wall -Werror` tests.
  - Split the 5 remaining 4k–6k LOC monolithic Rust modules (`taut-evolve::sym_eval`, `taut-prove::mir_verify`, `taut-prove::smt`, `taut-syntax::comptime`, `taut-syntax::project`) into cohesive submodule directories.
- **Fault-Tolerant Parser Recovery & Full `SemanticIndex` LSP (PR #73)**:
  - Added fault-tolerant `parse_with_recovery` for incomplete expressions (`expr.`), statements, unclosed blocks, and top-level items.
  - Added `expr_end_types` and `ScopedBindingDef` (`FN_VERIFY_CACHE_VERSION = "v5"`) for chained-receiver Hover/Go-to-Def/`.` completion (`wrap(21).describe()`) and lexical-scope-isolated local Rename/References in `taut lsp`.
- **Unified Typed SSA Lowered-IR & Perceus FIP Drop-Reuse (PR #74)**:
  - Added `taut-lower::ssa_ir` (`LoweredModule`, `LayoutTable`, explicit `RcInc`/`RcDec`/`MoveSlot`/`AllocReuseObj`, shared POD stack promotion, RC elision, and FIP drop-reuse passes) plus shared C11 `taut_rc_drop_reuse` across Cranelift JIT and LLVM AOT with 3-way differential parity (`Interpreter == JIT == LLVM AOT`, `live_objects == 0`).
- **MIR Verifier Milestone 4–5 (PR #75)**:
  - Added `verify_program_via_mir_m5` over `taut-mir` CFG + Z3 SMT with $O(N)$ fresh phi/rc DAG encoding covering nested records + `where` invariants, payload-bearing `enum` ADTs & exhaustive `match`, `List[T]` Fail-Closed bounds safety, exact IEEE-754 `Float`/`Float32`, self-recursive `pure fn` `@verify.decreases` termination, and `inout` + `old(...)` snapshots.
- **Stage-3 Self-Hosting Compiler Expansion (PR #76)**:
  - Expanded 0%-Rust `examples/bootstrap/stage3/taut_selfhost.taut` with payload `enum`/`match` destructuring, generic function/record monomorphization (`@s3_same__Int` vs `@s3_same__Text`), capturing closures (`@s3___clo_N`), Fail-Closed selective imports (`import mod.{sym}`), and L0 `requires`/call-site refinement checking (`E0402`) while keeping bit-exact SHA-256 Stage-3 == Stage-4 `.ll` & `.o` fixed point.
- **Async OS Reactor Hardening, Multi-Channel `select2` & C11 TSan Verification (PR #77)**:
  - Audited and eliminated all C11 data races under `-fsanitize=thread` in `taut_perceus_core.c` and `taut_sync.c` with zero hot-path overhead; added standalone TSan harness (`test_rt_tsan.c` / `c_runtime_tsan_concurrency_and_reactor`).
  - Added kernel-parked zero-spin `taut_chan_select2_timeout`, fair `std.sync.sync.select2_recv_timeout`, and hardened macOS `kqueue` mask-downgrade (`EV_DELETE | EV_RECEIPT`) & `EINTR`-safe reactor waits across JIT and AOT.
- **GPU `@gpu.graph` Buffer Liveness/Reuse & Cross-Backend Auto-Tiling (PR #78)**:
  - Added `GraphMemoryPlan` (256B-aligned Best-Fit interval coloring + formal zero-aliasing-conflict verifier) wired into `CompiledTensorGraph` and MSL/CUDA/StableHLO emitters.
  - Added architecture-aware `AutoTilePlan` across Apple Metal, NVIDIA CUDA Ampere+, AMD ROCm CDNA/RDNA, and Vulkan SPIR-V with bank-conflict-free shared-memory padding, cross-backend tiled GEMM kernel emission, and `< 1e-4` numerical parity simulators for GEMM & FlashAttention.
- **Contract-Aware `taut doc`, Strict `taut pkg verify` & Release Readiness (PR #79)**:
  - Upgraded `taut doc` (`crates/taut-cli/src/cli/doc.rs`) to emit static HTML (with live sidebar search), Markdown (`API.md`), and `search-index.json` including `///` doc comments, `requires`/`ensures`/`where` contracts, `@domain.attr` tags, `impl` methods, and `@ffi.repr(C)` byte-offset ABI layout tables.
  - Hardened `taut pkg verify` with per-package SHA-256 mismatch diagnostics, placeholder digest rejection, `--workspace` support, and `verify_package_bundle_integrity`; added `packaging/scripts/check-ecosystem-sync.sh`.
- **Fine-Grained Capability Effects `io[Cap]` & Lexical `phase(store)` Blocks (PR #80)**:
  - Added explicit capability effect sets `/ io[Fs, Net, Clock, Db, Env, Process, Stdio, Gpu]` and `/ io[]` with Fail-Closed subset enforcement (`E0860`) across syscalls, user callees, and effect-polymorphic callbacks.
  - Added context-sensitive `phase(store) { ... }` / `phase store { ... }` short access blocks enforcing no `await` (`E0861`), no structural store mutation/reassignment (`E0862`), and no store/view escape (`E0863`) across JIT and LLVM AOT with zero runtime overhead and `live_objects == 0`.
- **Minimal-TCB Proof Kernel, First-Class Quint Export & MIR Coverage Telemetry (PR #81)**:
  - Added zero-external-dependency, WASM-compatible `crates/taut-prove/src/proof_kernel.rs` (`taut verify-proofs <dir> --solver kernel|all`) auditing SHA-256 committed algebraic proof steps (`IntervalContains`, `CongruenceAdd`, `BoundsIndexSafe`, `LinearCombination`, `OctagonTriangle`, `InductionTermination`, `SmtCertIntegrity`).
  - Added first-class Quint (`.qnt` + `.scope.json`) protocol export (`taut modelcheck --export-quint <dir> --backend quint`) for user `impl StateMachine` and built-in distributed protocols, plus MIR verification coverage percentage reporting (`mir_coverage_pct()`).
- **RPO Unified `ssa_ir` Expansion, Kernel-Parked N-Way `select` & `AsyncIterator` (PR #82)**:
  - Upgraded `taut-lower::ssa_ir` to Reverse Post-Order (RPO) block lowering with `MirType::Any` merge-param refinement, adding full Tuple (`TAG_TUPLE = 9`) and payload `Enum` destructuring with 3-way differential parity (`Interpreter == Cranelift JIT == LLVM AOT`, `live_objects == 0`).
  - Added kernel-parked fair round-robin `taut_chan_select_n_timeout` (TSan verified across 4 channels), `std.sync.sync.select_recv_any_timeout`, `std.core.iter.AsyncIterator`, and `ChannelStream[T]`.
- **Package Evolution SemVer Gate, Multi-Node Raft-KV Substrate, OS Sandbox & `SyncArchetype` (PR #83)**:
  - Integrated `taut_evolve::check_evolution` into `taut pkg publish --prev` and `taut pkg verify --evolve-against` (Fail-Closed blocking breaking schema changes without a major SemVer bump).
  - Added multi-node deterministic Raft-KV consensus substrate (`crates/taut-dist/src/raft_substrate.rs`) with split-brain quorum fencing & snapshot recovery, symlink-hardened macOS Apple Seatbelt / Linux rlimit OS sandbox (`crates/taut-dist/src/sandbox.rs`), and extensible `pub interface SyncArchetype` in `std/sync/topology.taut`.
- **Windows Native CI, Android/Windows ELF/COFF ABI Checks & Stage-3 Expansion (PR #84)**:
  - Added native `windows-latest` CI job in `.github/workflows/ci.yml` and structural Android AArch64 ELF64 / Windows ARM64 & x86_64 COFF ABI symbol verification (`crates/taut-llvm/tests/cross_target_abi.rs`).
  - Expanded 0%-Rust Stage-3 self-hosting compiler with `mutate`, `phase(store)`, and LIFO `defer` cleanup blocks while keeping bit-exact SHA-256 Stage-3 == Stage-4 `.ll` & `.o` fixed point.
- **Multi-Device SPMD Collectives, BF16 Checkpoint Parity & Qualification Harness (PR #85)**:
  - Added executable Ring-AllReduceSum / AllGather, Data-Parallel (DP=2/4/8), Megatron Tensor-Parallel (TP=2/4/8), and BF16 dynamic loss-scaling checkpoint/resume bit-exact parity verification in `crates/taut-gpu/src/tile_ir/ad_spmd.rs` + `tests/gpu/qualify_hetero.py`.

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
