# Changelog

All notable changes to **Taut** are documented in this file.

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
