# Taut Compiler Scalability & Build Efficiency Benchmarks

This directory benchmarks **both** dimensions of compiler iteration speed:

1. **Taut-side verification & build scalability (`run_scale_bench.py`)** — a deterministic synthetic 21-file, **10,675 LOC**, **642-function** Taut project with refined types, records, interfaces, L0/L1 Z3 SMT pre/post-condition proofs, and verified `while ... invariant ... decreases` loops (**4,118 total proofs**: 2,303 L0-fast + 1,815 L1-Z3).
2. **Rust-side compiler build efficiency** — workspace crate splitting (`taut-evolve`, `taut-gpu`), external integration tests (`crates/taut-verify/tests/verifier_suite.rs`), and Cargo build profiles (`[profile.dev]`, `[profile.dev-opt]`).

---

## 1. Run the 10k-LOC Taut Scalability Benchmark

```bash
# Build a fast optimized compiler binary (incremental ~3–7s on edits)
cargo build --profile dev-opt -p taut-cli --locked

# Or build full release binary
cargo build --release -p taut-cli --locked

# Run the 10,675-LOC synthetic benchmark (generates temp project under /tmp)
python3 benchmarks/compiler_scale/run_scale_bench.py \
  --taut target/release/taut \
  --json /tmp/taut-scale-10k.json
```

### Verified 10k-LOC Results (Apple Silicon, 21 files, 10,675 LOC, 642 functions, 4,118 proofs)

| Phase | Mode / Cache State | Wall Time | Speedup |
| --- | --- | ---: | ---: |
| 1. Cold serial `taut check` | `TAUT_NO_CACHE=1 TAUT_NO_DISK_CACHE=1 TAUT_SERIAL_VERIFY=1` | `3,191.0 ms` | `1.0×` |
| 2. Cold parallel `taut check` | Multi-core LPT work-stealing + persistent Z3 (`TAUT_NO_CACHE=1`) | `772.8 ms` | **4.13×** vs serial |
| 3. 1-fn edit incremental `taut check` | Span-shifting edit in 1/20 modules (`fn_v1` early-cutoff cache) | `289.5 ms` | **11.0×** vs serial (**2.7×** vs cold parallel) |
| 4. Full warm unchanged `taut check` | `verify_v16` module-level cache (median of 3) | `146.6 ms` | **21.8×** vs serial |
| 5. Cold `taut build --opt O2` | Full IR emission + `clang -O2` + link (`TAUT_NO_CACHE=1`) | `4,580.9 ms` | `1.0×` |
| 6. Warm `fastbin_v1` `taut build --opt O2` | Whole-build AOT fast cache hit (verified native checksum `142039`) | `182.2 ms` | **25.1×–31.8×** vs cold build |

---

## 2. Compiler Rust Build & Iteration Workflow

To keep compiler development fast as the workspace grows (~197k Rust LOC across 11 crates):

- **Parallel crate decoupling**:
  - `crates/taut-evolve` (~19.3k LOC) split out of `taut-verify` — compiles in parallel with `taut-gpu` and `taut-codegen`; editing evolution logic no longer rebuilds `taut-verify` or `taut-codegen`, and `taut-wasm-playground` no longer compiles evolution code.
  - `crates/taut-gpu` (~16k LOC + `naga` dev-dependency) split out of `taut-codegen` — compiles with zero Cranelift dependency; `cargo test -p taut-codegen` no longer compiles `naga`.
  - `crates/taut-codegen/src/llvm_aot/` split from a single 14,068-LOC monolith into 8 submodules (`mod.rs`, `driver.rs`, `c_abi.rs`, `ir_module.rs`, `fn_gen.rs`, `stmts.rs`, `exprs.rs`, `analysis.rs`) for finer CGU partitioning and faster incremental LLVM backend edits.
  - `crates/taut-verify/tests/verifier_suite.rs` (~10.5k LOC) moved out of `src/` into an external integration test so editing verifier tests links against the prebuilt `libtaut_verify.rlib`.
- **Cargo profiles in root `Cargo.toml`**:
  - `[profile.dev]`: `debug = "line-tables-only"` + `split-debuginfo = "unpacked"` with `[profile.dev.package."*"] debug = 0` to cut DWARF I/O and link latency while preserving `file:line` backtraces.
  - `[profile.dev-opt]`: `opt-level = 2`, `codegen-units = 256`, `incremental = true`, `lto = false`, `debug = 0`.

### Measured Incremental Compiler Iteration Times (`cargo build --profile dev-opt -p taut-cli`)

| Edited Crate / Layer | Incremental Optimized Rebuild (`dev-opt`) |
| --- | ---: |
| `crates/taut-codegen/src/llvm_aot.rs` (LLVM backend edit) | **2.81 s** |
| `crates/taut-verify/src/checker/exprs.rs` (verifier edit) | **4.12 s** |
| `crates/taut-syntax/src/project.rs` (root AST/project edit, full downstream rebuild) | **6.95 s** |

Use `--profile dev-opt` for day-to-day compiler hacking and dogfooding (`target/dev-opt/taut`), and `--release` for final benchmarks and distribution artifacts.
