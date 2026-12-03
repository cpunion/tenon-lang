# Tenon

**Ordinary code. Machine-checked before runtime.**

[![CI](https://github.com/cpunion/tenon-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/cpunion/tenon-lang/actions/workflows/ci.yml)
[![Website & WASM Playground](https://img.shields.io/badge/docs%20%26%20WASM%20playground-live-a9441d)](https://cpunion.github.io/tenon-lang/playground/)
[![License: MIT](https://img.shields.io/badge/license-MIT-266037)](LICENSE)

Tenon is an open-source, zero-GC systems, GPU, and AI programming language built around **progressive formal verification** and **Code-as-Verification**. Write clean, everyday code with zero extra syntax — then layer on refinement types, executable `StateMachine` model checking, erased `ghost` proofs, and single-source GPU kernels on the **exact same Shared-MIR** that compiles to Cranelift JIT, LLVM AOT, WebAssembly, and five GPU backends.

- **[Try the Pure-WASM Browser Playground](https://cpunion.github.io/tenon-lang/playground/)** — real Rust Tenon compiler (`tenon-syntax` + `tenon-mir` + `tenon-verify`) running 100% client-side in WebAssembly (zero backend server)
- **[Getting Started Guide](https://cpunion.github.io/tenon-lang/guide/)** · **[Language Specification](https://cpunion.github.io/tenon-lang/spec/)** · **[Cookbook](https://cpunion.github.io/tenon-lang/cookbook/)** · **[Standard Library (21 namespaces)](https://cpunion.github.io/tenon-lang/stdlib/)** · **[References](https://cpunion.github.io/tenon-lang/references/)**

---

## Five Orthogonal Capabilities

| Pillar | Syntax / Primitives | What Tenon Guarantees |
|---|---|---|
| **1. Progressive Refinements & Contracts** | `where`, `requires`, `ensures`, `as?` | Fast **L0** algebraic proofs in microseconds + Fail-Closed **L1 Z3/cvc5** SMT with independently replayable `.smt2` proof certificates (`tenon verify-proofs`). Eliminates runtime bounds/overflow checks in MIR. |
| **2. Code-as-Verification (Zero TLA+ Drift)** | `impl StateMachine`, `@model_check`, `ghost`, `protocol state_machine` | Exhaustive **Shared-MIR** BFS safety + **Tarjan-SCC `WF`/`SF` temporal liveness**, paired non-vacuous negative controls (`baseline = ...`, `fault_traversed = true`), and contextual `ghost` fields checked for non-interference (`E0703`) and **erased to 0 bytes** in Cranelift & LLVM. |
| **3. Zero-GC Perceus Systems & Self-Hosting** | Perceus RC, `mutate`, `@fip`, `@no_heap_alloc`, `@arena`, `@repr(C)` | Deterministic zero-GC memory safety without lifetime syntax; compile-time in-place reuse (`@fip`); Cranelift JIT + LLVM AOT + Wasm32; **Stage-3 → Stage-4 bit-exact self-hosting compiler bootstrap (0% Rust)**. |
| **4. Verified Single-Source GPU & Multimodal AI** | `@kernel`, `@gpu_struct`, `@gpu_graph`, `GpuModule`, `SimdVec` | Static bounds & cross-thread write-disjointness proofs compiling one `.tn` kernel to **Metal (MSL), CUDA, Vulkan SPIR-V, WGSL, and AMD ROCm HIP**. |
| **5. Schema Evolution Lenses & Polyglot FFI** | `evolution`, `lock_lattice`, `@acquires`, `@export` | SMT-proved lossless bidirectional schema migrations + expand/contract SQL; static deadlock freedom; zero-copy Python N-D DLPack, C++17, Safe Rust, and ABI JSON bindings. |

---

## Proven on Real Multimodal AI & Industrial Protocols

### Unified 100% Pure-Tenon Metal AI Engine (`1,156.7 KiB` binary, `Perceus live_objects = 0`, zero Python/PyTorch/ONNX runtime)

Measured on Apple M4 Max (`apps/tenon-ai-bench/`), verified with staged parity against PyTorch MPS/CPU and Apple MLX:

| Workload | Model | Parity vs Reference | Cold Start | Warm Speed | Peak RSS | Highlight |
|---|---|---|---:|---:|---:|---|
| **Multimodal VLM** | `SmolVLM2-500M` (SigLIP + PixelShuffle + SmolLM2-360M) | **64/64 exact tokens (100%)**, cos `0.999998` | **556 ms** | **260 tok/s** (`39.5 ms` TTFT) | **103.4 MiB** | **14× lower RSS** than MLX, **32× lower** & **5.1× faster** than PyTorch MPS |
| **Speech Synthesis (TTS)** | `Kokoro-82M` (24 kHz WAV, Pure-Tenon G2P) | **100% duration match**, Mel cos `0.999981` | **286.5 ms** | **87.6× RT** (`70.8 ms`) | **485.9 MiB** | **4.0× faster** than PyTorch MPS; 0.04 ms G2P (zero espeak) |
| **Speech Recognition (ASR)** | `Whisper-Tiny` (Pure-Tenon WAV + STFT + Mel) | **28/28 & 91/91 exact tokens (0% WER)** | **~190 ms** | **123.4× RT** (`89.1 ms`) | **147.6 MiB** | 116 formally verified `@kernel` Metal shaders |

### Industrial Code-as-Verification (`examples/protocols/effect_budget_protocol.tn`)

- **1,846 distinct reachable states** — 1:1 exact state-space parity with TLC 2.19 across 2 concurrent workers, lease expiry, reservation TTL, and SIGKILL crash cutpoint between two-phase settlement & mark-settled.
- Proves all **7 safety invariants** + `leads_to = [(effect_started, terminal_and_settled)]` under mixed `WF` + `SF(FlushMarkSettled)` and catches all **3 negative controls** (`fault_traversed = true`), while erasing `ghost ever_settled Bool` completely from Cranelift JIT & LLVM AOT structs (`size_of == 128`, `0` ghost symbols in LLVM IR).

---

## Quick Example: Code-as-Verification + Erased `ghost` Field

```tenon
pub record Lease {
    owner Int
    epoch Int
    allow_reopen_bug Bool
    ghost ever_revoked Bool   // checked by E0703; erased to 0 bytes in JIT & AOT
}

pub pure fn revoked_never_reacquires(s Lease) Bool {
    !(s.ever_revoked && s.owner == 1)
}

@model_check(
    init = init_safe,
    events = lease_events,
    invariants = [revoked_never_reacquires],
    max_states = 128
)
pub pure fn verify_lease_safe() Bool { true }

@model_check(
    baseline = verify_lease_safe,
    init = init_buggy,
    events = lease_events,
    invariants = [revoked_never_reacquires],
    expect_violation = "revoked_never_reacquires",
    max_states = 128
)
pub pure fn verify_lease_reopen_bug_caught() Bool { true }
```

👉 **[Run this exact program live in the Pure-WASM Playground](https://cpunion.github.io/tenon-lang/playground/#preset=state-machine)**

---

## Installation

### Pre-Built Multi-Platform Releases (macOS ARM64/x64, Linux x64/ARM64, Windows x64)

```bash
# macOS & Linux (SHA-256 verified installer -> ~/.tenon/bin)
curl -fsSL https://raw.githubusercontent.com/cpunion/tenon-lang/main/packaging/install.sh | sh
```

```powershell
# Windows PowerShell (x86_64 MSVC, SHA-256 verified)
irm https://raw.githubusercontent.com/cpunion/tenon-lang/main/packaging/install.ps1 | iex
```

Also ready for **Homebrew** (`packaging/homebrew/tenon.rb`), **WinGet** (`packaging/winget/`), and **Linux `.deb`/`.rpm` + Gemfury (`fury.io`)** (`packaging/fury/`). See [docs/org-migration-and-release.md](docs/org-migration-and-release.md).

### GitHub Actions (`setup-tenon`)

```yaml
steps:
  - uses: actions/checkout@v4
  - uses: cpunion/tenon-lang/.github/actions/setup-tenon@main
    with:
      version: v0.1.0-alpha.1
      install-z3: "true"
  - run: tenon check src/main.tn
  - run: tenon test .
```

### Build from Source

Requires Rust 1.85+ (Edition 2024), `z3` (for L1 SMT proofs), and LLVM/Clang (for `tenon build` AOT):

```bash
git clone https://github.com/cpunion/tenon-lang.git
cd tenon-lang
cargo build --release --bin tenon

./target/release/tenon check examples/refinements/percent.tn
./target/release/tenon run examples/refinements/percent.tn
./target/release/tenon modelcheck examples/protocols/effect_budget_protocol.tn
./target/release/tenon build --opt O3 -o /tmp/percent examples/refinements/percent.tn
```

---

## Repository Map

| Directory | Contents |
|---|---|
| `crates/tenon-syntax` | Lexer, parser, AST, hygienic `quote` / `comptime`, derives, `LayoutEngine`, canonical formatter |
| `crates/tenon-mir` | Unified typed SSA/CFG MIR, static verifier, last-use move & FBIP reuse passes, reference evaluator |
| `crates/tenon-verify` | L0 algebraic verifier, L1 Z3/cvc5 SMT + proof certificates, `ghost` `E0703`, Shared-MIR BFS + Tarjan-SCC model checker, evolution lenses, GPU write-disjointness |
| `crates/tenon-codegen` | Cranelift JIT, LLVM AOT, Wasm32, 5-backend GPU shader codegen, C/Python/C++/Rust bindings |
| `crates/tenon-wasm-playground` | Zero-server `wasm32-unknown-unknown` compiler powering `site/playground/` |
| `crates/tenon-cli`, `tenon-rt`, `tenon-dist`, `tenon-llm` | Main CLI + LSP server, Perceus C runtime, distributed runtime, local LLM runner |
| `std/` | 21 Pure-Tenon stdlib namespaces (`core`, `collections`, `math`, `simd`, `gpu`, `nn`, `os`, `net`, `web`, `db`, `encoding`, `crypto`, `sync`, `ui`, `interop`, `testing`, ...) |
| `packages/` & `apps/` | Standalone ecosystem workspaces (`tenon-ai`, `tenon-web`, `tenon-desktop`, `tenon-game`) & industrial apps (`tenon-ai-bench`, `prism-tempo`, `tenon-forge`, `tenon-ai-studio`) |
| `site/` | Multi-page documentation website & Pure-WASM Playground deployed via GitHub Pages |
| `packaging/` & `.github/actions/setup-tenon` | Multi-platform release scripts, Homebrew, WinGet, Gemfury `.deb`/`.rpm`, and `setup-tenon` GitHub Action |
| `docs/` & `docs/adr/` | Deep architecture specifications and ADRs `0001`–`0008` |

---

## License

MIT — see [LICENSE](LICENSE).
