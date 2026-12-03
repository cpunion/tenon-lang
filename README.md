# Tenon

**Write ordinary systems code. Prove the invariants that matter — before runtime.**

[![CI](https://github.com/cpunion/tenon-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/cpunion/tenon-lang/actions/workflows/ci.yml)
[![Pre-Release](https://img.shields.io/github/v/release/cpunion/tenon-lang?include_prereleases&label=release&color=a9441d)](https://github.com/cpunion/tenon-lang/releases/tag/v0.1.0-alpha.1)
[![WASM Playground](https://img.shields.io/badge/playground-pure%20WASM-266037)](https://cpunion.github.io/tenon-lang/playground/)
[![License: MIT](https://img.shields.io/badge/license-MIT-50574a)](LICENSE)

Tenon is a compiled, zero-GC systems, GPU, and AI programming language. Everyday code looks clean and familiar with **no garbage collector, no lifetime annotations, and no proof ceremony**. When correctness matters, you add refinement types, executable state-machine model checking, erased `ghost` fields, or verified GPU kernels directly in the same file — checked and compiled from one shared IR.

**[Try in Browser (Pure WASM)](https://cpunion.github.io/tenon-lang/playground/)** · **[Guide](https://cpunion.github.io/tenon-lang/guide/)** · **[Spec](https://cpunion.github.io/tenon-lang/spec/)** · **[Cookbook](https://cpunion.github.io/tenon-lang/cookbook/)** · **[Stdlib](https://cpunion.github.io/tenon-lang/stdlib/)** · **[References](https://cpunion.github.io/tenon-lang/references/)**

---

## Tenon by Example

### 1. Everyday code: clean, value-semantic, zero boilerplate

You don't write proof annotations or borrow-checker lifetimes to get memory safety. Records and enums use value semantics backed by deterministic Perceus reference counting with automatic in-place reuse (`mutate`), and `match` is statically exhaustive.

```tenon
pub enum CartEvent {
    AddItem(Int)
    ApplyCoupon(Int)
    Close
}

pub record Cart {
    subtotal Int
    discount Int
    closed Bool
}

pub pure fn apply(cart Cart, ev CartEvent) Cart {
    if cart.closed { return cart }
    match ev {
        AddItem(price) => {
            var next = cart
            mutate next { next.subtotal = cart.subtotal + price }
            next
        }
        ApplyCoupon(off) => {
            var next = cart
            mutate next { next.discount = cart.discount + off }
            next
        }
        Close => {
            var next = cart
            mutate next { next.closed = true }
            next
        }
    }
}

pub fn main() Int {
    var c = Cart { subtotal = 0, discount = 0, closed = false }
    c = apply(c, AddItem(200))
    c = apply(c, ApplyCoupon(25))
    c = apply(c, Close)
    print_int(c.subtotal - c.discount) // prints 175, zero GC pauses, 0 leaks
}
```

[Run this in the browser Playground →](https://cpunion.github.io/tenon-lang/playground/#preset=ordinary-tenon)

---

### 2. Catch domain bugs in types — before runtime (`where`, `requires`, `ensures`)

Attach invariants directly to types and fields. Simple algebraic proofs finish in milliseconds in **L0** (no solver spawn); harder obligations escalate automatically to **Z3/cvc5** and eliminate runtime bounds checks in native code.

```tenon
pub type Percent = Int where 0 <= self && self <= 100

pub pure fn remaining(used Percent) Percent {
    100 - used
}

pub fn main() Int {
    let left = remaining(42)   // PASS: 2 L0-fast proofs, prints 58
    print_int(left)
    0
}
```

Change `42` to `120`, and `tenon check` refuses to compile:

```text
error[E0410]: argument `used` of `remaining` violates refinement type `Percent`
  --> percent.tn:8:26
   | 120 <= 100 is false
```

Fields can even depend on other fields in the same record:

```tenon
pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}

// Date { year = 2024, month = 2, day = 29 }  -> PASS (leap year, proved in L0)
// Date { year = 2023, month = 2, day = 29 }  -> REJECTED at compile time
```

[Try `Percent` in Playground →](https://cpunion.github.io/tenon-lang/playground/#preset=refinements) · [Try `Date` in Playground →](https://cpunion.github.io/tenon-lang/playground/#preset=date-record)

---

### 3. Code-as-Verification: model-check real code, erase `ghost` history

External TLA+ models easily drift from production code. In Tenon, `@model_check` exhaustively explores the **exact `impl StateMachine` MIR** that compiles to Cranelift and LLVM. History variables needed only for invariants are marked `ghost`: the compiler forbids production branches from reading them (`E0703`) and **erases them to 0 bytes** in native binaries.

```tenon
import "std/core/ops.tn"

pub enum LeaseEvent { Acquire, Revoke }
pub enum LeaseReject { Disabled }

pub record Lease {
    owner Int
    epoch Int
    ghost ever_revoked Bool   // proof-only: 0 bytes in Cranelift & LLVM binaries
}

impl StateMachine for Lease {
    type Event = LeaseEvent
    type Rejection = LeaseReject

    pub pure fn step(self, ev LeaseEvent) Result[Lease, LeaseReject] {
        match ev {
            Acquire => {
                if self.owner == 0 && self.epoch == 0 {
                    var next = self
                    mutate next {
                        next.owner = 1
                        next.epoch = 1
                    }
                    Ok(next)
                } else { Err(Disabled) }
            }
            Revoke => {
                if self.owner == 1 {
                    var next = self
                    mutate next {
                        next.owner = 0
                        next.ever_revoked = true
                    }
                    Ok(next)
                } else { Err(Disabled) }
            }
        }
    }
}

pub pure fn init_lease() Lease { Lease { owner = 0, epoch = 0, ever_revoked = false } }
pub pure fn lease_events(s Lease) List[LeaseEvent] { [Acquire, Revoke] }
pub pure fn revoked_never_reacquires(s Lease) Bool { !(s.ever_revoked && s.owner == 1) }

@model_check(init = init_lease, events = lease_events, invariants = [revoked_never_reacquires], max_states = 64)
pub pure fn verify_lease() Bool { true }
```

If production code ever branches on `s.ever_revoked` (e.g. `if s.ever_revoked { ... }`), `tenon check` rejects it with **`E0703`**. You can also verify temporal liveness (`leads_to` under Weak / Strong Fairness via Tarjan SCC) and attach paired negative controls (`baseline = ...`, `expect_violation = ...`) to prove invariants catch real faults.

[Model-check in browser Playground →](https://cpunion.github.io/tenon-lang/playground/#preset=state-machine) · [Trigger `E0703` →](https://cpunion.github.io/tenon-lang/playground/#preset=ghost-leak) · [WF vs SF Liveness →](https://cpunion.github.io/tenon-lang/playground/#preset=liveness-fairness)

---

### 4. Single-source GPU kernels & zero-allocation systems (`@kernel`, `@repr(C)`)

Write a GPU kernel once with static bounds and cross-thread write-disjointness checks, and emit **Metal, CUDA, Vulkan SPIR-V, WGSL, and ROCm HIP** from the same source:

```tenon
@kernel(grid_x = 8, grid_y = 1, grid_z = 1, group_x = 4, group_y = 1, group_z = 1)
pub fn saxpy(x List[Float32], y List[Float32], inout out List[Float32], alpha Float32) {
    let i = gpu_global_id_x()
    out[i] = alpha * x[i] + y[i]
}
```

For low-level CPU systems code, combine deterministic C-ABI structs with statically verified zero-allocation functions:

```tenon
@repr(C)
pub record PacketHeader { magic Int, length Int, checksum Int }

@no_heap_alloc
pub pure fn checksum_series(n Int where 0 <= self && self <= 1000) Int {
    var acc = 0
    var i = 1
    while i <= n { acc = acc + i * 31; i = i + 1 }
    acc
}
```

[Run Zero-GC example in Playground →](https://cpunion.github.io/tenon-lang/playground/#preset=zero-gc-systems)

---

## Capabilities

### Progressive Formal Verification (Pay Only for What You Prove)
- **Tier L0 + L1 Contracts**: Instant algebraic proofs (`L0Fast`) + Fail-Closed **Z3 / cvc5** SMT solving (`L1Smt`) with standalone `.smt2` proof certificate export & independent replay (`tenon verify-proofs`) and counterexample-to-test synthesis (`--emit-repro-test`).
- **Executable Model Checking**: Exhaustive Shared-MIR BFS safety, **Tarjan-SCC temporal liveness** (`leads_to`, `weak_fair`, `strong_fair`), non-vacuous negative controls (`fault_traversed = true`), contextual `ghost` fields (`E0703` non-interference + 0-byte runtime erasure), and unified `protocol state_machine` desugaring + TLA+ export. Verified 1:1 against TLC 2.19 on the 1,846-state industrial [`EffectBudgetProtocol`](examples/protocols/effect_budget_protocol.tn).
- **Concurrency & Schema Safety**: Static deadlock freedom via `lock_lattice` + `@acquires`; SMT-verified lossless bidirectional schema migrations (`evolution` lenses + expand/contract SQL).

### Zero-GC Systems, Compilers & Self-Hosting
- **Memory & Layout**: Deterministic Perceus RC with compile-time Functional-In-Place reuse (`@fip`), escape-analyzed stack promotion, `@no_heap_alloc`, `@arena`, `@repr(C)` / `@packed` / `bitfield` / `union`, and hardware `SimdVec[T, N]`.
- **Multiple Backends**: Fast **Cranelift JIT** (`tenon run`), optimizing **LLVM AOT** (`tenon build --opt O3`), **WebAssembly** (`tenon build-wasm`), plus a **Stage-3 → Stage-4 bit-exact self-hosting compiler bootstrap (0% Rust)**.
- **C-Class Performance (`benchmarks/README.md`)**: Geometric mean **1.00× C (`clang -O3`)** across 9 CPU/stdlib/concurrency workloads on Apple M4 Max with **33–51 KB** native binaries (9–14× smaller than Rust, 50–100× smaller than Go) and `live_objects = 0`.

![Tenon vs C, Rust, and Go CPU benchmark runtime and binary size comparison](site/charts/bench_cpu_languages.svg)

### Verified GPU & Pure-Tenon Multimodal AI
- **5 GPU Backends**: Single-source `@kernel` + `@gpu_struct` + `@gpu_graph` targeting Metal (MSL), CUDA, Vulkan SPIR-V, WebGPU (WGSL), and AMD ROCm (HIPRTC).
- **Real-World Proof Point (`apps/tenon-ai-bench/`)**: One **1.16 MiB** Pure-Tenon Metal native binary (`Perceus live_objects = 0`, zero Python/PyTorch/ONNX runtime) running LLM serving, Whisper ASR, Kokoro-82M TTS, and SmolVLM2-500M VLM on Apple M4 Max:

![Pure-Tenon Metal AI benchmarks across LLM serving, Whisper ASR, Kokoro TTS, and SmolVLM2 VLM](site/charts/bench_ai_multimodal.svg)

| Workload | Model | Parity vs Reference | Cold Start | Warm Speed | Peak RSS |
|---|---|---|---:|---:|---:|
| **LLM Serving (`B=16`)** | `Llama-3.2-1B-Q8` | 100% char-identical | 574 ms | **612.9 tok/s** *(1.47× llama.cpp)* | **315 MiB** *(5.5× lower than llama.cpp)* |
| **Multimodal VLM** | `SmolVLM2-500M` | **64/64 exact tokens (100%)**, cos `0.999998` | 556 ms | **260 tok/s** (`39.5 ms` TTFT) | **103.4 MiB** *(14× lower than MLX, 32× lower than PyTorch)* |
| **Speech Synthesis (TTS)** | `Kokoro-82M` (24 kHz) | **100% duration**, Mel cos `0.999981` | 286.5 ms | **87.6× RT** *(4.0× faster than PyTorch MPS)* | 485.9 MiB |
| **Speech Recognition (ASR)** | `Whisper-Tiny` | **28/28 & 91/91 exact tokens (0% WER)** | 275 ms | **102.4× RT** *(3.2× faster than whisper.cpp)* | 147.6 MiB |

### Standard Library, Tooling & Polyglot Interop
- **21 Pure-Tenon `std/` Namespaces**: `core`, `collections`, `text`, `math`, `simd`, `gpu`, `nn` (SafeTensors / GGUF / DLPack / autograd), `os`, `net` (HTTP/1.1, HTTP/2, WS, SSE, TLS), `web`, `db` (SQLite / PostgreSQL), `encoding` (JSON / TOML / CSV), `crypto`, `sync`, `ui` (GPU desktop UI & TUI), `regex`, `time`, `random`, `log`, `interop`, `testing`.
- **Polyglot Bindings & Tooling**: Export C headers, ABI JSON, zero-copy Python N-D DLPack, C++17, and Safe Rust (`tenon bindgen`); built-in LSP server (`tenon lsp`), canonical formatter (`tenon fmt`), and VS Code extension (`editors/vscode/`).

---

## Install & Use

### Option 1: Try Instantly in Your Browser (Zero Install)
Open the **[Pure-WASM Tenon Playground](https://cpunion.github.io/tenon-lang/playground/)** — compiles, checks, executes, and model-checks Tenon 100% client-side in WebAssembly.

### Option 2: Install Pre-Built Release (`v0.1.0-alpha.1`)

Pre-built binaries with `std/` included are published for **macOS (Apple Silicon & Intel)**, **Linux (x86_64 & ARM64, plus `.deb`/`.rpm`)**, and **Windows (x86_64 MSVC)**:

```bash
# macOS & Linux (SHA-256 verified -> ~/.tenon/bin)
curl -fsSL https://raw.githubusercontent.com/cpunion/tenon-lang/main/packaging/install.sh | sh
```

```powershell
# Windows PowerShell (x86_64 MSVC, SHA-256 verified)
irm https://raw.githubusercontent.com/cpunion/tenon-lang/main/packaging/install.ps1 | iex
```

Optional system tools for full L1 SMT solving and LLVM AOT builds:
- **macOS**: `brew install z3 llvm`
- **Ubuntu / Debian**: `sudo apt-get install -y z3 clang llvm`
- **Package managers**: `.deb` / `.rpm` packages, Homebrew `tenon.rb`, and WinGet manifests are attached to every [GitHub Release](https://github.com/cpunion/tenon-lang/releases/tag/v0.1.0-alpha.1) (setup details in [`docs/org-migration-and-release.md`](docs/org-migration-and-release.md)).

### First Commands

```bash
tenon --version                                             # Verify installation
tenon check examples/refinements/percent.tn                 # Static L0/L1 verification
tenon run examples/refinements/percent.tn                   # Cranelift JIT execution
tenon build --opt O3 -o percent examples/refinements/percent.tn  # Native LLVM AOT binary
tenon modelcheck examples/protocols/effect_budget_protocol.tn    # Shared-MIR BFS + liveness
tenon test std/testing/stdlib_phase1_test.tn                # Run tests with Perceus leak check
tenon fmt src/main.tn                                       # Format source
tenon lsp                                                   # Start Language Server over stdio
```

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

Requires Rust 1.85+ (Edition 2024), `z3`, and LLVM/Clang:

```bash
git clone https://github.com/cpunion/tenon-lang.git
cd tenon-lang
cargo build --release --bin tenon
./target/release/tenon check examples/refinements/percent.tn
```

---

## Documentation & Links

- **Website**: [Overview](https://cpunion.github.io/tenon-lang/) · [Getting Started Guide](https://cpunion.github.io/tenon-lang/guide/) · [Language Specification](https://cpunion.github.io/tenon-lang/spec/) · [Cookbook](https://cpunion.github.io/tenon-lang/cookbook/) · [Stdlib Reference](https://cpunion.github.io/tenon-lang/stdlib/) · [References (CLI / Errors / Attributes / ADRs)](https://cpunion.github.io/tenon-lang/references/)
- **Design & Architecture**: [`docs/`](docs/) & [`docs/adr/`](docs/adr/) (`ADR-0001`–`ADR-0008`)
- **Releases & Org Migration**: [`docs/org-migration-and-release.md`](docs/org-migration-and-release.md) · [`packaging/`](packaging/)

## License

MIT — see [LICENSE](LICENSE).
