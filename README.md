# Tenon

**A systems programming language with refinement types and compile-time verification.**

[Website](https://cpunion.github.io/tenon-lang/) · [Getting started](https://cpunion.github.io/tenon-lang/guide/) · [Examples](examples/) · [MIT License](LICENSE)

Tenon lets you express which values are valid and what a function promises to return. The compiler checks those properties before running or building a program. You can run the same source with the Cranelift JIT during development and compile it to a native executable with LLVM.

## A type that carries a constraint

```tenon
type Percent = Int where 0 <= self && self <= 100

pure fn remaining(used Percent) Percent {
    100 - used
}

pub fn main() Int {
    let _ = print_int(remaining(42))
    0
}
```

`Percent` describes an integer from 0 through 100. Tenon checks the input to `remaining` and proves that its return value is also a `Percent`. The program prints `58`. Change `42` to `120` and the checker reports `E0410` at the call site. The [complete example](examples/refinements/percent.tn) also includes a test of both boundaries.

## Build and run

The main CI builds run on Linux x86-64 and macOS on Apple Silicon. Start with the [stable Rust toolchain](https://rustup.rs/), Z3, and LLVM/Clang.

**Ubuntu**

```sh
sudo apt-get update
sudo apt-get install -y z3 clang llvm \
  libsqlite3-dev libssl-dev libcurl4-openssl-dev
```

**macOS with Homebrew**

```sh
brew install z3 llvm
llvm_bin="$(brew --prefix llvm)/bin"
export PATH="$llvm_bin:$PATH"
```

From a checkout of the repository:

```sh
git clone https://github.com/cpunion/tenon-lang.git
cd tenon-lang
cargo build --release --bin tenon

./target/release/tenon check examples/refinements/percent.tn
./target/release/tenon run examples/refinements/percent.tn
./target/release/tenon test examples/refinements/percent.tn
```

To build and run a native executable:

```sh
./target/release/tenon build examples/refinements/percent.tn -o /tmp/tenon-percent
/tmp/tenon-percent
```

## Explore the language

| What you want to do | Start here |
| --- | --- |
| Express invariants across fields and functions | [Calendar, parity, and transfer example](examples/refinements/date_and_odd.tn) |
| Organize and test a project | [Packages, imports, and compile-time evaluation](examples/modules_demo/) |
| Run a verified tensor graph | [Linear layer with ReLU](examples/gpu/linear_relu.tn) and the [GPU execution guide](docs/gpu-bounded-execution.md) |
| Explore protocol invariants across state transitions | [Fenced lease example](examples/protocols/fenced_lease.tn) |
| Use Tenon from your editor | [VS Code extension](editors/vscode/) and `tenon lsp` |

The CLI also provides `tenon fmt`, `tenon new`, and `tenon doc`. Run `tenon --help` for the complete command list.

## Project status

Tenon is under active development. The examples above run from source. Check the GPU execution guide for the supported graph shapes, backend policies, and device-specific results. The verifier checks the properties expressed in the program and reports obligations it cannot prove.

- [Verification design](docs/03-formal-verification-engine.md) and [type system notes](docs/02-type-system-and-refinements.md)
- [Standard library](std/) and [architecture decisions](docs/adr/)
- [Language design review: hygienic quote, generic refinements and transition coverage](docs/adr/0004-quote-refinements-and-state-machines.md)
- [Numerical computing, neural networks and cross-platform execution (design draft, 中文)](docs/numerics-and-ml-portability.md)
- [Benchmark commands and reports](benchmarks/)
- [Historical project overview](https://github.com/cpunion/tenon-lang/blob/62f6de461c13ed27adf5409c4a36d72b9e3a491c/README.md), including the original design notes and validation record

## Contributing

Run `cargo test --workspace` before opening a pull request. For compiler changes, include a small `.tn` program that demonstrates the behavior and the command used to check it. [Open an issue](https://github.com/cpunion/tenon-lang/issues/new) for bugs or language design discussions.
