mod cli;
mod doctest;
mod lsp;

pub(crate) use cli::common::{extract_span_snippet, verify_program_cached};
#[cfg(test)]
pub(crate) use cli::common::format_rich_diagnostic_with_src;

use std::env;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }

    match args[1].as_str() {
        "check" => cli::check::cmd_check(&args[2..]),
        "run" => cli::run_test::cmd_run(&args[2..]),
        "test" => cli::run_test::cmd_test(&args[2..]),
        "evolve" => cli::check::cmd_evolve(&args[2..]),
        "modelcheck" => cli::check::cmd_modelcheck(&args[2..]),
        sub @ ("serve" | "authority" | "worker" | "cluster-demo" | "agent") => {
            delegate_companion_bin("taut-dist", Some(sub), &args[2..])
        }
        "build" => cli::build::cmd_build_aot(&args[2..]),
        "targets" => cli::build::cmd_targets(&args[2..]),
        "build-wasm" => cli::build::cmd_build_wasm(&args[2..]),
        "verify-proofs" => cli::check::cmd_verify_proofs(&args[2..]),
        "pkg" => cli::pkg::cmd_pkg(&args[2..]),
        "cache" => cli::pkg::cmd_cache(&args[2..]),
        "new" => cli::tools::cmd_new(&args[2..]),
        "doc" => cli::doc::cmd_doc(&args[2..]),
        "doctest" => doctest::cmd_doctest(&args[2..]),
        "bench" => cli::run_test::cmd_bench(&args[2..]),
        "llm" => delegate_companion_bin("taut-llm", None, &args[2..]),
        "fmt" => cli::tools::cmd_fmt(&args[2..]),
        "bindgen" => cli::bindgen::cmd_bindgen(&args[2..]),
        "lsp" => lsp::run_lsp_stdio(),
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "-V" | "--version" | "version" => {
            println!("taut {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown subcommand `{}`", other);
            print_usage();
            ExitCode::from(2)
        }
    }
}

/// Delegates non-compiler runtime subcommands (`llm` -> `taut-llm`, `serve/agent/...` -> `taut-dist`)
/// to their dedicated companion binaries so the core `taut` compiler stays fast, synchronous, and lean.
fn delegate_companion_bin(bin_name: &str, subcmd: Option<&str>, args: &[String]) -> ExitCode {
    let exe_name = if cfg!(windows) {
        format!("{}.exe", bin_name)
    } else {
        bin_name.to_string()
    };
    let resolved = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(&exe_name)))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(&exe_name));

    let mut cmd = Command::new(&resolved);
    if let Some(sub) = subcmd {
        cmd.arg(sub);
    }
    cmd.args(args);
    match cmd.status() {
        Ok(st) => match st.code() {
            Some(c) if c >= 0 => ExitCode::from(c as u8),
            _ => ExitCode::from(1),
        },
        Err(e) => {
            eprintln!(
                "error: companion tool `{}` not found ({}). Build it with `cargo build --release --bin {}`.",
                bin_name, e, bin_name
            );
            ExitCode::from(127)
        }
    }
}

fn print_usage() {
    println!(
        r#"taut — Verified Systems, Web & Distributed Application Language

USAGE:
  taut check <file.taut> [--json] [--profile-proofs] [--emit-proofs <dir>] [--emit-repro-test <out.taut>]
                                                  Run L0 + L1 (Z3) Fail-Closed verification & Protocol Solver
  taut verify-proofs <dir> [--solver z3|cvc5|auto]
                                                  Independently audit exported SMT-LIB2 proof certificates
  taut run <file.taut>                             Verify and execute `main()` via Cranelift native JIT
  taut test [file.taut|pkg_dir] [--filter <substr>] [-r|--recursive] [--no-leak-check]
                                                  Verify and run `test fn` tests with per-test Perceus zero-leak checks
  taut build <file.taut> -o <out> [--opt O0|O2|O3] [--target <name|triple|json>] [--lib static|shared|obj]
        [--sysroot <dir>] [--linker <ld>] [--checked-overflow] [--emit-header <h>] [--emit-llvm <ll>]
        [--export python|node|swift|java|kotlin|cpp|rust|zig|go|all] [--export-dir <dir>]
        [--emit-python <dir>] [--emit-napi <dir>] [--emit-cpp <hpp>] [--emit-jni <c>] [--emit-java <java>]
        [--emit-swift <sw>] [--emit-kotlin <kt>] [--emit-rust <rs>] [--emit-zig <zig>] [--emit-go <go>]
        [-g|--debug] [-l <lib>] [-L <dir>] [--c-src <c>]
                                                  Verify (Fail-Closed) & AOT-compile to native/cross/embedded/Wasm/polyglot libs
  taut targets                                   List built-in cross-compilation targets (OS/arch/mobile/Wasm/embedded MCUs)
  taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>]
                                                  Generate verified Taut FFI bindings via Clang AST JSON
  taut build-wasm <app.taut> [-o <out.wasm>]       Compile declarative .taut view/pacing to binary WebAssembly store
  taut evolve check <v1.taut> <v2.taut> [--lock <file>] [--emit-migration <sql>] [--json]
                                                  Verify schema evolution compatibility, ledger & Expand-Contract SQL
  taut modelcheck [file.taut] [--export-tla <dir>] [--export-quint <dir>] [--backend rust|tla|quint] [--replay <trace.jsonl>] [--json]
                                                  Run L2-b protocol safety/liveness model checker, TLA+/Quint export & trace replay
  taut pkg <init|lock|verify|tree|add|sync|publish|search> [dir]
                                                  Manage `taut.toml`, `taut.lock` SHA-256 ledger, git deps & local registry
  taut cache <dir|status|gc|clean> [--max-mb N] [--keep-versions K] [--max-age-days D]
                                                  Inspect or prune the shared global build/verify/SMT cache (auto async GC)
  taut new <name> [--template cli|lib|web|gpui|openui-web|tui|gpu]
                                                  Scaffold a new verified Taut project with tests & manifest
  taut doc <file_or_dir> [-o <dir>] [--format md|html|both]
                                                  Generate Markdown & HTML API reference from verified AST
  taut doctest <file_or_dir>... [--check-only] [--verbose]
                                                  Extract & verify (and run) Taut code blocks in Markdown & HTML docs
  taut bench <file.taut> [--iters <N>]             Compile with LLVM -O3 and run timed benchmark iterations
  taut llm <model.gguf> [--chat "..."|--serve 127.0.0.1:8080] [--max-vram-gb N] [--ctx 4096]
                                                  Run streaming GGUF LLM CLI or OpenAI `/v1/chat/completions` SSE server
  taut serve|authority|worker|cluster-demo|agent Distributed runtime, Fenced Authority/Worker & CLI Agent
  taut fmt <file-or-dir>... [--check]              Format Taut source files/dirs with canonical indentation
  taut lsp                                       Run Language Server Protocol (JSON-RPC 2.0 over stdio)"#
    );
}

