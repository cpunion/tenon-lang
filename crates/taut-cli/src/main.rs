mod doctest;
mod lsp;

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use taut_codegen::JitProgram;
use taut_evolve::{append_evolution_lock, check_evolution, emit_expand_contract_sql};
use taut_syntax::{Item, discover_test_packages, load_program_for_test, load_program_with_imports};
use taut_verify::{
    ProofTier, check_program, check_program_cached_on_disk,
    check_program_protocols, check_program_protocols_cached_on_disk, export_program_tla_specs,
    export_tla_specs, run_all_protocol_checks,
};

fn disk_cache_enabled() -> bool {
    env::var("TAUT_NO_CACHE").as_deref() != Ok("1")
        && env::var("TAUT_NO_DISK_CACHE").as_deref() != Ok("1")
}

pub(crate) fn verify_program_cached(prog: &taut_syntax::Program) -> (taut_verify::CheckReport, bool) {
    if disk_cache_enabled() {
        check_program_cached_on_disk(prog, Path::new(".taut-cache"))
    } else {
        (check_program(prog), false)
    }
}

fn modelcheck_program_cached(
    prog: &taut_syntax::Program,
    no_cache: bool,
) -> (taut_verify::ModelCheckSuiteReport, bool) {
    if !no_cache && disk_cache_enabled() {
        check_program_protocols_cached_on_disk(prog, Path::new(".taut-cache"))
    } else {
        (check_program_protocols(prog), false)
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }

    match args[1].as_str() {
        "check" => cmd_check(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "test" => cmd_test(&args[2..]),
        "evolve" => cmd_evolve(&args[2..]),
        "modelcheck" => cmd_modelcheck(&args[2..]),
        sub @ ("serve" | "authority" | "worker" | "cluster-demo" | "agent") => {
            delegate_companion_bin("taut-dist", Some(sub), &args[2..])
        }
        "build" => cmd_build_aot(&args[2..]),
        "targets" => cmd_targets(&args[2..]),
        "build-wasm" => cmd_build_wasm(&args[2..]),
        "verify-proofs" => cmd_verify_proofs(&args[2..]),
        "pkg" => cmd_pkg(&args[2..]),
        "cache" => cmd_cache(&args[2..]),
        "new" => cmd_new(&args[2..]),
        "doc" => cmd_doc(&args[2..]),
        "doctest" => doctest::cmd_doctest(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "llm" => delegate_companion_bin("taut-llm", None, &args[2..]),
        "fmt" => cmd_fmt(&args[2..]),
        "bindgen" => cmd_bindgen(&args[2..]),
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
  taut modelcheck [file.taut] [--export-tla <dir>] [--replay <trace.jsonl>] [--json]
                                                  Run L2-b protocol safety/liveness model checker & trace replay
  taut pkg <init|lock|verify|tree|add|sync|publish|search> [dir]
                                                  Manage `taut.toml`, `taut.lock` SHA-256 ledger, git deps & local registry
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

fn load_and_parse(path: &str) -> Result<taut_syntax::Program, String> {
    load_program_with_imports(Path::new(path))
}

fn is_verification_diag_code(code: &str) -> bool {
    code.starts_with("V10")
        || matches!(
            code,
            "E0410" | "E0411" | "E0412" | "E0413" | "E0420" | "E0421" | "E0430" | "E0440" | "E0441" | "E0442" | "E0443"
        )
}

pub(crate) fn extract_span_snippet(src: &str, span: taut_syntax::Span) -> Option<String> {
    if span.end <= span.start || span.end > src.len() {
        return None;
    }
    if !src.is_char_boundary(span.start) || !src.is_char_boundary(span.end) {
        return None;
    }
    let raw = src[span.start..span.end].trim();
    if raw.is_empty() {
        return None;
    }
    // Collapse multiline whitespace to a single readable condition line (capped at 140 Unicode chars)
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.is_empty() {
        None
    } else if compact.chars().count() > 140 {
        let prefix: String = compact.chars().take(137).collect();
        Some(format!("{}...", prefix))
    } else {
        Some(compact)
    }
}

fn format_rich_diagnostic(file: &str, prog: &taut_syntax::Program, d: &taut_verify::Diagnostic) -> String {
    format_rich_diagnostic_with_src(file, prog, d, None)
}

pub(crate) fn format_rich_diagnostic_with_src(
    file: &str,
    prog: &taut_syntax::Program,
    d: &taut_verify::Diagnostic,
    src_override: Option<&str>,
) -> String {
    let mut out = String::new();
    let diag_file = prog
        .source_files
        .get(d.span.file_id as usize)
        .map(|s| s.as_str())
        .unwrap_or(file);
    out.push_str(&format!(
        "error[{}]: {}\n  --> {}:{}:{}\n",
        d.code, d.message, diag_file, d.span.line, d.span.col
    ));
    let owned_src;
    let src_opt: Option<&str> = if let Some(s) = src_override {
        Some(s)
    } else if d.span.line > 0 {
        owned_src = fs::read_to_string(diag_file).ok();
        owned_src.as_deref()
    } else {
        None
    };
    let mut condition_snippet: Option<String> = None;
    if d.span.line > 0 {
        if let Some(src) = src_opt {
            if is_verification_diag_code(&d.code) {
                condition_snippet = extract_span_snippet(src, d.span);
            }
            if let Some(src_line) = src.lines().nth(d.span.line - 1) {
                let lno = format!("{}", d.span.line);
                let pad = " ".repeat(lno.len());
                let col_off = d.span.col.saturating_sub(1);
                let max_line_w = src_line.len().saturating_sub(col_off).clamp(1, 100);
                let width = d.span.end.saturating_sub(d.span.start).clamp(1, max_line_w);
                out.push_str(&format!("  {} |\n", pad));
                out.push_str(&format!("  {} | {}\n", lno, src_line));
                out.push_str(&format!("  {} | {}{}\n", pad, " ".repeat(col_off), "^".repeat(width)));
            }
        }
    }
    if let Some(cond) = condition_snippet {
        out.push_str(&format!("  = condition: {}\n", cond));
    }
    for n in &d.notes {
        if let Some(v) = n.strip_prefix("verdict: ") {
            out.push_str(&format!("  = verdict: {}\n", v));
        } else {
            out.push_str(&format!("  = note: {}\n", n));
        }
    }
    if !d.counterexample.is_empty() {
        let pairs: Vec<String> = d
            .counterexample
            .iter()
            .map(|(k, v)| format!("{} = {}", k, v))
            .collect();
        out.push_str(&format!("  = counterexample: {}\n", pairs.join(", ")));
    }
    out
}

fn emit_sarif_report(file: &str, prog: &taut_syntax::Program, report: &taut_verify::CheckReport) -> String {
    let results: Vec<serde_json::Value> = report
        .diagnostics
        .iter()
        .map(|d| {
            let diag_file = prog
                .source_files
                .get(d.span.file_id as usize)
                .map(|s| s.as_str())
                .unwrap_or(file);
            let mut msg = d.message.clone();
            if !d.counterexample.is_empty() {
                let pairs: Vec<String> = d
                    .counterexample
                    .iter()
                    .map(|(k, v)| format!("{}={}", k, v))
                    .collect();
                msg.push_str(&format!(" (counterexample: {})", pairs.join(", ")));
            }
            serde_json::json!({
                "ruleId": d.code,
                "level": "error",
                "message": { "text": msg },
                "locations": [{
                    "physicalLocation": {
                        "artifactLocation": { "uri": diag_file },
                        "region": {
                            "startLine": d.span.line.max(1),
                            "startColumn": d.span.col.max(1)
                        }
                    }
                }]
            })
        })
        .collect();
    let doc = serde_json::json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "taut",
                    "version": "1.0.0",
                    "informationUri": "https://github.com/taut-lang/taut"
                }
            },
            "results": results
        }]
    });
    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".into())
}

fn cmd_check(args: &[String]) -> ExitCode {
    let mut file_opt: Option<&str> = None;
    let mut emit_proofs: Option<PathBuf> = None;
    let mut emit_repro_test: Option<PathBuf> = None;
    let mut format = "text".to_string();
    let as_json = args.iter().any(|a| a == "--json");
    let profile_proofs = args.iter().any(|a| a == "--profile-proofs");
    let workspace_mode = args.iter().any(|a| a == "--workspace");
    let mir_verify_mode = args.iter().any(|a| a == "--mir-verify")
        || std::env::var("TAUT_MIR_VERIFY").as_deref() == Ok("1");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--emit-proofs" if i + 1 < args.len() => {
                emit_proofs = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-repro-test" if i + 1 < args.len() => {
                emit_repro_test = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--format" if i + 1 < args.len() => {
                format = args[i + 1].clone();
                i += 2;
            }
            "--json" | "--profile-proofs" | "--workspace" | "--mir-verify" => i += 1,
            s if !s.starts_with('-') && file_opt.is_none() => {
                file_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    if workspace_mode {
        let start = Path::new(file_opt.unwrap_or("."));
        let members = match taut_syntax::resolve_workspace_member_dirs(start) {
            Ok(ms) => ms,
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(1);
            }
        };
        let mut all_ok = true;
        let forwarded: Vec<String> = args
            .iter()
            .filter(|a| a.as_str() != "--workspace" && Some(a.as_str()) != file_opt)
            .cloned()
            .collect();
        for m in &members {
            let mut m_args = vec![m.to_string_lossy().to_string()];
            m_args.extend(forwarded.iter().cloned());
            if cmd_check(&m_args) != ExitCode::SUCCESS {
                all_ok = false;
            }
        }
        return if all_ok { ExitCode::SUCCESS } else { ExitCode::from(1) };
    }
    let Some(file) = file_opt else {
        eprintln!("usage: taut check <file.taut|pkg_dir|--workspace> [--json] [--profile-proofs] [--format text|json|sarif] [--emit-proofs <dir>] [--emit-repro-test <out.taut>]");
        return ExitCode::from(2);
    };

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };

    let use_disk_cache = !mir_verify_mode
        && emit_proofs.is_none()
        && emit_repro_test.is_none()
        && disk_cache_enabled();
    if emit_proofs.is_some() {
        taut_verify::begin_proof_recording();
    }
    let t_start = std::time::Instant::now();
    let mut mir_summary: Option<taut_verify::HybridVerifySummary> = None;
    let (report, disk_cache_hit) = if mir_verify_mode {
        let (rep, msum) = taut_verify::verify_program_hybrid(&prog);
        mir_summary = Some(msum);
        (rep, false)
    } else if use_disk_cache {
        taut_verify::check_program_cached_on_disk(&prog, Path::new(".taut-cache"))
    } else {
        (check_program(&prog), false)
    };
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(pdir) = emit_proofs {
        let certs = taut_verify::end_proof_recording();
        match taut_verify::export_proof_certificates(&pdir, &certs) {
            Ok(n) => println!(
                "Exported {} independent SMT-LIB2 proof certificate(s) -> `{}`",
                n,
                pdir.display()
            ),
            Err(e) => eprintln!("warning: failed to export proof certificates: {}", e),
        }
    }
    if let Some(rpath) = emit_repro_test {
        let repro = taut_verify::emit_repro_test_from_diagnostics(file, Some(&prog), &report.diagnostics);
        if let Err(e) = fs::write(&rpath, repro) {
            eprintln!("warning: failed to write repro test `{}`: {}", rpath.display(), e);
        } else {
            println!("Emitted counterexample regression test -> `{}`", rpath.display());
        }
    }
    if format == "sarif" {
        println!("{}", emit_sarif_report(file, &prog, &report));
        return if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }
    if as_json || format == "json" {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    let l0_count = report
        .proofs
        .iter()
        .filter(|p| p.tier == ProofTier::L0Fast)
        .count();
    let l1_count = report
        .proofs
        .iter()
        .filter(|p| p.tier == ProofTier::L1Smt)
        .count();

    if report.ok {
        let mir_suffix = match &mir_summary {
            Some(ms) => format!(
                ", mir_cfg={} proved/{} ast_fallback",
                ms.mir_proved, ms.mir_unsupported_fallback
            ),
            None => String::new(),
        };
        println!(
            "PASS  {}  (proofs: {} L0-fast, {} L1-Z3, {:.1}ms, cache={}{})",
            file,
            l0_count,
            l1_count,
            elapsed_ms,
            if disk_cache_hit { "HIT" } else { "MISS" },
            mir_suffix
        );
        for item in &prog.items {
            if let Item::Fn(f) = item {
                if f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                    if !report.proofs.iter().any(|p| p.span == f.span && p.obligation.starts_with("E0843 disjoint-write")) {
                        println!("  E0843 write-disjoint unproved for {} (no bounded dispatch proof)", f.name);
                    }
                }
            }
        }
        if profile_proofs {
            println!("=== Proof Profile (Top Functions by Verification Load) ===");
            println!(
                "  {:<30} {:>6} {:>6} {:>7} {:>7}  {}",
                "Function", "L0", "L1-Z3", "Bounds", "NoOv", "Inferred Summary"
            );
            let mut rows: Vec<(String, usize, usize, usize, usize, String)> = Vec::new();
            for item in &prog.items {
                if let Item::Fn(f) = item {
                    let s = f.span.start;
                    let e = f.body.span.end.max(f.span.end);
                    let fid = f.span.file_id;
                    let mut fl0 = 0usize;
                    let mut fl1 = 0usize;
                    for p in &report.proofs {
                        if p.span.file_id == fid && p.span.start >= s && p.span.start <= e {
                            match p.tier {
                                ProofTier::L0Fast => fl0 += 1,
                                ProofTier::L1Smt => fl1 += 1,
                            }
                        }
                    }
                    let fb = report.mir.proved_safe_indices.iter().filter(|&&o| o >= s && o <= e).count();
                    let fo = report.mir.proved_no_overflow.iter().filter(|&&o| o >= s && o <= e).count();
                    let inf = report
                        .mir
                        .fn_summaries
                        .get(&f.name)
                        .and_then(|sm| sm.inferred_ret_interval)
                        .map(|(lo, hi)| format!("[{}..={}]", lo, hi))
                        .unwrap_or_else(|| "-".into());
                    if fl0 + fl1 + fb + fo > 0 || inf != "-" {
                        rows.push((f.name.clone(), fl0, fl1, fb, fo, inf));
                    }
                }
            }
            rows.sort_by(|a, b| (b.2, b.1 + b.2).cmp(&(a.2, a.1 + a.2)));
            for (nm, fl0, fl1, fb, fo, inf) in rows.into_iter().take(20) {
                println!("  {:<30} {:>6} {:>6} {:>7} {:>7}  {}", nm, fl0, fl1, fb, fo, inf);
            }
            if !report.mir.gpu_graphs.is_empty() {
                println!("=== Verified @gpu.graph Plans ===");
                for g in &report.mir.gpu_graphs {
                    println!(
                        "  {}: {} pass(es), {} fused, {} barrier(s), {} VRAM slot(s)",
                        g.fn_name,
                        g.nodes.len(),
                        g.fusions.len(),
                        g.barriers,
                        g.vram_slots_used
                    );
                }
            }
        } else {
            for p in &report.proofs {
                println!("  [OK:{:?}] {} (line {})", p.tier, p.obligation, p.span.line);
            }
        }
    } else {
        println!(
            "FAIL  {}  ({} diagnostic(s); {} L0, {} L1 proved)",
            file,
            report.diagnostics.len(),
            l0_count,
            l1_count
        );
        for d in &report.diagnostics {
            eprint!("{}", format_rich_diagnostic(file, &prog, d));
        }
    }

    if let Some(m) = &report.manifest {
        println!("Derived DistributedAppManifest (Universal SyncKernel):");
        println!("  partitioned entities: {:?}", m.partitioned_entities);
        for s in &m.streams {
            println!(
                "  stream `{}`: durability={}, db_writes={}, slow_consumer={}",
                s.name, s.durability, s.db_writes_per_delta, s.slow_consumer_policy
            );
        }
        for v in &m.views {
            println!(
                "  view `{}` ({}): archetype={:?}, max_items={}, max_payload={}B, max_frame={}B, bounded_reset={}, anti_join={}",
                v.name,
                v.sync_id,
                v.archetype,
                v.max_items,
                v.max_payload_bytes,
                v.max_frame_bytes,
                v.bounded_reset,
                v.uses_anti_join_overlay
            );
        }
        for sub in &m.subscribers {
            let coalesce = sub
                .coalesce_ms
                .map(|v| format!("{}ms", v))
                .unwrap_or_else(|| "-".into());
            let throttle = sub
                .throttle_ms
                .map(|v| format!("{}ms", v))
                .unwrap_or_else(|| "-".into());
            let split = sub
                .split_bytes
                .map(|v| format!("{}B", v))
                .unwrap_or_else(|| "-".into());
            println!(
                "  subscriber `{}` [{} -> {}]: coalesce={}, throttle={}, split={}, dead_stream_eliminated={}",
                sub.name,
                sub.kind,
                sub.bound_view,
                coalesce,
                throttle,
                split,
                sub.dead_stream_eliminated
            );
        }
    }

    if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_run(args: &[String]) -> ExitCode {
    let Some(file) = args.first() else {
        eprintln!("usage: taut run <file.taut>");
        return ExitCode::from(2);
    };
    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    // Fail-Closed: verify BEFORE compiling/executing native machine code!
    let (report, _cache_hit) = verify_program_cached(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`; refusing to execute.", file);
        for d in &report.diagnostics {
            eprintln!("  error[{}] line {}: {}", d.code, d.span.line, d.message);
            for n in &d.notes {
                eprintln!("    note: {}", n);
            }
        }
        return ExitCode::from(1);
    }

    taut_codegen::perceus::reset_stats();
    let jit = match JitProgram::compile(&prog) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("codegen error: {}", e);
            return ExitCode::from(1);
        }
    };
    println!(
        "Verified ({} proofs) & JIT-compiled {} function(s) (derived parsers: {:?}) -> executing main()...",
        report.proofs.len(),
        jit.compiled_fns.len(),
        jit.derived_parsers
    );
    taut_codegen::perceus::set_abort_on_host_error(true);
    let call_res = jit.call_0("main");
    taut_codegen::perceus::set_abort_on_host_error(false);
    match call_res {
        Ok(val) => {
            let st = taut_codegen::perceus::snapshot_stats();
            println!("main() => {}", val);
            if st.total_allocs > 0 || st.async_polls > 0 {
                println!(
                    "Perceus/Async stats: allocs={}, unique_reuse_hits={}, cow_clones={}, live_objects={}, async_polls={}, async_suspends={}",
                    st.total_allocs,
                    st.reuse_hits,
                    st.cow_clones,
                    st.live_objects,
                    st.async_polls,
                    st.async_suspends
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("runtime error: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_test(args: &[String]) -> ExitCode {
    let mut target: Option<String> = None;
    let mut filter = String::new();
    let mut recursive = false;
    let mut workspace_mode = false;
    let mut check_leaks = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-r" | "--recursive" => {
                recursive = true;
                i += 1;
            }
            "--workspace" => {
                workspace_mode = true;
                i += 1;
            }
            "--filter" | "-f" => {
                if i + 1 < args.len() {
                    filter = args[i + 1].clone();
                    i += 2;
                } else {
                    eprintln!("error: `--filter` requires a pattern argument");
                    return ExitCode::from(2);
                }
            }
            "--no-leak-check" => {
                check_leaks = false;
                i += 1;
            }
            s if s.starts_with("--filter=") => {
                filter = s["--filter=".len()..].to_string();
                i += 1;
            }
            "./..." => {
                recursive = true;
                target = Some(".".into());
                i += 1;
            }
            other if !other.starts_with('-') => {
                if let Some(prefix) = other.strip_suffix("/...") {
                    recursive = true;
                    target = Some(if prefix.is_empty() { ".".into() } else { prefix.into() });
                } else {
                    target = Some(other.to_string());
                }
                i += 1;
            }
            other => {
                eprintln!("unknown option `{}` for `taut test`", other);
                eprintln!("usage: taut test [file.taut|pkg_dir] [--workspace] [--filter <substr>] [-r|--recursive]");
                return ExitCode::from(2);
            }
        }
    }

    let root_str = target.unwrap_or_else(|| ".".to_string());
    let root_path = Path::new(&root_str);
    let packages: Vec<PathBuf> = if workspace_mode {
        match taut_syntax::resolve_workspace_member_dirs(root_path) {
            Ok(ps) if !ps.is_empty() => ps,
            Ok(_) => {
                eprintln!("No workspace members found under `{}`.", root_str);
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(1);
            }
        }
    } else if recursive {
        match discover_test_packages(root_path) {
            Ok(ps) if !ps.is_empty() => ps,
            Ok(_) => {
                eprintln!("No Taut packages found under `{}`.", root_str);
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(1);
            }
        }
    } else {
        vec![root_path.to_path_buf()]
    };

    let mut total_passed = 0usize;
    let mut total_failed = 0usize;
    let mut total_filtered = 0usize;

    for pkg in &packages {
        let prog = match load_program_for_test(pkg) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("FAIL `{}`: {}", pkg.display(), e);
                total_failed += 1;
                continue;
            }
        };
        let (report, _cache_hit) = verify_program_cached(&prog);
        if !report.ok {
            eprintln!("FAIL-CLOSED: verification failed for `{}`.", pkg.display());
            for d in &report.diagnostics {
                let fname = prog
                    .source_files
                    .get(d.span.file_id as usize)
                    .map(|s| s.as_str())
                    .unwrap_or("<input>");
                eprintln!(
                    "  error[{}] {}:{}:{}: {}",
                    d.code, fname, d.span.line, d.span.col, d.message
                );
            }
            total_failed += 1;
            continue;
        }

        let all_tests: Vec<String> = prog
            .items
            .iter()
            .filter_map(|it| match it {
                Item::Fn(f) if f.is_test => Some(f.name.clone()),
                _ => None,
            })
            .collect();
        if all_tests.is_empty() {
            if !recursive {
                println!("No `test fn` items found in `{}`.", pkg.display());
            }
            continue;
        }

        let selected: Vec<String> = all_tests
            .iter()
            .filter(|n| filter.is_empty() || n.contains(&filter))
            .cloned()
            .collect();
        total_filtered += all_tests.len() - selected.len();
        if selected.is_empty() {
            continue;
        }

        let jit = match JitProgram::compile(&prog) {
            Ok(j) => j,
            Err(e) => {
                eprintln!("FAIL `{}` codegen error: {}", pkg.display(), e);
                total_failed += selected.len();
                continue;
            }
        };

        println!(
            "running {} test(s) in `{}` ({} proofs verified)",
            selected.len(),
            pkg.display(),
            report.proofs.len()
        );
        for name in &selected {
            let t0 = std::time::Instant::now();
            taut_codegen::perceus::reset_stats();
            match jit.call_0(name) {
                Ok(_) => {
                    let elapsed = t0.elapsed();
                    let st = taut_codegen::perceus::snapshot_stats();
                    if check_leaks && st.live_objects != 0 {
                        eprintln!(
                            "  test {} ... FAILED (Perceus memory leak: live_objects={})",
                            name, st.live_objects
                        );
                        total_failed += 1;
                    } else {
                        println!(
                            "  test {} ... ok ({:.2}ms, allocs={}, live=0)",
                            name,
                            elapsed.as_secs_f64() * 1000.0,
                            st.total_allocs
                        );
                        total_passed += 1;
                    }
                }
                Err(e) => {
                    eprintln!("  test {} ... FAILED ({})", name, e);
                    total_failed += 1;
                }
            }
        }
    }

    println!(
        "\ntest result: {}. {} passed; {} failed; {} filtered out",
        if total_failed == 0 { "ok" } else { "FAILED" },
        total_passed,
        total_failed,
        total_filtered
    );
    if total_failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_evolve(args: &[String]) -> ExitCode {
    if args.len() < 3 || args[0] != "check" {
        eprintln!("usage: taut evolve check <v1.taut> <v2.taut> [--json] [--lock <evolution.lock>] [--emit-migration <out.sql>]");
        return ExitCode::from(2);
    }
    let v1_path = &args[1];
    let v2_path = &args[2];
    let as_json = args.iter().any(|a| a == "--json");
    let lock_path = args
        .windows(2)
        .find(|w| w[0] == "--lock")
        .map(|w| PathBuf::from(&w[1]));
    let migration_path = args
        .windows(2)
        .find(|w| w[0] == "--emit-migration")
        .map(|w| PathBuf::from(&w[1]));

    let v1 = match load_and_parse(v1_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let v2 = match load_and_parse(v2_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };

    let rep = check_evolution(&v1, &v2);
    if let Some(lp) = &lock_path {
        match append_evolution_lock(lp, &rep, v1_path, v2_path) {
            Ok(ent) => println!(
                "Appended evolution receipt #{} ({}…) -> `{}`",
                ent.seq,
                &ent.entry_sha256[..12],
                lp.display()
            ),
            Err(e) => eprintln!("warning: failed to update evolution lock: {}", e),
        }
    }
    if let Some(mp) = &migration_path {
        let sql = emit_expand_contract_sql(&v1, &v2, &rep);
        if let Some(parent) = mp.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(mp, sql) {
            eprintln!("failed to write `{}`: {}", mp.display(), e);
            return ExitCode::from(1);
        }
        println!("Emitted verified Expand-Contract SQL migration -> `{}`", mp.display());
    }
    if as_json {
        println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        return if rep.safe_to_release {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    println!("Evolution Compatibility Check: {} -> {}", v1_path, v2_path);
    println!("  v1 receipt sha256: {}", &rep.v1_receipt_sha256[..16]);
    println!("  v2 receipt sha256: {}", &rep.v2_receipt_sha256[..16]);
    for ent in &rep.entities {
        println!(
            "  entity `{}` ({}): verdict={:?} upgrade_safe={} downgrade_safe={}",
            ent.entity_id, ent.record_name, ent.verdict, ent.upgrade_safe, ent.downgrade_safe
        );
        if !ent.counterexample.is_empty() {
            println!("    Z3 counterexample: {:?}", ent.counterexample);
        }
        if let Some(delta) = &ent.residual_domain {
            println!("    residual domain Δ: {}", delta);
        }
        for n in &ent.notes {
            println!("    note: {}", n);
        }
        if let Some(lens) = &ent.lens_verified {
            let reup_suffix = match lens.reup_proved {
                Some(b) => format!(" reup={}", b),
                None => String::new(),
            };
            println!(
                "    evolution lens {} ({} <-> {}): totality={} roundtrip={}{} retained={:?}",
                lens.entity,
                lens.from_ver,
                lens.to_ver,
                lens.totality_proved,
                lens.roundtrip_proved,
                reup_suffix,
                lens.retained_fields
            );
            if !lens.counterexample.is_empty() {
                println!("      counterexample: {:?}", lens.counterexample);
            }
            for d in &lens.details {
                println!("      * {}", d);
            }
        }
    }
    for cap in &rep.capability_checks {
        println!(
            "  capability `{}`: required={:?} supported={:?} compatible={}",
            cap.operation, cap.required, cap.supported, cap.compatible
        );
    }

    if rep.safe_to_release {
        println!("VERDICT: SAFE TO RELEASE");
        ExitCode::SUCCESS
    } else {
        println!("VERDICT: BLOCKED (breaking schema evolution without verified lens)");
        ExitCode::from(1)
    }
}

fn cmd_modelcheck(args: &[String]) -> ExitCode {
    let as_json = args.iter().any(|a| a == "--json");
    let no_cache = args.iter().any(|a| a == "--no-cache");
    let export_dir = args
        .windows(2)
        .find(|w| w[0] == "--export-tla")
        .map(|w| w[1].as_str());
    let replay_trace = args
        .windows(2)
        .find(|w| w[0] == "--replay")
        .map(|w| w[1].as_str());
    if let Some(tpath) = replay_trace {
        return match taut_verify::replay_trace_jsonl_file(Path::new(tpath)) {
            Ok(tr) => {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&tr).unwrap());
                } else {
                    println!(
                        "Taut Trace Refinement Replay (`{}`): {} ({} event(s) checked)",
                        tpath,
                        if tr.ok { "PASS" } else { "FAIL" },
                        tr.events_checked
                    );
                    for v in &tr.violations {
                        println!("  violation: {}", v);
                    }
                }
                if tr.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
            }
            Err(e) => {
                eprintln!("error: {}", e);
                ExitCode::from(1)
            }
        };
    }
    // Optional `.taut` file argument (skipping flag values like `--export-tla <dir>`)
    let mut file_arg: Option<&str> = None;
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "--export-tla" || a == "--replay" {
            skip_next = true;
            continue;
        }
        if !a.starts_with('-') {
            file_arg = Some(a.as_str());
            break;
        }
    }

    let (report, exported, mc_cache_hit) = if let Some(path) = file_arg {
        let prog = match load_and_parse(path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(1);
            }
        };
        let (rep, hit) = modelcheck_program_cached(&prog, no_cache);
        let exp = if let Some(dir) = export_dir {
            match export_program_tla_specs(&prog, Path::new(dir)) {
                Ok(files) => files,
                Err(e) => {
                    eprintln!("failed to export TLA+ specs: {}", e);
                    return ExitCode::from(1);
                }
            }
        } else {
            Vec::new()
        };
        (rep, exp, hit)
    } else {
        let rep = run_all_protocol_checks();
        let exp = if let Some(dir) = export_dir {
            match export_tla_specs(Path::new(dir)) {
                Ok(files) => files,
                Err(e) => {
                    eprintln!("failed to export TLA+ specs: {}", e);
                    return ExitCode::from(1);
                }
            }
        } else {
            Vec::new()
        };
        (rep, exp, false)
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }

    println!(
        "Taut L2-b Protocol Model Checker ({}{}):",
        file_arg.unwrap_or("built-in core protocols"),
        if mc_cache_hit { ", cache=HIT" } else { "" }
    );
    for c in &report.cases {
        let status = if c.passed { "PASS" } else { "FAIL" };
        let kind = match (c.expect_violation, c.fault_traversed) {
            (true, Some(true)) => "negative-control, fault-traversed",
            (true, Some(false)) => "negative-control, fault-not-traversed",
            (true, None) => "expected-counterexample",
            (false, _) => "safety-proof",
        };
        println!(
            "  [{} | {}] {} :: {} ({}) — {} states explored",
            status,
            c.verdict.as_str(),
            c.protocol,
            c.case_name,
            kind,
            c.states_explored
        );
        if let Some(reason) = &c.reason {
            if !c.passed {
                println!("         reason: {}", reason);
            }
        }
        if let Some(inv) = &c.violated_invariant {
            println!(
                "         {} `{}` via trace: {}",
                if c.passed { "caught" } else { "VIOLATED" },
                inv,
                c.counterexample_trace.join(" -> ")
            );
            if !c.counterexample_events.is_empty() {
                if !c.counterexample_cycle_events.is_empty()
                    || inv.starts_with("eventually::")
                    || inv.starts_with("leads_to::")
                {
                    println!(
                        "         replay stem: [{}]",
                        c.counterexample_events.join(", ")
                    );
                } else {
                    println!(
                        "         replay events: [{}]",
                        c.counterexample_events.join(", ")
                    );
                }
            }
            if !c.counterexample_cycle_events.is_empty() {
                println!(
                    "         replay cycle: [{}]",
                    c.counterexample_cycle_events.join(", ")
                );
            } else if inv.starts_with("eventually::") || inv.starts_with("leads_to::") {
                println!("         replay cycle: <STUTTER>");
            }
        }
    }
    if !exported.is_empty() {
        println!("Exported TLA+ specs for TLC cross-checking:");
        for f in &exported {
            println!("  - {}", f);
        }
    }

    if report.ok {
        println!("ALL {} PROTOCOL CHECKS PASSED", report.cases.len());
        ExitCode::SUCCESS
    } else {
        println!("MODEL CHECK FAILED");
        ExitCode::from(1)
    }
}

fn cmd_build_wasm(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: taut build-wasm <app.taut> [-o <out.wasm>]");
        return ExitCode::from(2);
    };
    let out_path = args
        .windows(2)
        .find(|w| w[0] == "-o")
        .map(|w| w[1].as_str())
        .unwrap_or("target/taut_client_store.wasm");

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let emit_ts = args
        .windows(2)
        .find(|w| w[0] == "--emit-ts")
        .map(|w| PathBuf::from(&w[1]));
    let (report, _cache_hit) = verify_program_cached(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`.", file);
        return ExitCode::from(1);
    }
    if let Some(ts_path) = &emit_ts {
        let ts = taut_codegen::bindings::emit_typescript_bindings(&prog);
        if let Some(parent) = ts_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(ts_path, ts) {
            eprintln!("failed to write `{}`: {}", ts_path.display(), e);
            return ExitCode::from(1);
        }
        println!("Emitted TypeScript Wasm bindings -> `{}`", ts_path.display());
    }
    let Some(manifest) = report.manifest else {
        // General-purpose Taut -> standalone `.wasm` compilation!
        let bytes = match taut_codegen::wasm_general::compile_program_to_wasm(&prog) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("general wasm32 compilation failed: {}", e);
                return ExitCode::from(1);
            }
        };
        if let Some(parent) = Path::new(out_path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(out_path, &bytes) {
            eprintln!("failed to write `{}`: {}", out_path, e);
            return ExitCode::from(1);
        }
        println!(
            "Compiled general Wasm32 `{}` -> `{}` ({} bytes, {} proofs verified)",
            file,
            out_path,
            bytes.len(),
            report.proofs.len()
        );
        return ExitCode::SUCCESS;
    };

    let coalesce_ms = manifest
        .subscribers
        .iter()
        .find(|s| s.kind == "client")
        .and_then(|s| s.coalesce_ms)
        .unwrap_or(33) as u32;
    let debounce_cards_ms = manifest
        .subscribers
        .iter()
        .find(|s| s.kind == "client")
        .and_then(|s| s.debounce_cards_ms)
        .unwrap_or(100) as u32;
    let anti_join = manifest.views.iter().any(|v| v.uses_anti_join_overlay);

    let bytes = taut_codegen::wasm_client::compile_wasm_client_store(
        taut_codegen::wasm_client::WasmClientConfig {
            coalesce_ms,
            anti_join,
            debounce_cards_ms,
        },
    );
    if let Some(parent) = Path::new(out_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(e) = fs::write(out_path, &bytes) {
        eprintln!("failed to write `{}`: {}", out_path, e);
        return ExitCode::from(1);
    }
    println!(
        "Compiled `{}` -> `{}` ({} bytes, coalesce={}ms, debounce_cards={}ms, anti_join={})",
        file,
        out_path,
        bytes.len(),
        coalesce_ms,
        debounce_cards_ms,
        anti_join
    );
    ExitCode::SUCCESS
}

fn cmd_targets(_args: &[String]) -> ExitCode {
    let list = taut_codegen::targets::list_builtin_targets();
    println!("Taut Declarative Cross-Compilation Targets ({} built-in; custom `.json` with `inherits` & raw LLVM triples also supported):", list.len());
    println!(
        "  {:<22} {:<10} {:<30} {:<12} {}",
        "TARGET", "CATEGORY", "LLVM TRIPLE", "RUNTIME", "DESCRIPTION"
    );
    println!("  {}", "-".repeat(104));
    for t in list {
        println!(
            "  {:<22} {:<10} {:<30} {:<12} {}",
            t.name,
            t.category,
            t.llvm_target,
            if t.freestanding { "freestanding" } else { "hosted" },
            t.description
        );
    }
    println!("\nUsage examples:");
    println!("  taut build app.taut --target linux-x86_64 --lib obj -o app_linux_x64.o");
    println!("  taut build examples/showcase/taut_llm_server.taut --target linux-x86_64-cuda -o taut_llm_server_cuda");
    println!("  taut build fw.taut  --target esp32c3 --lib static -o libfw_esp32c3.a");
    println!("  taut build fw.taut  --target rp2040 --lib static -o libfw_rp2040.a");
    println!("  taut build mod.taut --target targets/custom_board.json --lib obj -o mod.o");
    ExitCode::SUCCESS
}

fn to_pascal_case(s: &str) -> String {
    let mut out = String::new();
    let mut upper = true;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            if upper {
                out.push(c.to_ascii_uppercase());
                upper = false;
            } else {
                out.push(c);
            }
        } else {
            upper = true;
        }
    }
    if out.is_empty() { "TautLib".into() } else { out }
}

fn detect_python_includes() -> Vec<String> {
    for tool in ["python3-config", "/opt/homebrew/bin/python3-config"] {
        if let Ok(out) = std::process::Command::new(tool).arg("--includes").output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                let flags: Vec<String> = s.split_whitespace().map(|x| x.to_string()).collect();
                if !flags.is_empty() {
                    return flags;
                }
            }
        }
    }
    if let Ok(out) = std::process::Command::new("python3")
        .args(["-c", "import sysconfig; print(sysconfig.get_path('include'))"])
        .output()
    {
        if out.status.success() {
            let inc = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !inc.is_empty() {
                return vec![format!("-I{}", inc)];
            }
        }
    }
    Vec::new()
}

fn detect_jdk_include_dirs() -> Vec<PathBuf> {
    let mut homes: Vec<PathBuf> = Vec::new();
    if let Ok(jh) = std::env::var("JAVA_HOME") {
        homes.push(PathBuf::from(jh));
    }
    if let Ok(out) = std::process::Command::new("/usr/libexec/java_home").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                homes.push(PathBuf::from(s));
            }
        }
    }
    for cand in [
        "/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
        "/usr/local/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
        "/usr/lib/jvm/default-java",
    ] {
        homes.push(PathBuf::from(cand));
    }
    for home in homes {
        let inc = home.join("include");
        if inc.join("jni.h").exists() {
            let mut dirs = vec![inc.clone()];
            for sub in ["darwin", "linux", "win32"] {
                let sd = inc.join(sub);
                if sd.exists() {
                    dirs.push(sd);
                }
            }
            return dirs;
        }
    }
    Vec::new()
}

fn run_polyglot_export(
    prog: &taut_syntax::Program,
    file: &str,
    export_spec: &str,
    export_dir: &Path,
    base_opts: &taut_codegen::llvm_aot::BuildOptions,
) -> Result<(), String> {
    fs::create_dir_all(export_dir).map_err(|e| e.to_string())?;
    let mod_stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("taut_mod");
    let mod_name: String = mod_stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    let class_name = to_pascal_case(&mod_name);

    let wants: Vec<String> = export_spec
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let want_all = wants.iter().any(|w| w == "all");
    let has = |k: &str| want_all || wants.iter().any(|w| w == k);

    // 1. Always build core verified static library `lib<mod>.a` + C ABI header `<mod>.h`
    let static_lib_path = export_dir.join(format!("lib{}.a", mod_name));
    let header_path = export_dir.join(format!("{}.h", mod_name));
    let mut lib_opts = base_opts.clone();
    lib_opts.output_kind = taut_codegen::llvm_aot::OutputKind::StaticLib;
    lib_opts.emit_header_path = Some(header_path.clone());
    let art = taut_codegen::llvm_aot::compile_with_options(prog, &static_lib_path, &lib_opts)?;
    let abi_path = export_dir.join(format!("{}.abi.json", mod_name));
    fs::write(&abi_path, taut_codegen::polyglot::emit_abi_json(prog, &mod_name))
        .map_err(|e| e.to_string())?;
    println!(
        "  [core]   `{}` ({} bytes) + `{}` + `{}`",
        static_lib_path.display(),
        art.binary_bytes,
        header_path.display(),
        abi_path.display()
    );

    let is_macos = cfg!(target_os = "macos");
    let opt_flag = match base_opts.opt_level.as_str() {
        "O0" | "-O0" => "-O0",
        "O1" | "-O1" => "-O1",
        "O2" | "-O2" => "-O2",
        _ => "-O3",
    };

    // 2. Python 3 Native C-API Extension (`.so` + `.pyi`) — ZERO boilerplate, exceeding PyO3!
    if has("python") || has("py") {
        let py_c = export_dir.join(format!("{}_pyext.c", mod_name));
        let py_i = export_dir.join(format!("{}.pyi", mod_name));
        let py_so = export_dir.join(format!("{}.so", mod_name));
        fs::write(&py_c, taut_codegen::polyglot::emit_python_c_ext(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        fs::write(&py_i, taut_codegen::polyglot::emit_python_pyi(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        let py_proj = export_dir.join("pyproject.toml");
        fs::write(&py_proj, taut_codegen::polyglot::emit_python_pyproject(&mod_name))
            .map_err(|e| e.to_string())?;
        let py_incs = detect_python_includes();
        if !py_incs.is_empty() {
            let mut cmd = std::process::Command::new("clang");
            cmd.args([opt_flag, "-shared", "-fPIC"]);
            for inc in &py_incs {
                cmd.arg(inc);
            }
            if is_macos {
                cmd.args(["-undefined", "dynamic_lookup"]);
            }
            cmd.args([
                py_c.to_str().unwrap(),
                static_lib_path.to_str().unwrap(),
                "-o",
                py_so.to_str().unwrap(),
            ]);
            let out = cmd.output().map_err(|e| format!("clang python ext failed: {}", e))?;
            if !out.status.success() {
                return Err(format!(
                    "Python native extension build failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let sz = fs::metadata(&py_so).map(|m| m.len()).unwrap_or(0);
            println!(
                "  [python] `{}` ({} bytes native C-API `.so`) + `{}`",
                py_so.display(),
                sz,
                py_i.display()
            );
        } else {
            println!(
                "  [python] emitted `{}` + `{}` (install python3 headers to compile `.so`)",
                py_c.display(),
                py_i.display()
            );
        }
    }

    // 3. Node.js Zero-`node-gyp` N-API v8 Native Addon (`.node` + `.d.ts`)
    if has("node") || has("nodejs") || has("napi") {
        let napi_c = export_dir.join(format!("{}_napi.c", mod_name));
        let napi_dts = export_dir.join(format!("{}.d.ts", mod_name));
        let napi_node = export_dir.join(format!("{}.node", mod_name));
        fs::write(&napi_c, taut_codegen::polyglot::emit_napi_c_addon(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        fs::write(&napi_dts, taut_codegen::polyglot::emit_napi_dts(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        let mut cmd = std::process::Command::new("clang");
        cmd.args([opt_flag, "-shared", "-fPIC"]);
        if is_macos {
            cmd.args(["-undefined", "dynamic_lookup"]);
        }
        cmd.args([
            napi_c.to_str().unwrap(),
            static_lib_path.to_str().unwrap(),
            "-o",
            napi_node.to_str().unwrap(),
        ]);
        let out = cmd.output().map_err(|e| format!("clang N-API addon failed: {}", e))?;
        if !out.status.success() {
            return Err(format!(
                "Node.js N-API addon build failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let sz = fs::metadata(&napi_node).map(|m| m.len()).unwrap_or(0);
        println!(
            "  [node]   `{}` ({} bytes zero-node-gyp N-API `.node`) + `{}`",
            napi_node.display(),
            sz,
            napi_dts.display()
        );
    }

    // 4. Swift 6 (macOS / iOS) Native Wrapper + `module.modulemap`
    if has("swift") {
        let sw_path = export_dir.join(format!("{}.swift", class_name));
        let mm_path = export_dir.join("module.modulemap");
        fs::write(&sw_path, taut_codegen::polyglot::emit_swift_rich_bindings(prog))
            .map_err(|e| e.to_string())?;
        fs::write(
            &mm_path,
            taut_codegen::polyglot::emit_swift_modulemap(&mod_name, &format!("{}.h", mod_name)),
        )
        .map_err(|e| e.to_string())?;
        println!("  [swift]  `{}` + `{}`", sw_path.display(), mm_path.display());
    }

    // 5. Java & Kotlin / Android JNI Shared Library + Java/Kotlin Bindings
    if has("java") || has("kotlin") || has("android") || has("jni") {
        let jni_lib_stem = format!("{}_jni", mod_name);
        let jni_c = export_dir.join(format!("{}.c", jni_lib_stem));
        let java_src = export_dir.join(format!("{}.java", class_name));
        let kt_src = export_dir.join(format!("{}.kt", class_name));
        fs::write(&jni_c, taut_codegen::polyglot::emit_jni_c_bridge(prog, "", &class_name))
            .map_err(|e| e.to_string())?;
        fs::write(
            &java_src,
            taut_codegen::polyglot::emit_java_bindings(prog, "", &class_name, &jni_lib_stem),
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            &kt_src,
            taut_codegen::bindings::emit_kotlin_bindings(prog, "com.taut.generated"),
        )
        .map_err(|e| e.to_string())?;

        let jdk_incs = detect_jdk_include_dirs();
        if !jdk_incs.is_empty() {
            let dylib_ext = if is_macos { "dylib" } else { "so" };
            let jni_lib = export_dir.join(format!("lib{}.{}", jni_lib_stem, dylib_ext));
            let mut cmd = std::process::Command::new("clang");
            cmd.args([opt_flag, "-shared", "-fPIC"]);
            for d in &jdk_incs {
                cmd.arg(format!("-I{}", d.display()));
            }
            cmd.args([
                jni_c.to_str().unwrap(),
                static_lib_path.to_str().unwrap(),
                "-o",
                jni_lib.to_str().unwrap(),
            ]);
            let out = cmd.output().map_err(|e| format!("clang JNI build failed: {}", e))?;
            if !out.status.success() {
                return Err(format!(
                    "Java/Kotlin JNI library build failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let sz = fs::metadata(&jni_lib).map(|m| m.len()).unwrap_or(0);
            println!(
                "  [jni]    `{}` ({} bytes) + `{}` + `{}`",
                jni_lib.display(),
                sz,
                java_src.display(),
                kt_src.display()
            );
        } else {
            println!(
                "  [jni]    emitted `{}` + `{}` + `{}` (set JAVA_HOME to compile JNI library)",
                jni_c.display(),
                java_src.display(),
                kt_src.display()
            );
        }
    }

    // 6. C++17 RAII Header
    if has("cpp") || has("c++") || has("cxx") {
        let hpp = export_dir.join(format!("{}.hpp", mod_name));
        fs::write(&hpp, taut_codegen::polyglot::emit_cpp_header(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        println!("  [cpp]    `{}`", hpp.display());
    }

    // 7. Safe Rust Wrapper
    if has("rust") || has("rs") {
        let rs = export_dir.join(format!("{}.rs", mod_name));
        fs::write(&rs, taut_codegen::polyglot::emit_rust_bindings(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        println!("  [rust]   `{}`", rs.display());
    }

    // 8. Zig Wrapper
    if has("zig") {
        let zg = export_dir.join(format!("{}.zig", mod_name));
        fs::write(&zg, taut_codegen::polyglot::emit_zig_bindings(prog))
            .map_err(|e| e.to_string())?;
        println!("  [zig]    `{}`", zg.display());
    }

    // 9. Go cgo Bindings
    if has("go") || has("golang") {
        let go_f = export_dir.join(format!("{}.go", mod_name));
        fs::write(
            &go_f,
            taut_codegen::bindings::emit_go_cgo_bindings(
                prog,
                &mod_name,
                &format!("{}.h", mod_name),
                &mod_name,
            ),
        )
        .map_err(|e| e.to_string())?;
        println!("  [go]     `{}`", go_f.display());
    }

    Ok(())
}

fn cmd_build_aot(args: &[String]) -> ExitCode {
    let mut file_arg: Option<String> = None;
    let mut out_bin = "target/taut_out".to_string();
    let mut opts = taut_codegen::llvm_aot::BuildOptions::default();
    let mut emit_mir: Option<PathBuf> = None;
    let mut emit_msl: Option<PathBuf> = None;
    let mut emit_wgsl: Option<PathBuf> = None;
    let mut emit_webgpu: Option<PathBuf> = None;
    let mut emit_cuda: Option<PathBuf> = None;
    let mut emit_spirv_glsl: Option<PathBuf> = None;
    let mut emit_stablehlo: Option<PathBuf> = None;
    let mut emit_ts: Option<PathBuf> = None;
    let mut emit_mjs: Option<PathBuf> = None;
    let mut emit_swift: Option<PathBuf> = None;
    let mut emit_kotlin: Option<PathBuf> = None;
    let mut emit_go: Option<PathBuf> = None;
    let mut emit_python: Option<PathBuf> = None;
    let mut emit_napi: Option<PathBuf> = None;
    let mut emit_cpp: Option<PathBuf> = None;
    let mut emit_jni: Option<PathBuf> = None;
    let mut emit_java: Option<PathBuf> = None;
    let mut emit_rust: Option<PathBuf> = None;
    let mut emit_zig: Option<PathBuf> = None;
    let mut emit_abi_json: Option<PathBuf> = None;
    let mut emit_modulemap: Option<PathBuf> = None;
    let mut export_langs: Option<String> = None;
    let mut export_dir: Option<PathBuf> = None;
    let mut report_size = false;
    let mut target_spec: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if i + 1 < args.len() => {
                out_bin = args[i + 1].clone();
                i += 2;
            }
            "--emit-llvm" if i + 1 < args.len() => {
                opts.emit_ll_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-mir" if i + 1 < args.len() => {
                emit_mir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-msl" if i + 1 < args.len() => {
                emit_msl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-wgsl" if i + 1 < args.len() => {
                emit_wgsl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-webgpu" if i + 1 < args.len() => {
                emit_webgpu = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-cuda" if i + 1 < args.len() => {
                emit_cuda = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-spirv-glsl" if i + 1 < args.len() => {
                emit_spirv_glsl = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-stablehlo" if i + 1 < args.len() => {
                emit_stablehlo = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--gpu-opt" if i + 1 < args.len() => {
                // Safety: single-threaded CLI option setup before compilation
                unsafe { env::set_var("TAUT_GPU_OPT", &args[i + 1]); }
                i += 2;
            }
            "--emit-header" if i + 1 < args.len() => {
                opts.emit_header_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-abi-json" if i + 1 < args.len() => {
                emit_abi_json = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-ts" if i + 1 < args.len() => {
                emit_ts = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-mjs" if i + 1 < args.len() => {
                emit_mjs = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-swift" if i + 1 < args.len() => {
                emit_swift = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-kotlin" if i + 1 < args.len() => {
                emit_kotlin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-go" if i + 1 < args.len() => {
                emit_go = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-python" if i + 1 < args.len() => {
                emit_python = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-napi" if i + 1 < args.len() => {
                emit_napi = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-cpp" if i + 1 < args.len() => {
                emit_cpp = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-jni" if i + 1 < args.len() => {
                emit_jni = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-java" if i + 1 < args.len() => {
                emit_java = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-rust" if i + 1 < args.len() => {
                emit_rust = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-zig" if i + 1 < args.len() => {
                emit_zig = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--emit-modulemap" if i + 1 < args.len() => {
                emit_modulemap = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--export" if i + 1 < args.len() => {
                export_langs = Some(args[i + 1].clone());
                i += 2;
            }
            "--export-dir" if i + 1 < args.len() => {
                export_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--opt" if i + 1 < args.len() => {
                opts.opt_level = args[i + 1].clone();
                i += 2;
            }
            "--lib" if i + 1 < args.len() => {
                opts.output_kind = match args[i + 1].as_str() {
                    "static" => taut_codegen::llvm_aot::OutputKind::StaticLib,
                    "shared" | "dylib" | "so" => taut_codegen::llvm_aot::OutputKind::SharedLib,
                    "obj" | "object" => taut_codegen::llvm_aot::OutputKind::Object,
                    other => {
                        eprintln!("unknown --lib kind `{}` (expected `static`, `shared`, or `obj`)", other);
                        return ExitCode::from(2);
                    }
                };
                i += 2;
            }
            "-g" | "--debug" => {
                opts.debug_info = true;
                i += 1;
            }
            "--size" => {
                opts.optimize_size = true;
                opts.opt_level = "Oz".into();
                i += 1;
            }
            "--strip" => {
                opts.strip_symbols = true;
                i += 1;
            }
            "--report-size" => {
                report_size = true;
                i += 1;
            }
            "--checked-overflow" => {
                opts.checked_overflow = true;
                i += 1;
            }
            "--target" if i + 1 < args.len() => {
                target_spec = Some(args[i + 1].clone());
                i += 2;
            }
            "--sysroot" if i + 1 < args.len() => {
                opts.sysroot = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--linker" if i + 1 < args.len() => {
                opts.linker = Some(args[i + 1].clone());
                i += 2;
            }
            "--pgo-gen" if i + 1 < args.len() => {
                opts.pgo_gen = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pgo-use" if i + 1 < args.len() => {
                opts.pgo_use = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-l" if i + 1 < args.len() => {
                opts.link_libs.push(args[i + 1].clone());
                i += 2;
            }
            "-L" if i + 1 < args.len() => {
                opts.link_dirs.push(args[i + 1].clone());
                i += 2;
            }
            "--c-src" if i + 1 < args.len() => {
                opts.extra_c_sources.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            s if s.starts_with("-l") && s.len() > 2 => {
                opts.link_libs.push(s[2..].to_string());
                i += 1;
            }
            s if s.starts_with("-L") && s.len() > 2 => {
                opts.link_dirs.push(s[2..].to_string());
                i += 1;
            }
            s if !s.starts_with('-') && file_arg.is_none() => {
                file_arg = Some(s.to_string());
                i += 1;
            }
            other => {
                eprintln!("unknown build argument `{}`", other);
                return ExitCode::from(2);
            }
        }
    }
    let Some(file) = file_arg else {
        eprintln!(
            "usage: taut build <file.taut> [-o <out>] [--opt O3] [--target <name|triple|json>] [--lib static|shared|obj] [--export python|node|swift|java|kotlin|cpp|rust|zig|go|all] [--export-dir <dir>] [-g]"
        );
        return ExitCode::from(2);
    };

    if let Some(tspec) = &target_spec {
        match taut_codegen::targets::resolve_target(tspec) {
            Ok(rt) => {
                opts.target_triple = Some(rt.llvm_target.clone());
                opts.resolved_target = Some(rt);
            }
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(2);
            }
        }
    }
    if opts.output_kind == taut_codegen::llvm_aot::OutputKind::Executable
        && Path::new(&out_bin)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "o" || e == "obj")
    {
        opts.output_kind = taut_codegen::llvm_aot::OutputKind::Object;
    }

    let prog = match load_and_parse(&file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let (report, _cache_hit) = verify_program_cached(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`; refusing AOT build.", file);
        for d in &report.diagnostics {
            eprintln!("  error[{}] line {}: {}", d.code, d.span.line, d.message);
            for n in &d.notes {
                eprintln!("    note: {}", n);
            }
        }
        return ExitCode::from(1);
    }

    let mod_stem = Path::new(&file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("taut_mod")
        .to_string();
    let class_name = to_pascal_case(&mod_stem);

    if let Some(p) = &emit_ts {
        let _ = fs::write(p, taut_codegen::bindings::emit_typescript_bindings(&prog));
        println!("Emitted TypeScript bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_mjs {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(p, taut_codegen::bindings::emit_wasm_mjs_loader(&prog));
        println!("Emitted Wasm32 ESM Auto-Bridge -> `{}`", p.display());
    }
    if let Some(p) = &emit_swift {
        let _ = fs::write(p, taut_codegen::polyglot::emit_swift_rich_bindings(&prog));
        println!("Emitted Swift 6 Native Bridge -> `{}`", p.display());
    }
    if let Some(p) = &emit_modulemap {
        let hdr = opts
            .emit_header_path
            .as_ref()
            .and_then(|h| h.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("{}.h", mod_stem));
        let _ = fs::write(p, taut_codegen::polyglot::emit_swift_modulemap(&mod_stem, &hdr));
        println!("Emitted Swift module.modulemap -> `{}`", p.display());
    }
    if let Some(p) = &emit_kotlin {
        let _ = fs::write(p, taut_codegen::bindings::emit_kotlin_bindings(&prog, "com.taut.generated"));
        println!("Emitted Kotlin bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_java {
        let _ = fs::write(
            p,
            taut_codegen::polyglot::emit_java_bindings(&prog, "", &class_name, &format!("{}_jni", mod_stem)),
        );
        println!("Emitted Java JNI class -> `{}`", p.display());
    }
    if let Some(p) = &emit_jni {
        let _ = fs::write(p, taut_codegen::polyglot::emit_jni_c_bridge(&prog, "", &class_name));
        println!("Emitted JNI C glue -> `{}`", p.display());
    }
    if let Some(p) = &emit_cpp {
        let _ = fs::write(p, taut_codegen::polyglot::emit_cpp_header(&prog, &mod_stem));
        println!("Emitted C++17 RAII header -> `{}`", p.display());
    }
    if let Some(p) = &emit_rust {
        let _ = fs::write(p, taut_codegen::polyglot::emit_rust_bindings(&prog, &mod_stem));
        println!("Emitted Safe Rust bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_zig {
        let _ = fs::write(p, taut_codegen::polyglot::emit_zig_bindings(&prog));
        println!("Emitted Zig FFI bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_abi_json {
        let _ = fs::write(p, taut_codegen::polyglot::emit_abi_json(&prog, &mod_stem));
        println!("Emitted ABI JSON manifest -> `{}`", p.display());
    }
    if let Some(dir) = &emit_python {
        let _ = fs::create_dir_all(dir);
        let c_p = dir.join(format!("{}_pyext.c", mod_stem));
        let i_p = dir.join(format!("{}.pyi", mod_stem));
        let _ = fs::write(&c_p, taut_codegen::polyglot::emit_python_c_ext(&prog, &mod_stem));
        let _ = fs::write(&i_p, taut_codegen::polyglot::emit_python_pyi(&prog, &mod_stem));
        println!("Emitted Python C-API extension -> `{}` + `{}`", c_p.display(), i_p.display());
    }
    if let Some(dir) = &emit_napi {
        let _ = fs::create_dir_all(dir);
        let c_p = dir.join(format!("{}_napi.c", mod_stem));
        let d_p = dir.join(format!("{}.d.ts", mod_stem));
        let _ = fs::write(&c_p, taut_codegen::polyglot::emit_napi_c_addon(&prog, &mod_stem));
        let _ = fs::write(&d_p, taut_codegen::polyglot::emit_napi_dts(&prog, &mod_stem));
        println!("Emitted Node-API v8 addon -> `{}` + `{}`", c_p.display(), d_p.display());
    }
    if let Some(p) = &emit_go {
        let hdr = opts
            .emit_header_path
            .as_ref()
            .and_then(|h| h.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "taut.h".into());
        let lib_stem = Path::new(&out_bin)
            .file_stem()
            .map(|s| s.to_string_lossy().trim_start_matches("lib").to_string())
            .unwrap_or_else(|| "taut".into());
        let _ = fs::write(
            p,
            taut_codegen::bindings::emit_go_cgo_bindings(&prog, "main", &hdr, &lib_stem),
        );
        println!("Emitted Go cgo bindings -> `{}`", p.display());
    }
    opts.apply_verified_mir(&report.mir);
    let ssa_mir = taut_mir::lower_program_to_ssa_mir(&prog, &report.mir.to_mir_hints());
    opts.apply_ssa_mir(&ssa_mir);

    if let Some(exp_spec) = &export_langs {
        let out_dir = export_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("target/export_{}", mod_stem)));
        println!(
            "Polyglot Export `{}` ({} proofs verified) -> `{}`:",
            file,
            report.proofs.len(),
            out_dir.display()
        );
        return match run_polyglot_export(&prog, &file, exp_spec, &out_dir, &opts) {
            Ok(()) => {
                println!("Polyglot Export Complete (all targets share deterministic Perceus RC, live_objects == 0).");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Polyglot export failed: {}", e);
                ExitCode::from(1)
            }
        };
    }
    if let Some(p) = &emit_mir {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(p, taut_mir::format_mir(&ssa_mir));
        println!("Emitted Taut SSA/CFG MIR -> `{}`", p.display());
    }
    if [&emit_msl, &emit_cuda, &emit_stablehlo, &emit_wgsl, &emit_webgpu, &emit_spirv_glsl].iter().any(|p| p.is_some()) {
        if let Err(error) = taut_codegen::gpu_shader::validate_graph_export_precision(&report.mir) {
            eprintln!("{error}");
            return ExitCode::from(1);
        }
    }
    if let Some(p) = &emit_msl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let msl = taut_codegen::gpu_shader::emit_msl(&prog, &report.mir);
        let _ = fs::write(p, &msl);
        println!("Emitted Apple Metal MSL ({} bytes) -> `{}`", msl.len(), p.display());
    }
    if let Some(p) = &emit_wgsl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let wgsl = match taut_codegen::gpu_shader::emit_wgsl(&prog, &report.mir) {
            Ok(source) => source,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &wgsl) { eprintln!("{}: {error}", p.display()); return ExitCode::from(1); }
        println!("Emitted WebGPU WGSL ({} bytes) -> `{}`", wgsl.len(), p.display());
    }
    if let Some(p) = &emit_cuda {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let cuda = taut_codegen::gpu_shader::emit_cuda(&prog, &report.mir);
        let _ = fs::write(p, &cuda);
        println!("Emitted NVIDIA CUDA C++/PTX ({} bytes) -> `{}`", cuda.len(), p.display());
    }
    if let Some(p) = &emit_spirv_glsl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let glsl = taut_codegen::gpu_shader::emit_spirv_glsl(&prog, &report.mir);
        let _ = fs::write(p, &glsl);
        println!("Emitted Vulkan 1.3 GLSL/SPIR-V ({} bytes) -> `{}`", glsl.len(), p.display());
    }
    if let Some(p) = &emit_stablehlo {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mlir = match taut_codegen::gpu_shader::emit_stablehlo(&prog, &report.mir) {
            Ok(mlir) => mlir,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &mlir) {
            eprintln!("could not write StableHLO to {}: {error}", p.display());
            return ExitCode::from(1);
        }
        println!("Emitted Google TPU / XLA StableHLO MLIR ({} bytes) -> `{}`", mlir.len(), p.display());
    }
    if let Some(p) = &emit_webgpu {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mjs = match taut_codegen::gpu_shader::emit_webgpu_host_mjs(&prog, &report.mir) {
            Ok(source) => source,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &mjs) { eprintln!("{}: {error}", p.display()); return ExitCode::from(1); }
        println!("Emitted Browser WebGPU ESM Host ({} bytes) -> `{}`", mjs.len(), p.display());
    }
    if opts.resolved_target.as_ref().is_some_and(|t| t.is_wasm()) {
        if taut_codegen::wasm_llvm::has_llvm_wasm32_toolchain() {
            return match taut_codegen::wasm_llvm::compile_program_to_wasm32_llvm(
                &prog,
                Path::new(&out_bin),
                &opts,
            ) {
                Ok(art) => {
                    println!(
                        "Wasm32 (Full LLVM + Perceus) Built `{}` -> `{}` ({} bytes, {} proofs verified)",
                        file,
                        art.output_path,
                        art.binary_bytes,
                        report.proofs.len()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Wasm32 LLVM build failed: {}", e);
                    ExitCode::from(1)
                }
            };
        }
        return match taut_codegen::wasm_general::compile_program_to_wasm(&prog) {
            Ok(bytes) => {
                if let Some(parent) = Path::new(&out_bin).parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if let Err(e) = fs::write(&out_bin, &bytes) {
                    eprintln!("failed to write `{}`: {}", out_bin, e);
                    return ExitCode::from(1);
                }
                println!("Wasm32 Built `{}` -> `{}` ({} bytes, {} proofs verified)", file, out_bin, bytes.len(), report.proofs.len());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("Wasm32 build failed: {}", e);
                ExitCode::from(1)
            }
        };
    }

    if opts.build_cache_dir.is_none() {
        let project_root = Path::new(&file)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        opts.build_cache_dir = Some(project_root.join(".taut-cache").join("build"));
    }

    match taut_codegen::llvm_aot::compile_with_options(&prog, Path::new(&out_bin), &opts) {
        Ok(art) => {
            let kind_str = match opts.output_kind {
                taut_codegen::llvm_aot::OutputKind::Executable => "native binary",
                taut_codegen::llvm_aot::OutputKind::StaticLib => "static library",
                taut_codegen::llvm_aot::OutputKind::SharedLib => "shared library",
                taut_codegen::llvm_aot::OutputKind::Object => "relocatable object",
            };
            let target_info = opts
                .resolved_target
                .as_ref()
                .map(|rt| format!(", target={}{}", rt.llvm_target, if rt.freestanding { " [freestanding]" } else { "" }))
                .unwrap_or_default();
            println!(
                "LLVM AOT Built `{}` -> `{}` ({} bytes {}, {} bytes LLVM IR, opt={}, debug={}{}, cache={}/{} obj, {} proofs verified, {} bounds checks eliminated, {} overflow-free ops)",
                file,
                art.output_path,
                art.binary_bytes,
                kind_str,
                art.llvm_ir_bytes,
                art.opt_level,
                opts.debug_info,
                target_info,
                art.cached_objects,
                art.cached_objects + art.compiled_objects,
                report.proofs.len(),
                report.mir.proved_safe_indices.len(),
                report.mir.proved_no_overflow.len()
            );
            if report_size {
                let bdir = opts
                    .build_cache_dir
                    .clone()
                    .unwrap_or_else(taut_codegen::llvm_aot::default_build_cache_dir);
                let (c_files, c_bytes) = taut_codegen::llvm_aot::cache_dir_stats(&bdir);
                let (v_files, v_bytes) = taut_codegen::llvm_aot::cache_dir_stats(Path::new(".taut-cache"));
                println!(
                    "Artifact Size Report:\n  output binary : {:>10} bytes ({:.1} KiB)  [opt={}, strip={}]\n  LLVM IR total : {:>10} bytes ({:.1} KiB)\n  obj cache     : {:>10} bytes ({:.1} KiB, {} files) in `{}`\n  verify cache  : {:>10} bytes ({:.1} KiB, {} files) in `.taut-cache`",
                    art.binary_bytes,
                    art.binary_bytes as f64 / 1024.0,
                    art.opt_level,
                    opts.strip_symbols || (opts.optimize_size && !opts.debug_info),
                    art.llvm_ir_bytes,
                    art.llvm_ir_bytes as f64 / 1024.0,
                    c_bytes,
                    c_bytes as f64 / 1024.0,
                    c_files,
                    bdir.display(),
                    v_bytes,
                    v_bytes as f64 / 1024.0,
                    v_files
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("LLVM AOT build failed: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_verify_proofs(args: &[String]) -> ExitCode {
    let mut dir_arg: Option<&str> = None;
    let mut solver = "auto";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--solver" if i + 1 < args.len() => {
                solver = args[i + 1].as_str();
                i += 2;
            }
            s if !s.starts_with('-') && dir_arg.is_none() => {
                dir_arg = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(dir) = dir_arg else {
        eprintln!("usage: taut verify-proofs <proof_dir> [--solver z3|cvc5|auto]");
        return ExitCode::from(2);
    };
    match taut_verify::verify_proof_certificates_dir(Path::new(dir), solver) {
        Ok(rep) => {
            println!(
                "Taut Independent Proof Auditor (`{}` via `{}`): {} ({}/{} certificates proved unsat)",
                dir,
                rep.solver,
                if rep.ok { "PASS" } else { "FAIL" },
                rep.verified,
                rep.total
            );
            for f in &rep.failed {
                eprintln!("  FAILED: {}", f);
            }
            if rep.ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
        }
        Err(e) => {
            eprintln!("error: {}", e);
            ExitCode::from(1)
        }
    }
}

fn map_c_type_to_taut(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "const char*" || trimmed == "const char *" {
        return "CStr".into();
    }
    let s = trimmed
        .replace("const ", "")
        .replace("restrict ", "")
        .replace("__restrict ", "")
        .replace("volatile ", "")
        .trim()
        .to_string();
    if s.ends_with('*') {
        let base = s.trim_end_matches('*').trim();
        return match base {
            "char" => "Ptr[UInt8]".into(),
            "void" => "Ptr[CVoid]".into(),
            other => format!("Ptr[{}]", map_c_type_to_taut(other)),
        };
    }
    match s.as_str() {
        "void" => "CVoid".into(),
        "bool" | "_Bool" => "Bool".into(),
        "int8_t" | "signed char" => "Int8".into(),
        "uint8_t" | "unsigned char" | "char" => "UInt8".into(),
        "int16_t" | "short" => "Int16".into(),
        "uint16_t" | "unsigned short" => "UInt16".into(),
        "int32_t" | "int" => "Int32".into(),
        "uint32_t" | "unsigned int" | "unsigned" => "UInt32".into(),
        "int64_t" | "long" | "long long" => "Int64".into(),
        "uint64_t" | "unsigned long" | "unsigned long long" => "UInt64".into(),
        "size_t" => "USize".into(),
        "ssize_t" | "ptrdiff_t" => "ISize".into(),
        "float" => "Float32".into(),
        "double" => "Float64".into(),
        "_Float16" | "__fp16" => "Float16".into(),
        other => other.trim_start_matches("struct ").to_string(),
    }
}

fn sanitize_taut_param(name: &str, idx: usize) -> String {
    if name.is_empty()
        || matches!(
            name,
            "fn" | "let" | "var" | "if" | "else" | "match" | "while" | "for" | "in" | "return"
                | "record" | "enum" | "type" | "pub" | "import" | "impl" | "extern" | "unsafe"
                | "true" | "false" | "and" | "or" | "not" | "as" | "is" | "where" | "self"
        )
    {
        format!("arg{}", idx)
    } else {
        name.to_string()
    }
}

fn map_clang_qual_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains("(*)") || trimmed.contains("(*)(") {
        return "Ptr[CVoid]".into();
    }
    if let Some(br) = trimmed.find('[') {
        let base = trimmed[..br].trim();
        return format!("Ptr[{}]", map_clang_qual_type(base));
    }
    if trimmed == "const char *" || trimmed == "const char*" {
        return "CStr".into();
    }
    map_c_type_to_taut(trimmed)
}

fn try_bindgen_via_clang_ast(
    hpath: &str,
    include_dirs: &[String],
    defines: &[String],
    link_lib: Option<&str>,
    sysroot: Option<&str>,
) -> Result<(String, usize, usize, usize), String> {
    let mut cmd = std::process::Command::new("clang");
    cmd.args(["-x", "c", "-Xclang", "-ast-dump=json", "-fsyntax-only", "-Wno-everything"]);
    if let Some(sr) = sysroot {
        cmd.args(["-isysroot", sr]);
    } else if cfg!(target_os = "macos") {
        if let Ok(sdk) = std::process::Command::new("xcrun").arg("--show-sdk-path").output() {
            if sdk.status.success() {
                let p = String::from_utf8_lossy(&sdk.stdout).trim().to_string();
                if !p.is_empty() {
                    cmd.args(["-isysroot", &p]);
                }
            }
        }
    }
    for inc in include_dirs {
        cmd.arg(format!("-I{}", inc));
    }
    for def in defines {
        cmd.arg(format!("-D{}", def));
    }
    cmd.arg(hpath);
    let out = cmd.output().map_err(|e| format!("failed to run clang: {}", e))?;
    if out.stdout.is_empty() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    let root: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid clang AST JSON: {}", e))?;
    let Some(inner) = root.get("inner").and_then(|v| v.as_array()) else {
        return Err("clang AST JSON missing top-level `inner` array".into());
    };

    let target_canon = fs::canonicalize(hpath)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| hpath.to_string());
    let target_base = Path::new(hpath)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(hpath)
        .to_string();

    let mut cur_file = String::new();
    let mut seen_structs = std::collections::BTreeSet::new();
    let mut seen_enums = std::collections::BTreeSet::new();
    let mut seen_fns = std::collections::BTreeSet::new();
    let mut consts: Vec<String> = Vec::new();
    let mut records: Vec<String> = Vec::new();
    let mut extern_fns: Vec<String> = Vec::new();

    for node in inner {
        if let Some(f) = node
            .get("loc")
            .and_then(|l| l.get("file").or_else(|| l.get("expansionLoc").and_then(|e| e.get("file"))))
            .and_then(|v| v.as_str())
        {
            cur_file = f.to_string();
        }
        let in_target = cur_file == hpath
            || cur_file == target_canon
            || Path::new(&cur_file)
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == target_base);
        if !in_target {
            continue;
        }
        let kind = node.get("kind").and_then(|k| k.as_str()).unwrap_or("");
        match kind {
            "EnumDecl" => {
                if let Some(items) = node.get("inner").and_then(|v| v.as_array()) {
                    let mut next_val: i64 = 0;
                    for ec in items {
                        if ec.get("kind").and_then(|k| k.as_str()) == Some("EnumConstantDecl") {
                            if let Some(ename) = ec.get("name").and_then(|n| n.as_str()) {
                                if let Some(val) = ec
                                    .get("inner")
                                    .and_then(|a| a.as_array())
                                    .and_then(|a| a.first())
                                    .and_then(|x| {
                                        x.get("value")
                                            .and_then(|v| v.as_str())
                                            .and_then(|s| s.parse::<i64>().ok())
                                            .or_else(|| {
                                                x.get("inner")
                                                    .and_then(|b| b.as_array())
                                                    .and_then(|b| b.first())
                                                    .and_then(|y| y.get("value"))
                                                    .and_then(|v| v.as_str())
                                                    .and_then(|s| s.parse::<i64>().ok())
                                            })
                                    })
                                {
                                    next_val = val;
                                }
                                if seen_enums.insert(ename.to_string()) {
                                    consts.push(format!("pub const {} Int = {}", ename, next_val));
                                }
                                next_val += 1;
                            }
                        }
                    }
                }
            }
            "RecordDecl" => {
                let tag_used = node.get("tagUsed").and_then(|t| t.as_str()).unwrap_or("struct");
                if tag_used != "struct" {
                    continue;
                }
                let Some(sname) = node.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                if sname.is_empty() || sname.starts_with('_') {
                    continue;
                }
                let Some(fields_arr) = node.get("inner").and_then(|v| v.as_array()) else {
                    continue;
                };
                let mut fields = Vec::new();
                for fd in fields_arr {
                    if fd.get("kind").and_then(|k| k.as_str()) == Some("FieldDecl") {
                        if let Some(fname) = fd.get("name").and_then(|n| n.as_str()) {
                            let qt = fd
                                .get("type")
                                .and_then(|t| t.get("desugaredQualType").or_else(|| t.get("qualType")))
                                .and_then(|s| s.as_str())
                                .unwrap_or("int64_t");
                            fields.push((sanitize_taut_param(fname, fields.len()), map_clang_qual_type(qt)));
                        }
                    }
                }
                if !fields.is_empty() && seen_structs.insert(sname.to_string()) {
                    let mut s = format!("@ffi.repr(C)\npub record {} {{\n", sname);
                    for (fnm, fty) in fields {
                        s.push_str(&format!("    {} {}\n", fnm, fty));
                    }
                    s.push_str("}\n");
                    records.push(s);
                }
            }
            "FunctionDecl" => {
                let Some(fname) = node.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                if fname.is_empty() || fname.starts_with("__") || node.get("isImplicit").and_then(|b| b.as_bool()) == Some(true) {
                    continue;
                }
                if node.get("storageClass").and_then(|s| s.as_str()) == Some("static") {
                    continue;
                }
                if !seen_fns.insert(fname.to_string()) {
                    continue;
                }
                let sig_str = node
                    .get("type")
                    .and_then(|t| t.get("qualType"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("void ()");
                let raw_ret = sig_str.split('(').next().unwrap_or("void").trim();
                let taut_ret = map_clang_qual_type(raw_ret);
                let mut tparams = Vec::new();
                if let Some(children) = node.get("inner").and_then(|v| v.as_array()) {
                    for (pi, ch) in children.iter().enumerate() {
                        if ch.get("kind").and_then(|k| k.as_str()) == Some("ParmVarDecl") {
                            let pname = ch.get("name").and_then(|n| n.as_str()).unwrap_or("");
                            let pqt = ch
                                .get("type")
                                .and_then(|t| t.get("desugaredQualType").or_else(|| t.get("qualType")))
                                .and_then(|s| s.as_str())
                                .unwrap_or("int64_t");
                            tparams.push(format!(
                                "{} {}",
                                sanitize_taut_param(pname, pi),
                                map_clang_qual_type(pqt)
                            ));
                        }
                    }
                }
                if node.get("variadic").and_then(|b| b.as_bool()) == Some(true) {
                    tparams.push("...".into());
                }
                let ret_part = if taut_ret == "CVoid" {
                    String::new()
                } else {
                    format!(" {}", taut_ret)
                };
                extern_fns.push(format!("    pub fn {}({}){}", fname, tparams.join(", "), ret_part));
            }
            _ => {}
        }
    }

    // Also harvest integer `#define` constants from the direct target header
    if let Ok(raw_src) = fs::read_to_string(hpath) {
        for line in raw_src.lines() {
            if let Some(rest) = line.trim().strip_prefix("#define ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 2 && !parts[0].contains('(') && !parts[0].starts_with('_') {
                    let raw_val = parts[1]
                        .trim_matches(|c| c == '(' || c == ')')
                        .trim_end_matches(|c| matches!(c, 'u' | 'U' | 'l' | 'L'));
                    let parsed = if let Some(hex) = raw_val.strip_prefix("0x").or_else(|| raw_val.strip_prefix("0X")) {
                        i64::from_str_radix(hex, 16).ok()
                    } else {
                        raw_val.parse::<i64>().ok()
                    };
                    if let Some(v) = parsed {
                        if seen_enums.insert(parts[0].to_string()) {
                            consts.push(format!("pub const {} Int = {}", parts[0], v));
                        }
                    }
                }
            }
        }
    }

    let mut rendered = format!(
        "// Auto-generated by `taut bindgen` (Clang AST JSON) from `{}`\n\n",
        hpath
    );
    for c in &consts {
        rendered.push_str(c);
        rendered.push('\n');
    }
    if !consts.is_empty() {
        rendered.push('\n');
    }
    for r in &records {
        rendered.push_str(r);
        rendered.push('\n');
    }
    if !extern_fns.is_empty() {
        if let Some(lib) = link_lib {
            rendered.push_str(&format!("@ffi.link(\"{}\")\n", lib));
        }
        rendered.push_str("extern \"C\" {\n");
        for ef in &extern_fns {
            rendered.push_str(ef);
            rendered.push('\n');
        }
        rendered.push_str("}\n");
    }
    Ok((rendered, records.len(), extern_fns.len(), consts.len()))
}

/// Industrial Clang AST JSON C `.h` header importer (`taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>]`):
/// translates C structs/enums/constants/prototypes into `@ffi.repr(C)` Taut records & `extern "C"` blocks!
fn cmd_bindgen(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>] [--sysroot <dir>] [--no-clang]");
        return ExitCode::from(2);
    }
    let mut header_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut include_dirs: Vec<String> = Vec::new();
    let mut defines: Vec<String> = Vec::new();
    let mut link_lib: Option<String> = None;
    let mut sysroot: Option<String> = None;
    let mut no_clang = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "-I" if i + 1 < args.len() => {
                include_dirs.push(args[i + 1].clone());
                i += 2;
            }
            "-D" if i + 1 < args.len() => {
                defines.push(args[i + 1].clone());
                i += 2;
            }
            "--lib" if i + 1 < args.len() => {
                link_lib = Some(args[i + 1].clone());
                i += 2;
            }
            "--sysroot" if i + 1 < args.len() => {
                sysroot = Some(args[i + 1].clone());
                i += 2;
            }
            "--no-clang" => {
                no_clang = true;
                i += 1;
            }
            s if s.starts_with("-I") && s.len() > 2 => {
                include_dirs.push(s[2..].to_string());
                i += 1;
            }
            s if s.starts_with("-D") && s.len() > 2 => {
                defines.push(s[2..].to_string());
                i += 1;
            }
            s if !s.starts_with('-') && header_path.is_none() => {
                header_path = Some(s.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(hpath) = header_path else {
        eprintln!("usage: taut bindgen <header.h> [-o <out.taut>] [-I <dir>] [-D <MACRO>] [--lib <name>]");
        return ExitCode::from(2);
    };

    if !no_clang {
        if let Ok((rendered, nrec, nfn, nconst)) = try_bindgen_via_clang_ast(
            &hpath,
            &include_dirs,
            &defines,
            link_lib.as_deref(),
            sysroot.as_deref(),
        ) {
            if nrec + nfn + nconst > 0 {
                if let Some(op) = out_path {
                    if let Err(e) = fs::write(&op, &rendered) {
                        eprintln!("error: failed to write `{}`: {}", op, e);
                        return ExitCode::from(1);
                    }
                    println!(
                        "Generated Taut C bindings via Clang AST ({} record(s), {} fn(s), {} const(s)) -> `{}`",
                        nrec, nfn, nconst, op
                    );
                } else {
                    print!("{}", rendered);
                }
                return ExitCode::SUCCESS;
            }
        }
    }

    let Ok(src) = fs::read_to_string(&hpath) else {
        eprintln!("error: failed to read C header `{}`", hpath);
        return ExitCode::from(1);
    };

    let mut out = format!("// Auto-generated by `taut bindgen` from `{}`\n\n", hpath);
    let mut extern_fns: Vec<String> = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    let mut li = 0usize;
    while li < lines.len() {
        let trimmed = lines[li].trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") {
            li += 1;
            continue;
        }
        // Parse integer `#define NAME 123` / `#define NAME 0x10` constants
        if let Some(rest) = trimmed.strip_prefix("#define ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() >= 2 && !parts[0].contains('(') {
                let cname = parts[0];
                let raw_val = parts[1].trim_matches(|c| c == '(' || c == ')').trim_end_matches(|c| c == 'u' || c == 'U' || c == 'l' || c == 'L');
                let parsed = if let Some(hex) = raw_val.strip_prefix("0x").or_else(|| raw_val.strip_prefix("0X")) {
                    i64::from_str_radix(hex, 16).ok()
                } else {
                    raw_val.parse::<i64>().ok()
                };
                if let Some(v) = parsed {
                    out.push_str(&format!("pub const {} Int = {}\n", cname, v));
                }
            }
            li += 1;
            continue;
        }
        if trimmed.starts_with('#') {
            li += 1;
            continue;
        }
        // Parse `typedef struct { ... } Name;` or `struct Name { ... };`
        if (trimmed.starts_with("typedef struct") || trimmed.starts_with("struct ")) && trimmed.contains('{') {
            let mut fields = Vec::new();
            let mut sname = trimmed
                .strip_prefix("struct ")
                .and_then(|r| r.split('{').next())
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            li += 1;
            while li < lines.len() {
                let fl = lines[li].trim();
                if fl.starts_with('}') {
                    let after = fl.trim_start_matches('}').trim().trim_end_matches(';').trim();
                    if !after.is_empty() {
                        sname = after.to_string();
                    }
                    break;
                }
                let fl_no_comment = fl.split("/*").next().unwrap_or(fl).split("//").next().unwrap_or(fl).trim();
                if let Some(decl) = fl_no_comment.strip_suffix(';') {
                    let parts: Vec<&str> = decl.split_whitespace().collect();
                    if parts.len() >= 2 && !decl.contains('(') {
                        let raw_name = *parts.last().unwrap();
                        let ptr_stars = raw_name.chars().take_while(|&c| c == '*').count();
                        let fname = raw_name.trim_start_matches('*');
                        let mut cty = parts[..parts.len() - 1].join(" ");
                        for _ in 0..ptr_stars {
                            cty.push('*');
                        }
                        fields.push((fname.to_string(), map_c_type_to_taut(&cty)));
                    }
                }
                li += 1;
            }
            if !sname.is_empty() {
                out.push_str("@ffi.repr(C)\npub record ");
                out.push_str(&sname);
                out.push_str(" {\n");
                for (fnm, fty) in &fields {
                    out.push_str(&format!("    {} {}\n", fnm, fty));
                }
                out.push_str("}\n\n");
            }
            li += 1;
            continue;
        }
        // Parse function prototype: `ret_type fn_name(params...);`
        if trimmed.ends_with(';') && trimmed.contains('(') && trimmed.contains(')') && !trimmed.starts_with("typedef") {
            let no_semi = trimmed.trim_end_matches(';').trim();
            if let Some(lp) = no_semi.find('(') {
                if let Some(rp) = no_semi.rfind(')') {
                    let head = no_semi[..lp].trim().trim_start_matches("extern ").trim();
                    let params_str = no_semi[lp + 1..rp].trim();
                    let hparts: Vec<&str> = head.split_whitespace().collect();
                    if hparts.len() >= 2 {
                        let raw_fn = *hparts.last().unwrap();
                        let ptr_stars = raw_fn.chars().take_while(|&c| c == '*').count();
                        let fname = raw_fn.trim_start_matches('*');
                        let mut rty = hparts[..hparts.len() - 1].join(" ");
                        for _ in 0..ptr_stars {
                            rty.push('*');
                        }
                        let taut_ret = map_c_type_to_taut(&rty);
                        let mut tparams = Vec::new();
                        if !params_str.is_empty() && params_str != "void" {
                            for (pi, pseg) in params_str.split(',').enumerate() {
                                let pseg = pseg.trim();
                                if pseg == "..." {
                                    tparams.push("...".to_string());
                                    continue;
                                }
                                let pparts: Vec<&str> = pseg.split_whitespace().collect();
                                if pparts.len() >= 2 {
                                    let rpn = *pparts.last().unwrap();
                                    let ps = rpn.chars().take_while(|&c| c == '*').count();
                                    let pn = rpn.trim_start_matches('*');
                                    let mut pty = pparts[..pparts.len() - 1].join(" ");
                                    for _ in 0..ps {
                                        pty.push('*');
                                    }
                                    tparams.push(format!("{} {}", pn, map_c_type_to_taut(&pty)));
                                } else {
                                    tparams.push(format!("arg{} {}", pi, map_c_type_to_taut(pseg)));
                                }
                            }
                        }
                        let ret_part = if taut_ret == "CVoid" {
                            String::new()
                        } else {
                            format!(" {}", taut_ret)
                        };
                        extern_fns.push(format!("    pub fn {}({}){}", fname, tparams.join(", "), ret_part));
                    }
                }
            }
        }
        li += 1;
    }
    if !extern_fns.is_empty() {
        out.push_str("extern \"C\" {\n");
        for ef in &extern_fns {
            out.push_str(ef);
            out.push('\n');
        }
        out.push_str("}\n");
    }
    if let Some(op) = out_path {
        if let Err(e) = fs::write(&op, &out) {
            eprintln!("error: failed to write `{}`: {}", op, e);
            return ExitCode::from(1);
        }
        println!("Generated Taut C bindings ({} fn(s)) -> `{}`", extern_fns.len(), op);
    } else {
        print!("{}", out);
    }
    ExitCode::SUCCESS
}

fn default_registry_dir() -> PathBuf {
    if let Ok(r) = std::env::var("TAUT_REGISTRY") {
        return PathBuf::from(r);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".taut").join("registry")
}

fn fnv_hex_dir(dir: &Path) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    let mut stack = vec![dir.to_path_buf()];
    let mut files = Vec::new();
    while let Some(d) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&d) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    if p.file_name().and_then(|n| n.to_str()) != Some(".git") {
                        stack.push(p);
                    }
                } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "taut" || e == "toml") {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    for f in files {
        if let Ok(bytes) = fs::read(&f) {
            for &b in &bytes {
                h1 ^= b as u64;
                h1 = h1.wrapping_mul(0x100000001b3);
                h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9) ^ (b as u64);
            }
        }
    }
    format!("{:016x}{:016x}", h1, h2)
}

fn copy_pkg_tree(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for ent in fs::read_dir(src)? {
        let ent = ent?;
        let p = ent.path();
        let name = ent.file_name();
        if name == ".git" || name == "target" || name == ".taut-cache" {
            continue;
        }
        let target = dst.join(name);
        if p.is_dir() {
            copy_pkg_tree(&p, &target)?;
        } else {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

fn cmd_cache(args: &[String]) -> ExitCode {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("status");
    let custom_dir = args
        .windows(2)
        .find(|w| w[0] == "--dir")
        .map(|w| PathBuf::from(&w[1]));
    let build_dirs: Vec<PathBuf> = if let Some(d) = custom_dir {
        vec![d]
    } else {
        vec![
            PathBuf::from(".taut-cache").join("build"),
            PathBuf::from(".taut-cache"),
            taut_codegen::llvm_aot::default_build_cache_dir(),
        ]
    };
    match sub {
        "status" | "info" => {
            let mut total_files = 0usize;
            let mut total_bytes = 0u64;
            for d in &build_dirs {
                let (f, b) = taut_codegen::llvm_aot::cache_dir_stats(d);
                total_files += f;
                total_bytes += b;
                println!(
                    "  {:<48} {:>6} files  {:>10.1} KiB",
                    d.display(),
                    f,
                    b as f64 / 1024.0
                );
            }
            println!(
                "Total intermediate cache: {} files, {:.2} MiB",
                total_files,
                total_bytes as f64 / (1024.0 * 1024.0)
            );
            ExitCode::SUCCESS
        }
        "gc" | "clean" => {
            let clean_all = args.iter().any(|a| a == "--all") || sub == "clean";
            let max_mb: u64 = if clean_all {
                0
            } else {
                args.windows(2)
                    .find(|w| w[0] == "--max-mb")
                    .and_then(|w| w[1].parse().ok())
                    .unwrap_or(256)
            };
            let max_bytes = max_mb.saturating_mul(1024 * 1024);
            let mut total_removed = 0usize;
            let mut total_freed = 0u64;
            for d in &build_dirs {
                match taut_codegen::llvm_aot::prune_build_cache(d, max_bytes) {
                    Ok((rem, freed)) => {
                        total_removed += rem;
                        total_freed += freed;
                    }
                    Err(e) => {
                        eprintln!("warning: failed to prune `{}`: {}", d.display(), e);
                    }
                }
            }
            println!(
                "Cache GC complete (budget={} MiB): removed {} file(s), freed {:.1} KiB",
                max_mb,
                total_removed,
                total_freed as f64 / 1024.0
            );
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown `taut cache` subcommand `{}` (expected status|gc|clean)", other);
            ExitCode::from(2)
        }
    }
}

fn cmd_pkg(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: taut pkg <init|lock|verify|tree|update|audit|export-repo|add|sync|vendor|publish|search|login|logout|serve|check> [dir] [--workspace]");
        return ExitCode::from(2);
    }
    match args[0].as_str() {
        "init" => {
            let dir = PathBuf::from(args.get(1).filter(|a| !a.starts_with('-')).map(|s| s.as_str()).unwrap_or("."));
            let _ = fs::create_dir_all(&dir);
            let name = args
                .windows(2)
                .find(|w| w[0] == "--name")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| {
                    dir.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("taut_pkg")
                        .to_string()
                });
            let toml = dir.join("taut.toml");
            if !toml.exists() {
                let _ = fs::write(&toml, format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\n", name));
            }
            let lib = dir.join("lib.taut");
            if !lib.exists() {
                let _ = fs::write(&lib, "@ffi.export\npub fn pkg_version() Int { 1 }\n");
            }
            println!("Initialized Taut package `{}` in `{}`", name, dir.display());
            ExitCode::SUCCESS
        }
        "publish" => {
            let dir = PathBuf::from(args.get(1).filter(|a| !a.starts_with('-')).map(|s| s.as_str()).unwrap_or("."));
            let allow_private = args.iter().any(|a| a == "--allow-private");
            let reg_arg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let Ok(Some(manifest)) = taut_syntax::TautManifest::load_from_dir(&dir) else {
                eprintln!("error: missing `{}`", dir.join("taut.toml").display());
                return ExitCode::from(1);
            };
            let pkg_name = manifest.name.clone();
            let pkg_ver = if manifest.version.is_empty() {
                "0.1.0".to_string()
            } else {
                manifest.version.clone()
            };
            if pkg_name.is_empty() {
                eprintln!("error: `taut.toml` missing package `name`");
                return ExitCode::from(1);
            }
            let raw_reg = reg_arg
                .clone()
                .or_else(|| env::var("TAUT_REGISTRY").ok().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| default_registry_dir().to_string_lossy().to_string());
            let reg_allowed = !manifest.publish_registries.is_empty()
                && reg_arg
                    .as_deref()
                    .is_some_and(|r| manifest.publish_registries.iter().any(|a| a == r));
            if manifest.private && !reg_allowed && !allow_private {
                eprintln!(
                    "error: package `{}` is marked `private = true` / `publish = false` (add registry to `publish_registries` or pass `--allow-private`)",
                    pkg_name
                );
                return ExitCode::from(1);
            }
            let (resolved_reg, auth_env) = manifest.resolve_registry(&raw_reg);
            let reg_spec = resolved_reg.to_string();
            if reg_spec.starts_with("http://") || reg_spec.starts_with("https://") {
                let (digest, bundle_json) = match taut_syntax::pack_package_json(&dir, &pkg_name, &pkg_ver) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("error: failed to pack package: {}", e);
                        return ExitCode::from(1);
                    }
                };
                let base = reg_spec.trim_end_matches('/');
                let put_url = format!("{}/packages/{}/{}", base, pkg_name, pkg_ver);
                let token = taut_syntax::resolve_auth_token(base, auth_env, false);
                match taut_syntax::http_request_with_auth(
                    "PUT",
                    &put_url,
                    Some(bundle_json.as_bytes()),
                    Some("application/json"),
                    token.as_deref(),
                ) {
                    Ok((code, body)) if (200..300).contains(&code) => {
                        println!(
                            "Published `{}@{}` (sha256={}) -> `{}`",
                            pkg_name,
                            pkg_ver,
                            &digest[..16.min(digest.len())],
                            put_url
                        );
                        let _ = body;
                        ExitCode::SUCCESS
                    }
                    Ok((code, body)) => {
                        eprintln!(
                            "error: HTTP registry rejected publish ({}): {}",
                            code,
                            String::from_utf8_lossy(&body)
                        );
                        ExitCode::from(1)
                    }
                    Err(e) => {
                        eprintln!("error: HTTP publish failed: {}", e);
                        ExitCode::from(1)
                    }
                }
            } else {
                let reg = PathBuf::from(&reg_spec);
                let digest = taut_syntax::hash_package_dir(&dir)
                    .unwrap_or_else(|_| fnv_hex_dir(&dir));
                let pkg_dst = reg.join("packages").join(&pkg_name).join(&pkg_ver);
                if let Err(e) = copy_pkg_tree(&dir, &pkg_dst) {
                    eprintln!("error: failed to publish package files: {}", e);
                    return ExitCode::from(1);
                }
                let idx_path = reg.join("index.json");
                let mut entries: Vec<serde_json::Value> = fs::read_to_string(&idx_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default();
                entries.retain(|e| {
                    !(e.get("name").and_then(|v| v.as_str()) == Some(pkg_name.as_str())
                        && e.get("version").and_then(|v| v.as_str()) == Some(pkg_ver.as_str()))
                });
                entries.push(serde_json::json!({
                    "name": pkg_name,
                    "version": pkg_ver,
                    "digest": digest,
                    "path": pkg_dst.display().to_string(),
                }));
                let _ = fs::create_dir_all(&reg);
                let _ = fs::write(&idx_path, serde_json::to_string_pretty(&entries).unwrap());
                println!(
                    "Published `{}@{}` (digest={}) -> `{}`",
                    pkg_name,
                    pkg_ver,
                    &digest[..16.min(digest.len())],
                    pkg_dst.display()
                );
                ExitCode::SUCCESS
            }
        }
        "search" => {
            let query = args
                .get(1)
                .filter(|a| !a.starts_with('-'))
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let reg_spec = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone())
                .or_else(|| env::var("TAUT_REGISTRY").ok().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| default_registry_dir().to_string_lossy().to_string());
            let entries: Vec<serde_json::Value> = if reg_spec.starts_with("http://") || reg_spec.starts_with("https://") {
                let base = reg_spec.trim_end_matches('/');
                let idx_url = format!("{}/index.json", base);
                let token = taut_syntax::resolve_auth_token(base, None, false);
                match taut_syntax::http_request_with_auth("GET", &idx_url, None, None, token.as_deref()) {
                    Ok((200, body)) => serde_json::from_slice(&body).unwrap_or_default(),
                    Ok((code, _)) => {
                        eprintln!("error: HTTP registry `{}` returned status {}", idx_url, code);
                        return ExitCode::from(1);
                    }
                    Err(e) => {
                        eprintln!("error: failed to query HTTP registry `{}`: {}", idx_url, e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                let idx_path = PathBuf::from(&reg_spec).join("index.json");
                fs::read_to_string(&idx_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default()
            };
            let mut found = 0usize;
            for e in entries {
                let nm = e.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let ver = e.get("version").and_then(|v| v.as_str()).unwrap_or("");
                let dig = e.get("digest").and_then(|v| v.as_str()).unwrap_or("");
                let pth = e
                    .get("path")
                    .or_else(|| e.get("url"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if query.is_empty() || nm.to_ascii_lowercase().contains(&query) {
                    println!("  {:<24} {:<10} digest={}  src={}", nm, ver, &dig[..dig.len().min(16)], pth);
                    found += 1;
                }
            }
            if found == 0 {
                println!("No packages matching `{}` in registry `{}`.", query, reg_spec);
            }
            ExitCode::SUCCESS
        }
        "login" => {
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry" || w[0] == "--host")
                .map(|w| w[1].clone())
                .or_else(|| args.get(1).filter(|a| !a.starts_with('-')).cloned());
            let tok = args
                .windows(2)
                .find(|w| w[0] == "--token")
                .map(|w| w[1].clone())
                .or_else(|| env::var("TAUT_REGISTRY_TOKEN").ok());
            let (Some(scope), Some(token)) = (reg, tok) else {
                eprintln!("usage: taut pkg login --registry <url-or-host> --token <token>");
                return ExitCode::from(2);
            };
            match taut_syntax::save_credential(&scope, &token) {
                Ok(p) => {
                    println!("Saved credential for `{}` -> `{}` (mode 0600)", scope, p.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "logout" => {
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry" || w[0] == "--host")
                .map(|w| w[1].clone())
                .or_else(|| args.get(1).filter(|a| !a.starts_with('-')).cloned());
            let Some(scope) = reg else {
                eprintln!("usage: taut pkg logout --registry <url-or-host>");
                return ExitCode::from(2);
            };
            match taut_syntax::remove_credential(&scope) {
                Ok(true) => {
                    println!("Removed credential for `{}`", scope);
                    ExitCode::SUCCESS
                }
                Ok(false) => {
                    println!("No stored credential found for `{}`", scope);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "serve" => {
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| PathBuf::from(&w[1]))
                .unwrap_or_else(default_registry_dir);
            let addr = args
                .windows(2)
                .find(|w| w[0] == "--addr")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| "127.0.0.1:8787".to_string());
            let required_token = args
                .windows(2)
                .find(|w| w[0] == "--token")
                .map(|w| w[1].clone())
                .or_else(|| env::var("TAUT_REGISTRY_SERVER_TOKEN").ok().filter(|s| !s.trim().is_empty()));
            let _ = fs::create_dir_all(&reg);
            let listener = match std::net::TcpListener::bind(&addr) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: failed to bind registry server on `{}`: {}", addr, e);
                    return ExitCode::from(1);
                }
            };
            println!(
                "Taut HTTP Package Registry serving `{}` on http://{}{}",
                reg.display(),
                listener.local_addr().map(|a| a.to_string()).unwrap_or(addr),
                if required_token.is_some() { " (Bearer auth enabled)" } else { "" }
            );
            for stream in listener.incoming().flatten() {
                handle_registry_http_conn(stream, &reg, required_token.as_deref());
            }
            ExitCode::SUCCESS
        }
        "lock" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                match taut_syntax::generate_lockfile(&tdir) {
                    Ok((content, count)) => {
                        let lock_path = tdir.join("taut.lock");
                        if let Err(e) = fs::write(&lock_path, content) {
                            eprintln!("failed to write `{}`: {}", lock_path.display(), e);
                            return ExitCode::from(1);
                        }
                        println!("Locked {} package(s) -> `{}`", count, lock_path.display());
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "verify" => {
            let dir = PathBuf::from(args.get(1).map(|s| s.as_str()).unwrap_or("."));
            match taut_syntax::verify_lockfile(&dir) {
                Ok(count) => {
                    println!("PASS: verified {} locked package(s) in `{}`", count, dir.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{}", e);
                    ExitCode::from(1)
                }
            }
        }
        "tree" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                match taut_syntax::format_dep_tree(&tdir) {
                    Ok(tree) => print!("{}", tree),
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "update" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                let synced = match taut_syntax::sync_dependencies_with_options(
                    &tdir,
                    reg.as_deref(),
                    false,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                };
                match taut_syntax::generate_lockfile(&tdir) {
                    Ok((content, count)) => {
                        let lock_path = tdir.join("taut.lock");
                        if let Err(e) = fs::write(&lock_path, content) {
                            eprintln!("failed to write `{}`: {}", lock_path.display(), e);
                            return ExitCode::from(1);
                        }
                        println!(
                            "Updated {} dependency(ies) and locked {} package(s) -> `{}`",
                            synced.len(),
                            count,
                            lock_path.display()
                        );
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "audit" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let json_mode = args.iter().any(|a| a == "--json");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            let mut all_ok = true;
            let mut json_reports = Vec::new();
            for tdir in targets {
                match taut_syntax::audit_package(&tdir) {
                    Ok(rep) => {
                        if !rep.ok {
                            all_ok = false;
                        }
                        if json_mode {
                            json_reports.push(serde_json::json!({
                                "package": rep.package,
                                "version": rep.version,
                                "ok": rep.ok,
                                "dep_count": rep.dep_count,
                                "locked_count": rep.locked_count,
                                "warnings": rep.warnings,
                                "errors": rep.errors,
                            }));
                        } else {
                            let status = if rep.ok { "PASS" } else { "FAIL" };
                            println!(
                                "{}: {} v{} (deps={}, locked={}, warnings={}, errors={})",
                                status,
                                rep.package,
                                rep.version,
                                rep.dep_count,
                                rep.locked_count,
                                rep.warnings.len(),
                                rep.errors.len()
                            );
                            for w in &rep.warnings {
                                println!("  warn: {}", w);
                            }
                            for e in &rep.errors {
                                eprintln!("  error: {}", e);
                            }
                        }
                    }
                    Err(e) => {
                        all_ok = false;
                        if json_mode {
                            json_reports.push(serde_json::json!({
                                "package": tdir.display().to_string(),
                                "ok": false,
                                "errors": [e],
                            }));
                        } else {
                            eprintln!("FAIL: `{}`: {}", tdir.display(), e);
                        }
                    }
                }
            }
            if json_mode {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": all_ok,
                        "packages": json_reports,
                    }))
                    .unwrap_or_default()
                );
            }
            if all_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        "export-repo" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let out_base = args
                .windows(2)
                .find(|w| w[0] == "--out" || w[0] == "-o")
                .map(|w| PathBuf::from(&w[1]));
            let Some(out_root) = out_base else {
                eprintln!("usage: taut pkg export-repo [dir] [--workspace] --out <dest_dir>");
                return ExitCode::from(2);
            };
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                let dest = if workspace_mode {
                    let sub = tdir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("package");
                    out_root.join(sub)
                } else {
                    out_root.clone()
                };
                match taut_syntax::export_standalone_package_repo(&tdir, &dest) {
                    Ok((pkg_name, locked, digest)) => {
                        println!(
                            "Exported standalone repo `{}` (locked={}, sha256={}) -> `{}`",
                            pkg_name,
                            locked,
                            &digest[..16.min(digest.len())],
                            dest.display()
                        );
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "add" => {
            if args.len() < 2 {
                eprintln!("usage: taut pkg add <name> [--path <dir>] [--git <url> [--rev <r>]] [--version <v>] [--registry <url>] [--dir <pkg_dir>]");
                return ExitCode::from(2);
            }
            let dep_name = &args[1];
            let mut dep_path = String::new();
            let mut dep_git: Option<String> = None;
            let mut dep_rev: Option<String> = None;
            let mut dep_ver: Option<String> = None;
            let mut dep_reg: Option<String> = None;
            let mut pkg_dir = PathBuf::from(".");
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--path" if i + 1 < args.len() => {
                        dep_path = args[i + 1].clone();
                        i += 2;
                    }
                    "--git" if i + 1 < args.len() => {
                        dep_git = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--rev" if i + 1 < args.len() => {
                        dep_rev = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--version" if i + 1 < args.len() => {
                        dep_ver = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--registry" if i + 1 < args.len() => {
                        dep_reg = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--dir" if i + 1 < args.len() => {
                        pkg_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let toml_path = pkg_dir.join("taut.toml");
            let mut existing = fs::read_to_string(&toml_path).unwrap_or_default();
            let mut block = format!("\n[dependencies.{}]\n", dep_name);
            if !dep_path.is_empty() {
                block.push_str(&format!("path = \"{}\"\n", dep_path));
            }
            if let Some(g) = dep_git {
                block.push_str(&format!("git = \"{}\"\n", g));
            }
            if let Some(r) = dep_rev {
                block.push_str(&format!("rev = \"{}\"\n", r));
            }
            if let Some(v) = dep_ver {
                block.push_str(&format!("version = \"{}\"\n", v));
            }
            if let Some(reg) = dep_reg {
                block.push_str(&format!("registry = \"{}\"\n", reg));
            }
            existing.push_str(&block);
            if let Err(e) = fs::write(&toml_path, existing) {
                eprintln!("failed to update `{}`: {}", toml_path.display(), e);
                return ExitCode::from(1);
            }
            println!("Added dependency `{}` to `{}`", dep_name, toml_path.display());
            ExitCode::SUCCESS
        }
        "sync" => {
            let workspace_mode = args.iter().any(|a| a == "--workspace");
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let offline = args.iter().any(|a| a == "--offline");
            let targets: Vec<PathBuf> = if workspace_mode {
                match taut_syntax::resolve_workspace_member_dirs(&dir) {
                    Ok(ms) => ms,
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            } else {
                vec![dir]
            };
            for tdir in targets {
                match taut_syntax::sync_dependencies_with_options(&tdir, reg.as_deref(), offline) {
                    Ok(synced) => {
                        println!(
                            "Synced {} dependency(ies) in `{}`{}",
                            synced.len(),
                            tdir.display(),
                            if offline { " (offline)" } else { "" }
                        );
                        for (name, p) in synced {
                            println!("  {} -> {}", name, p.display());
                        }
                    }
                    Err(e) => {
                        eprintln!("error: {}", e);
                        return ExitCode::from(1);
                    }
                }
            }
            ExitCode::SUCCESS
        }
        "vendor" => {
            let dir = PathBuf::from(
                args.get(1)
                    .filter(|a| !a.starts_with('-'))
                    .map(|s| s.as_str())
                    .unwrap_or("."),
            );
            let reg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            match taut_syntax::vendor_dependencies(&dir, reg.as_deref()) {
                Ok(vendored) => {
                    println!("Vendored {} dependency(ies) into `{}`", vendored.len(), dir.join(".taut/deps").display());
                    for (name, p) in vendored {
                        println!("  {} -> {}", name, p.display());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "check" | "info" => {
            let dir = PathBuf::from(args.get(1).map(|s| s.as_str()).unwrap_or("."));
            let toml_path = dir.join("taut.toml");
            if !toml_path.exists() {
                eprintln!("error: missing `{}`", toml_path.display());
                return ExitCode::from(1);
            }
            match taut_syntax::format_dep_tree(&dir) {
                Ok(tree) => {
                    print!("{}", tree);
                    if dir.join("taut.lock").exists() {
                        match taut_syntax::verify_lockfile(&dir) {
                            Ok(count) => {
                                println!("PASS: manifest & {} locked dependency(ies) verified in `{}`", count, dir.display());
                                ExitCode::SUCCESS
                            }
                            Err(e) => {
                                eprintln!("lockfile mismatch: {}", e);
                                ExitCode::from(1)
                            }
                        }
                    } else {
                        println!("PASS: manifest valid in `{}` (run `taut pkg lock` to generate `taut.lock`)", dir.display());
                        ExitCode::SUCCESS
                    }
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        other => {
            eprintln!("unknown `taut pkg` command `{}` (expected init|lock|verify|tree|update|audit|export-repo|add|sync|vendor|publish|search|login|logout|serve|check|info)", other);
            ExitCode::from(2)
        }
    }
}

fn handle_registry_http_conn(
    mut stream: std::net::TcpStream,
    reg_dir: &Path,
    required_token: Option<&str>,
) {
    use std::io::{Read, Write};
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
    let Some(he) = header_end else {
        return;
    };
    let hdr_str = String::from_utf8_lossy(&buf[..he - 4]);
    let req_line = hdr_str.lines().next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");
    let body = &buf[he..buf.len().min(he + content_len)];

    let write_resp = |stream: &mut std::net::TcpStream, status: &str, ctype: &str, data: &[u8]| {
        let head = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            status,
            ctype,
            data.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(data);
        let _ = stream.flush();
    };

    if let Some(expected_tok) = required_token {
        let mut auth_ok = false;
        for line in hdr_str.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("authorization") {
                    if let Some(provided) = v.trim().strip_prefix("Bearer ") {
                        if provided.trim() == expected_tok {
                            auth_ok = true;
                        }
                    }
                }
            }
        }
        if !auth_ok {
            write_resp(&mut stream, "401 Unauthorized", "text/plain", b"Bearer token required");
            return;
        }
    }

    if method == "GET" && path == "/index.json" {
        let idx = fs::read(reg_dir.join("index.json")).unwrap_or_else(|_| b"[]".to_vec());
        write_resp(&mut stream, "200 OK", "application/json", &idx);
        return;
    }
    if let Some(rest) = path.strip_prefix("/packages/") {
        if let Some((pkg_name, pkg_ver)) = rest.split_once('/') {
            if pkg_name.contains("..") || pkg_ver.contains("..") || pkg_name.is_empty() || pkg_ver.is_empty() {
                write_resp(&mut stream, "400 Bad Request", "text/plain", b"invalid package path");
                return;
            }
            let bundle_path = reg_dir
                .join("bundles")
                .join(pkg_name)
                .join(format!("{}.json", pkg_ver));
            if method == "GET" {
                match fs::read(&bundle_path) {
                    Ok(bytes) => write_resp(&mut stream, "200 OK", "application/json", &bytes),
                    Err(_) => write_resp(&mut stream, "404 Not Found", "text/plain", b"not found"),
                }
                return;
            }
            if method == "PUT" || method == "POST" {
                let parsed: Result<serde_json::Value, _> = serde_json::from_slice(body);
                let Ok(val) = parsed else {
                    write_resp(&mut stream, "400 Bad Request", "text/plain", b"invalid json");
                    return;
                };
                let digest = val
                    .get("digest")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if let Some(p) = bundle_path.parent() {
                    let _ = fs::create_dir_all(p);
                }
                if fs::write(&bundle_path, body).is_err() {
                    write_resp(&mut stream, "500 Internal Server Error", "text/plain", b"write failed");
                    return;
                }
                let idx_path = reg_dir.join("index.json");
                let mut entries: Vec<serde_json::Value> = fs::read_to_string(&idx_path)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default();
                entries.retain(|e| {
                    !(e.get("name").and_then(|v| v.as_str()) == Some(pkg_name)
                        && e.get("version").and_then(|v| v.as_str()) == Some(pkg_ver))
                });
                entries.push(serde_json::json!({
                    "name": pkg_name,
                    "version": pkg_ver,
                    "digest": digest,
                    "url": format!("/packages/{}/{}", pkg_name, pkg_ver),
                }));
                let _ = fs::write(&idx_path, serde_json::to_string_pretty(&entries).unwrap());
                write_resp(&mut stream, "200 OK", "application/json", b"{\"ok\":true}");
                return;
            }
        }
    }
    write_resp(&mut stream, "404 Not Found", "text/plain", b"not found");
}

fn cmd_new(args: &[String]) -> ExitCode {
    let mut name_opt: Option<&str> = None;
    let mut template = "cli";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--template" | "-t" if i + 1 < args.len() => {
                template = args[i + 1].as_str();
                i += 2;
            }
            "--web" => {
                template = "web";
                i += 1;
            }
            "--lib" => {
                template = "lib";
                i += 1;
            }
            "--cli" => {
                template = "cli";
                i += 1;
            }
            "--gpui" => {
                template = "gpui";
                i += 1;
            }
            "--openui-web" => {
                template = "openui-web";
                i += 1;
            }
            "--tui" => {
                template = "tui";
                i += 1;
            }
            "--gpu" => {
                template = "gpu";
                i += 1;
            }
            s if !s.starts_with('-') && name_opt.is_none() => {
                name_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(name) = name_opt else {
        eprintln!("usage: taut new <project_dir> [--template cli|lib|web|gpui|openui-web|tui|gpu]");
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(name);
    let pkg_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("taut_app");
    if let Err(e) = fs::create_dir_all(&dir) {
        eprintln!("failed to create `{}`: {}", dir.display(), e);
        return ExitCode::from(1);
    }
    let manifest = format!(
        "[package]\nname = \"{}\"\nversion = \"0.1.0\"\n",
        pkg_name
    );
    let _ = fs::write(dir.join("taut.toml"), manifest);
    match template {
        "lib" => {
            let lib_src = format!(
                "// {} — Verified Taut Library\n\npub type Positive = Int where self > 0\n\npub pure fn add_pos(a Positive, b Positive) Positive {{\n    a + b\n}}\n",
                pkg_name
            );
            let test_src = "@test fn test_add_pos() {\n    assert add_pos(2, 3) == 5\n}\n";
            let _ = fs::write(dir.join("lib.taut"), lib_src);
            let _ = fs::write(dir.join("lib_test.taut"), test_src);
        }
        "web" => {
            let web_src = format!(
                "// {} — Taut Web Service\nimport \"std/web/app.taut\"\n\n@web.get(\"/health\")\npub pure fn health(ctx Context) HttpResponse {{\n    ctx.ok(\"ok\")\n}}\n\ngen!(mount_annotated_routes())\n\npub fn main() Int {{\n    let app = mount_routes(web_app_new())\n    let h = app.into_handler()\n    let req = HttpRequest {{ method = \"GET\", target = \"/health\", path = \"/health\", query = \"\", headers = [], body = \"\", keep_alive = true }}\n    h(req).status\n}}\n",
                pkg_name
            );
            let test_src = "@test fn test_health() {\n    assert main() == 200\n}\n";
            let _ = fs::write(dir.join("main.taut"), web_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        "gpui" => {
            let gpui_src = format!(
                "// {} — Native Apple Silicon Metal Desktop App (`taut-gpui`)\n// Build & run:\n//   taut build --c-src std/gpu/window/metal_window.m -o target/{} main.taut && ./target/{}\nimport \"std/core/types.taut\"\nimport \"std/ui/vdom.taut\"\nimport \"std/ui/openui.taut\"\nimport \"std/ui/layout.taut\"\nimport \"std/ui/scene.taut\"\nimport \"std/gpu/window/window.taut\"\n\npure fn push_q(inout buf List[Float32], q GpuQuad) {{\n    buf = push(buf, q.x)\n    buf = push(buf, q.y)\n    buf = push(buf, q.w)\n    buf = push(buf, q.h)\n    buf = push(buf, q.r)\n    buf = push(buf, q.g)\n    buf = push(buf, q.b)\n    buf = push(buf, q.a)\n    buf = push(buf, q.radius)\n    buf = push(buf, q.border_w)\n    buf = push(buf, q.br)\n    buf = push(buf, q.bg)\n}}\n\npub fn main() Int {{\n    let src = \"root = Card([hdr, row])\\nhdr = Header(\\\"{}\\\", \\\"Native Metal GPUI + R8 Glyph Atlas\\\")\\nrow = Row([m1, m2])\\nm1 = Metric(\\\"FPS\\\", \\\"120Hz\\\", \\\"VSync\\\")\\nm2 = Metric(\\\"Leaks\\\", \\\"0\\\", \\\"Perceus\\\")\\n\"\n    let doc = openui_parse_stream(src, true)\n    let vdom = openui_to_vdom(doc, ui_store_new())\n    let boxes = layout_vdom(vdom, 760.0, 440.0)\n    let scene = layout_to_scene(boxes, 760, 440)\n    let smoke = sys_env(\"TAUT_GUI_SMOKE\") == \"1\"\n    if !win_open(\"{}\", 760, 440, smoke) {{ return 1 }}\n    var qf List[Float32] = []\n    var i = 0\n    while i < len(scene.quads) {{\n        push_q(qf, scene.quads[i])\n        i += 1\n    }}\n    win_begin_text()\n    win_draw_text(\"{} — Ready on \" ++ win_gpu_name(), 32, 24, 18, true, 248, 250, 252)\n    if smoke {{\n        let _ = win_save_png(qf, len(scene.quads), 11, 17, 32, \"/tmp/{}_preview.png\")\n        return 0\n    }}\n    let _ = win_present(qf, len(scene.quads), 11, 17, 32)\n    var running = true\n    while running {{\n        let ev = win_poll_event(16)\n        if ev.kind == 3 || (ev.kind == 1 && (ev.a == 27 || ev.a == 113)) {{ running = false }}\n    }}\n    0\n}}\n",
                pkg_name, pkg_name, pkg_name, pkg_name, pkg_name, pkg_name, pkg_name
            );
            let _ = fs::write(dir.join("main.taut"), gpui_src);
        }
        "openui-web" => {
            let wasm_src = format!(
                "// {} — OpenUI + Wasm32 Surgical VDOM Kernel\n// Build:\n//   taut build --target wasm32 --emit-mjs dist/app.mjs -o dist/app.wasm main.taut\nimport \"std/core/types.taut\"\nimport \"std/ui/vdom.taut\"\nimport \"std/ui/openui.taut\"\n\n@ffi.export\npub pure fn render_openui_html(src Text, value Text) Text {{\n    let doc = openui_parse_stream(src, true)\n    let store = ui_store_set(ui_store_new(), \"val\", value)\n    vnode_to_html(openui_to_vdom(doc, store))\n}}\n\n@ffi.export\npub pure fn diff_openui_json(src Text, old_val Text, new_val Text) Text {{\n    let doc = openui_parse_stream(src, true)\n    let t1 = openui_to_vdom(doc, ui_store_set(ui_store_new(), \"val\", old_val))\n    let t2 = openui_to_vdom(doc, ui_store_set(ui_store_new(), \"val\", new_val))\n    patches_to_json(diff_vdom(t1, t2))\n}}\n\npub fn main() Int {{ 0 }}\n",
                pkg_name
            );
            let html_src = format!(
                "<!doctype html>\n<html><head><meta charset=\"utf-8\"/><title>{} — Taut OpenUI Web</title></head>\n<body style=\"background:#0b1120;color:#e2e8f0;font-family:system-ui;padding:24px\">\n<h1>{} (Taut Wasm32 OpenUI)</h1>\n<div id=\"app\">Build with <code>taut build --target wasm32 --emit-mjs dist/app.mjs -o dist/app.wasm main.taut</code></div>\n<script type=\"module\">\nimport {{ loadTautWasm }} from './dist/app.mjs';\nconst api = await loadTautWasm(await (await fetch('./dist/app.wasm')).arrayBuffer());\nconst src = 'root = Card([hdr, m1])\\nhdr = Header(\"{}\", \"Wasm32 ESM Bridge\")\\nm1 = Metric(\"Live\", $val, \"+100%\")\\n';\ndocument.getElementById('app').innerHTML = api.render_openui_html(src, '42');\n</script>\n</body></html>\n",
                pkg_name, pkg_name, pkg_name
            );
            let _ = fs::write(dir.join("main.taut"), wasm_src);
            let _ = fs::write(dir.join("index.html"), html_src);
        }
        "tui" => {
            let tui_src = format!(
                "// {} — Verified Double-Buffered ANSI TUI App\nimport \"std/core/types.taut\"\nimport \"std/ui/vdom.taut\"\nimport \"std/ui/openui.taut\"\nimport \"std/ui/tui.taut\"\n\npub fn main() Int {{\n    let src = \"root = Card([hdr, row])\\nhdr = Header(\\\"{}\\\", \\\"OpenUI -> VDOM -> Double-Buffered TUI\\\")\\nrow = Row([m1, m2])\\nm1 = Metric(\\\"Status\\\", $status, \\\"OK\\\")\\nm2 = Metric(\\\"Leaks\\\", \\\"0\\\", \\\"Perceus\\\")\\n\"\n    let doc = openui_parse_stream(src, true)\n    let b1 = render_vdom_to_tui(openui_to_vdom(doc, ui_store_set(ui_store_new(), \"status\", \"BOOT\")), 64, 14)\n    let b2 = render_vdom_to_tui(openui_to_vdom(doc, ui_store_set(ui_store_new(), \"status\", \"LIVE\")), 64, 14)\n    let diff = tui_diff_ansi(b1, b2)\n    println(tui_buffer_to_plain_text(b2))\n    println(\"ANSI minimal diff bytes = \" ++ int_to_text(len(diff)))\n    0\n}}\n",
                pkg_name, pkg_name
            );
            let test_src = "@test fn test_tui_main() {\n    assert main() == 0\n}\n";
            let _ = fs::write(dir.join("main.taut"), tui_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        "gpu" => {
            let gpu_src = format!(
                "// {} — Single-Source Declarative GPU Compute App (`@gpu.kernel` + `@gpu.graph`)\n// Emit MSL + WGSL + Browser WebGPU ESM:\n//   taut build --emit-msl dist/kernels.metal --emit-wgsl dist/kernels.wgsl --emit-webgpu dist/gpu.mjs -o target/{} main.taut\n\n@gpu.struct\npub record ScaleParams {{\n    n    UInt32\n    gain Float32\n}}\n\n@gpu.kernel(\"elementwise\")\npub pure fn scale_bias(x List[Float32], bias List[Float32], inout out List[Float32], total UInt32) {{\n    let i = gpu_global_id_x() as Int\n    if i < (total as Int) {{\n        out[i] = x[i] + bias[i]\n    }}\n}}\n\n@gpu.kernel(\"elementwise\")\npub pure fn relu_clamp(x List[Float32], inout out List[Float32], total UInt32) {{\n    let i = gpu_global_id_x() as Int\n    if i < (total as Int) {{\n        let v = x[i]\n        out[i] = if v > (0.0 as Float32) {{ v }} else {{ 0.0 as Float32 }}\n    }}\n}}\n\n@gpu.graph\npub pure fn fused_pipeline(x List[Float32], bias List[Float32], total UInt32) List[Float32] {{\n    var biased List[Float32] = list_filled(16, 0.0 as Float32)\n    var out List[Float32] = list_filled(16, 0.0 as Float32)\n    scale_bias(x, bias, biased, total)\n    relu_clamp(biased, out, total)\n    out\n}}\n\npub fn main() Int {{\n    let _ = sys_write_stdout(\"{}: verified @gpu.kernel (E0842/E0843) & fused @gpu.graph ready for MSL/WGSL/WebGPU!\\n\")\n    0\n}}\n",
                pkg_name, pkg_name, pkg_name
            );
            let test_src = "@test fn test_gpu_main() {\n    assert main() == 0\n}\n";
            let _ = fs::write(dir.join("main.taut"), gpu_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        "cli" => {
            let cli_src = format!(
                "// {} — Verified Taut CLI Application\n\npub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI\n\npub pure fn clamp_score(x Range[0, 100]) Range[0, 200] {{\n    x * 2\n}}\n\npub fn main() Int {{\n    clamp_score(21)\n}}\n",
                pkg_name
            );
            let test_src = "@test fn test_clamp_score() {\n    assert clamp_score(21) == 42\n}\n";
            let _ = fs::write(dir.join("main.taut"), cli_src);
            let _ = fs::write(dir.join("main_test.taut"), test_src);
        }
        other => {
            eprintln!("unknown template `{}` (expected cli|lib|web|gpui|openui-web|tui|gpu)", other);
            return ExitCode::from(2);
        }
    }
    println!("Created Taut `{}` project -> `{}`", template, dir.display());
    ExitCode::SUCCESS
}

fn cmd_doc(args: &[String]) -> ExitCode {
    let mut target_opt: Option<&str> = None;
    let mut out_dir = PathBuf::from("target/taut-doc");
    let mut format = "both";
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--format" if i + 1 < args.len() => {
                format = args[i + 1].as_str();
                i += 2;
            }
            s if !s.starts_with('-') && target_opt.is_none() => {
                target_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(target) = target_opt else {
        eprintln!("usage: taut doc <file.taut|pkg_dir> [-o <out_dir>] [--format md|html|both]");
        return ExitCode::from(2);
    };
    let prog = match load_and_parse(target) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create `{}`: {}", out_dir.display(), e);
        return ExitCode::from(1);
    }

    let target_canon = fs::canonicalize(target)
        .unwrap_or_else(|_| PathBuf::from(target))
        .to_string_lossy()
        .to_string();
    let target_fid: Option<u32> = prog
        .source_files
        .iter()
        .position(|sf| sf == &target_canon)
        .map(|idx| idx as u32);

    let mut md = format!("# Taut API Reference — `{}`\n\n", target);
    let mut html_items = String::new();
    let mut count = 0usize;
    for item in &prog.items {
        let fid = match item {
            Item::TypeAlias(d) => d.span.file_id,
            Item::Record(d) => d.span.file_id,
            Item::Enum(d) => d.span.file_id,
            Item::Interface(d) => d.span.file_id,
            Item::Fn(d) => d.span.file_id,
            _ => 0,
        };
        if let Some(tfid) = target_fid {
            if fid != tfid {
                continue;
            }
        }
        match item {
            Item::TypeAlias(ta) if ta.is_pub => {
                count += 1;
                let sig = format!("pub type {} = {}", ta.name, ta.base.display_name());
                md.push_str(&format!("### `{}`\n\n", sig));
                html_items.push_str(&format!("<section class='item'><h3><code>{}</code></h3><span class='badge'>type</span></section>\n", sig));
            }
            Item::Record(r) if r.is_pub => {
                count += 1;
                md.push_str(&format!("### `pub record {}`\n", r.name));
                let mut fields_html = String::new();
                for fl in &r.fields {
                    md.push_str(&format!("- `{}`: `{}`\n", fl.name, fl.ty.display_name()));
                    fields_html.push_str(&format!("<li><code>{}</code>: <code>{}</code></li>", fl.name, fl.ty.display_name()));
                }
                md.push('\n');
                html_items.push_str(&format!("<section class='item'><h3><code>pub record {}</code></h3><span class='badge'>record</span><ul>{}</ul></section>\n", r.name, fields_html));
            }
            Item::Enum(e) if e.is_pub => {
                count += 1;
                let vars: Vec<String> = e.variants.iter().map(|v| v.name.clone()).collect();
                md.push_str(&format!("### `pub enum {}`\nVariants: `{}`\n\n", e.name, vars.join(" | ")));
                html_items.push_str(&format!("<section class='item'><h3><code>pub enum {}</code></h3><span class='badge'>enum</span><p>Variants: <code>{}</code></p></section>\n", e.name, vars.join(" | ")));
            }
            Item::Interface(iface) if iface.is_pub => {
                count += 1;
                md.push_str(&format!("### `pub interface {}`\n\n", iface.name));
                html_items.push_str(&format!("<section class='item'><h3><code>pub interface {}</code></h3><span class='badge'>interface</span></section>\n", iface.name));
            }
            Item::Fn(f) if f.is_pub && !f.is_test => {
                count += 1;
                let ps: Vec<String> = f.params.iter().map(|p| format!("{} {}", p.name, p.ty.display_name())).collect();
                let rt = f.ret_ty.as_ref().map(|t| format!(" {}", t.display_name())).unwrap_or_default();
                let effs = f.declared_effects();
                let eff_str = if effs.is_empty() { String::new() } else { format!(" / {}", effs.join(", ")) };
                let prefix = if f.is_pure { "pub pure fn" } else if f.is_async { "pub async fn" } else { "pub fn" };
                let sig = format!("{} {}({}){}{}", prefix, f.name, ps.join(", "), rt, eff_str);
                md.push_str(&format!("### `{}`\n\n", sig));
                html_items.push_str(&format!("<section class='item'><h3><code>{}</code></h3><span class='badge'>fn</span></section>\n", sig));
            }
            _ => {}
        }
    }
    if format == "md" || format == "both" {
        let _ = fs::write(out_dir.join("API.md"), &md);
    }
    if format == "html" || format == "both" {
        let html = format!(
            "<!doctype html><html><head><meta charset='utf-8'><title>Taut Docs: {}</title><style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}}h1{{color:#38bdf8}}.item{{background:#1e293b;border-radius:10px;padding:1rem 1.2rem;margin:1rem 0;border:1px solid #334155}}.badge{{display:inline-block;background:#0284c7;color:#fff;font-size:.75rem;padding:2px 8px;border-radius:999px;margin-bottom:.4rem}}code{{color:#f8fafc}}</style></head><body><h1>Taut API Reference: {}</h1>{}</body></html>",
            target, target, html_items
        );
        let _ = fs::write(out_dir.join("index.html"), html);
    }
    println!("Generated Taut API docs ({} public item(s)) -> `{}`", count, out_dir.display());
    ExitCode::SUCCESS
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let mut file_opt: Option<&str> = None;
    let mut iters = 5usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(5).max(1);
                i += 2;
            }
            s if !s.starts_with('-') && file_opt.is_none() => {
                file_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let Some(file) = file_opt else {
        eprintln!("usage: taut bench <file.taut> [--iters <N>]");
        return ExitCode::from(2);
    };
    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let (report, _cache_hit) = verify_program_cached(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`", file);
        return ExitCode::from(1);
    }
    let bin = std::env::temp_dir().join(format!("taut_bench_{}", std::process::id()));
    let mut opts = taut_codegen::llvm_aot::BuildOptions::default();
    opts.apply_verified_mir(&report.mir);
    let ssa_mir = taut_mir::lower_program_to_ssa_mir(&prog, &report.mir.to_mir_hints());
    opts.apply_ssa_mir(&ssa_mir);
    let art = match taut_codegen::llvm_aot::compile_with_options(&prog, &bin, &opts) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("benchmark build failed: {}", e);
            return ExitCode::from(1);
        }
    };
    // 1 warmup + `iters` measured runs
    let _ = std::process::Command::new(&bin).output();
    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let out = std::process::Command::new(&bin).output();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        match out {
            Ok(o) if o.status.success() => samples_ms.push(ms),
            Ok(o) => {
                eprintln!("benchmark exited with {:?}: {}", o.status, String::from_utf8_lossy(&o.stderr));
                let _ = fs::remove_file(&bin);
                return ExitCode::from(1);
            }
            Err(e) => {
                eprintln!("benchmark failed to execute: {}", e);
                let _ = fs::remove_file(&bin);
                return ExitCode::from(1);
            }
        }
    }
    let _ = fs::remove_file(&bin);
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = samples_ms[samples_ms.len() / 2];
    let min_ms = samples_ms[0];
    let max_ms = *samples_ms.last().unwrap();
    println!(
        "BENCH `{}` ({} iters, LLVM -O3, {:.1} KB, {} proofs): median={:.2}ms min={:.2}ms max={:.2}ms",
        file,
        iters,
        art.binary_bytes as f64 / 1024.0,
        report.proofs.len(),
        median,
        min_ms,
        max_ms
    );
    ExitCode::SUCCESS
}

fn format_taut_source(src: &str) -> String {
    taut_syntax::format_taut_source(src)
}

fn collect_fmt_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| format!("error reading dir `{}`: {}", path.display(), e))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(
                name,
                ".git" | "target" | ".taut-cache" | ".tenon-cache" | "node_modules" | ".venv"
            ) {
                continue;
            }
            if p.is_dir() {
                collect_fmt_files(&p, out)?;
            } else if p.extension().and_then(|e| e.to_str()) == Some("taut") {
                out.push(p);
            }
        }
        return Ok(());
    }
    Err(format!("path `{}` does not exist", path.display()))
}

fn cmd_fmt(args: &[String]) -> ExitCode {
    let check_only = args.iter().any(|a| a == "--check");
    let raw_paths: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if raw_paths.is_empty() {
        eprintln!("usage: taut fmt <file-or-dir>... [--check]");
        return ExitCode::from(2);
    }
    let mut files = Vec::new();
    for raw in raw_paths {
        if let Err(e) = collect_fmt_files(Path::new(raw), &mut files) {
            eprintln!("{}", e);
            return ExitCode::from(1);
        }
    }
    let mut dirty = false;
    for file in files {
        let src = match fs::read_to_string(&file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error reading `{}`: {}", file.display(), e);
                return ExitCode::from(1);
            }
        };
        if let Err(e) = taut_syntax::parse(&src) {
            eprintln!("syntax error in `{}`: {}", file.display(), e);
            return ExitCode::from(1);
        }
        let formatted = format_taut_source(&src);
        if formatted != src {
            if check_only {
                eprintln!("would reformat `{}`", file.display());
                dirty = true;
            } else {
                if let Err(e) = fs::write(&file, &formatted) {
                    eprintln!("error writing `{}`: {}", file.display(), e);
                    return ExitCode::from(1);
                }
                println!("Formatted `{}`", file.display());
            }
        }
    }
    if dirty {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod pkg_registry_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    static PKG_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn step7_http_and_git_remote_package_registry() {
        let _pkg_lock = PKG_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("taut_step7_pkg_reg_{}", pid));
        let _ = fs::remove_dir_all(&root);
        let reg_dir = root.join("registry");
        let cache_dir = root.join("cache");
        let pub_pkg = root.join("reg_math");
        let git_pkg = root.join("git_util_repo");
        let app_dir = root.join("consumer_app");
        fs::create_dir_all(&reg_dir).unwrap();
        fs::create_dir_all(&pub_pkg).unwrap();
        fs::create_dir_all(&git_pkg).unwrap();
        fs::create_dir_all(&app_dir).unwrap();

        // 1. Start live local HTTP package registry server
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind http registry");
        let addr = listener.local_addr().unwrap();
        let reg_url = format!("http://{}", addr);
        let _ = listener.set_nonblocking(true);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let reg_bg = reg_dir.clone();
        let server = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_registry_http_conn(stream, &reg_bg, None);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        // 2. Create and publish `reg_math@1.2.0` to HTTP registry
        fs::write(
            pub_pkg.join("taut.toml"),
            "[package]\nname = \"reg_math\"\nversion = \"1.2.0\"\n",
        )
        .unwrap();
        fs::write(
            pub_pkg.join("math.taut"),
            "pub pure fn add_hundred(x Int) Int { x + 100 }\n",
        )
        .unwrap();
        let pub_rc = cmd_pkg(&[
            "publish".into(),
            pub_pkg.to_string_lossy().into_owned(),
            "--registry".into(),
            reg_url.clone(),
        ]);
        assert_eq!(pub_rc, ExitCode::SUCCESS, "HTTP publish failed");

        let search_rc = cmd_pkg(&[
            "search".into(),
            "reg_math".into(),
            "--registry".into(),
            reg_url.clone(),
        ]);
        assert_eq!(search_rc, ExitCode::SUCCESS, "HTTP search failed");

        // 3. Create real local Git repo with 2 commits; pin app to commit 1 (non-HEAD!)
        fs::write(
            git_pkg.join("taut.toml"),
            "[package]\nname = \"git_util\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            git_pkg.join("util.taut"),
            "pub pure fn base_val() Int { 10 }\n",
        )
        .unwrap();
        let run_git = |args: &[&str]| -> String {
            let out = std::process::Command::new("git")
                .current_dir(&git_pkg)
                .env("GIT_AUTHOR_NAME", "Taut Test")
                .env("GIT_AUTHOR_EMAIL", "test@taut.local")
                .env("GIT_COMMITTER_NAME", "Taut Test")
                .env("GIT_COMMITTER_EMAIL", "test@taut.local")
                .args(args)
                .output()
                .expect("run git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).trim().to_string()
        };
        run_git(&["init", "-b", "main"]);
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "v1"]);
        let rev1 = run_git(&["rev-parse", "HEAD"]);
        // Commit 2 changes return value to 999 so pinning rev1 proves exact checkout!
        fs::write(
            git_pkg.join("util.taut"),
            "pub pure fn base_val() Int { 999 }\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "v2"]);

        // 4. Create consumer_app depending on BOTH HTTP registry dep & pinned Git dep
        fs::write(
            app_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"consumer_app\"\nversion = \"0.1.0\"\n\n[dependencies.reg_math]\nversion = \"^1.0.0\"\nregistry = \"{}\"\n\n[dependencies.git_util]\ngit = \"{}\"\nrev = \"{}\"\n",
                reg_url,
                git_pkg.display(),
                rev1
            ),
        )
        .unwrap();
        fs::write(
            app_dir.join("main.taut"),
            "import reg_math\nimport git_util\n\npub fn main() Int {\n    reg_math.add_hundred(git_util.base_val())\n}\n",
        )
        .unwrap();

        // Sync both remote deps into isolated cache dir
        // Safety: test-scoped cache env var
        let prev_cache = env::var("TAUT_CACHE_DIR").ok();
        unsafe { env::set_var("TAUT_CACHE_DIR", &cache_dir); }

        let synced = taut_syntax::sync_all_dependencies(&app_dir, Some(&reg_url))
            .expect("sync HTTP + git dependencies");
        assert_eq!(synced.len(), 2, "expected 2 synced deps: {:?}", synced);

        // Lock & verify lockfile
        let (lock_txt, lock_cnt) = taut_syntax::generate_lockfile(&app_dir).expect("generate lockfile");
        assert_eq!(lock_cnt, 3, "consumer_app + reg_math + git_util");
        fs::write(app_dir.join("taut.lock"), &lock_txt).unwrap();
        assert_eq!(taut_syntax::verify_lockfile(&app_dir).unwrap(), 3);

        // Load, formally verify, JIT, and verify exact result `10 + 100 == 110`!
        let prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load consumer_app with remote deps");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "consumer_app verify failed: {:?}", rep.diagnostics);
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT consumer_app");
        assert_eq!(jit.call_0("main").unwrap(), 110);

        // Tamper with synced registry dependency -> verify_lockfile MUST Fail-Closed!
        let reg_cached_math = synced
            .iter()
            .find(|(n, _)| n == "reg_math")
            .unwrap()
            .1
            .join("math.taut");
        fs::write(&reg_cached_math, "pub pure fn add_hundred(x Int) Int { x + 9999 }\n").unwrap();
        assert!(
            taut_syntax::verify_lockfile(&app_dir).is_err(),
            "tampered registry package MUST fail lockfile SHA-256 verification"
        );

        // Restore env & shut down server
        match prev_cache {
            Some(v) => unsafe { env::set_var("TAUT_CACHE_DIR", v); },
            None => unsafe { env::remove_var("TAUT_CACHE_DIR"); },
        }
        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn pkg_private_auth_transitive_semver_conflict_patch_and_vendor() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let _pkg_lock = PKG_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!(
            "taut_pkg_private_e2e_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let reg_dir = root.join("private_reg");
        let cache_dir = root.join("cache");
        let creds_file = root.join("credentials.toml");
        fs::create_dir_all(&reg_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let prev_cache = env::var("TAUT_CACHE_DIR").ok();
        let prev_creds = env::var("TAUT_CREDENTIALS_FILE").ok();
        let prev_tok = env::var("TAUT_REGISTRY_TOKEN").ok();
        unsafe {
            env::set_var("TAUT_CACHE_DIR", &cache_dir);
            env::set_var("TAUT_CREDENTIALS_FILE", &creds_file);
            env::remove_var("TAUT_REGISTRY_TOKEN");
        }

        // 1. Start authenticated private HTTP registry (Bearer token required!)
        let secret_token = "corp_secret_tok_987654";
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind private reg");
        let addr = listener.local_addr().unwrap();
        let reg_url = format!("http://{}", addr);
        let _ = listener.set_nonblocking(true);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let reg_bg = reg_dir.clone();
        let tok_bg = secret_token.to_string();
        let server = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        handle_registry_http_conn(stream, &reg_bg, Some(&tok_bg));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        // 2. Create pkg_c@1.9.0, pkg_c@1.10.0 (with companion .c file!), pkg_c@2.0.0, and private guard test
        let pkg_c_19 = root.join("src_c_19");
        let pkg_c_110 = root.join("src_c_110");
        let pkg_c_20 = root.join("src_c_20");
        let pkg_priv = root.join("src_priv");
        for d in [&pkg_c_19, &pkg_c_110, &pkg_c_20, &pkg_priv] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(pkg_c_19.join("taut.toml"), "[package]\nname = \"pkg_c\"\nversion = \"1.9.0\"\n").unwrap();
        fs::write(pkg_c_19.join("c.taut"), "pub pure fn c_ver() Int { 19 }\n").unwrap();

        fs::write(
            pkg_c_110.join("taut.toml"),
            format!(
                "[package]\nname = \"pkg_c\"\nversion = \"1.10.0\"\nprivate = true\npublish_registries = [\"corp\"]\n\n[registries.corp]\nurl = \"{}\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(pkg_c_110.join("c.taut"), "pub pure fn c_ver() Int { 110 }\n").unwrap();
        fs::write(pkg_c_110.join("native_helper.c"), "int c_native_magic(void) { return 777; }\n").unwrap();

        fs::write(pkg_c_20.join("taut.toml"), "[package]\nname = \"pkg_c\"\nversion = \"2.0.0\"\n").unwrap();
        fs::write(pkg_c_20.join("c.taut"), "pub pure fn c_ver() Int { 200 }\n").unwrap();

        fs::write(pkg_priv.join("taut.toml"), "[package]\nname = \"secret_only\"\nversion = \"0.1.0\"\nprivate = true\n").unwrap();
        fs::write(pkg_priv.join("s.taut"), "pub pure fn s() Int { 1 }\n").unwrap();

        // 2a. Unauthenticated publish MUST fail (401 Unauthorized)
        assert_ne!(
            cmd_pkg(&["publish".into(), pkg_c_19.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS,
            "unauthenticated publish to private registry MUST fail"
        );

        // 2b. Login via `taut pkg login` -> stores 0600 token in credentials.toml
        assert_eq!(
            cmd_pkg(&["login".into(), "--registry".into(), reg_url.clone(), "--token".into(), secret_token.into()]),
            ExitCode::SUCCESS
        );

        // 2c. Private package without allow-listed registry MUST be blocked from accidental publish!
        assert_ne!(
            cmd_pkg(&["publish".into(), pkg_priv.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS,
            "private=true package MUST be blocked unless allow-listed or --allow-private"
        );

        // 2d. Publish pkg_c@1.9.0, pkg_c@1.10.0 (via named `corp` allow-list!), pkg_c@2.0.0
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_c_19.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS
        );
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_c_110.to_string_lossy().into_owned(), "--registry".into(), "corp".into()]),
            ExitCode::SUCCESS
        );
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_c_20.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS
        );

        // 3. Publish pkg_b@1.0.0 depending transitively on pkg_c ^1.0.0
        let pkg_b = root.join("src_b");
        fs::create_dir_all(&pkg_b).unwrap();
        fs::write(
            pkg_b.join("taut.toml"),
            format!(
                "[package]\nname = \"pkg_b\"\nversion = \"1.0.0\"\n\n[dependencies.pkg_c]\nversion = \"^1.0.0\"\nregistry = \"{}\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(
            pkg_b.join("b.taut"),
            "import pkg_c\npub pure fn from_b() Int { pkg_c.c_ver() + 1 }\n",
        )
        .unwrap();
        assert_eq!(
            cmd_pkg(&["publish".into(), pkg_b.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS
        );

        // 4. Consumer app depends ONLY on pkg_b (via named `[registries.corp]`) -> transitive sync pulls pkg_b@1.0.0 AND pkg_c@1.10.0 (> 1.9.0!) + companion .c file!
        let app_dir = root.join("app_transitive");
        fs::create_dir_all(&app_dir).unwrap();
        fs::write(
            app_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"app_transitive\"\nversion = \"0.1.0\"\n\n[registries.corp]\nurl = \"{}\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"corp\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(
            app_dir.join("main.taut"),
            "import pkg_b\npub fn main() Int { pkg_b.from_b() }\n",
        )
        .unwrap();

        let synced = taut_syntax::sync_dependencies_with_options(&app_dir, None, false)
            .expect("transitive private sync failed");
        assert_eq!(synced.len(), 2, "expected pkg_b + transitive pkg_c: {:?}", synced);
        let c_synced_dir = synced.iter().find(|(n, _)| n == "pkg_c").unwrap().1.clone();
        assert!(
            c_synced_dir.to_string_lossy().contains("1.10.0"),
            "SemVer must select 1.10.0 over 1.9.0, got {:?}",
            c_synced_dir
        );
        assert!(
            c_synced_dir.join("native_helper.c").is_file(),
            "companion FFI .c file must be packed & unpacked with registry bundle"
        );

        // Lockfile captures full 3-package transitive graph!
        let (lock_txt, lock_cnt) = taut_syntax::generate_lockfile(&app_dir).expect("lockfile");
        assert_eq!(lock_cnt, 3, "expected app + pkg_b + pkg_c in lockfile:\n{}", lock_txt);
        fs::write(app_dir.join("taut.lock"), &lock_txt).unwrap();
        assert_eq!(taut_syntax::verify_lockfile(&app_dir).unwrap(), 3);

        // Compile & JIT -> must return 110 + 1 = 111 (proving 1.10.0 was loaded transitively!)
        let prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load transitive app");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        let jit = taut_codegen::JitProgram::compile(&prog).expect("JIT transitive app");
        assert_eq!(jit.call_0("main").unwrap(), 111);

        // 5. Vendor + Offline sync works without network!
        let vendored = taut_syntax::vendor_dependencies(&app_dir, None).expect("vendor deps");
        assert_eq!(vendored.len(), 2);
        assert!(app_dir.join(".taut/deps/pkg_c/native_helper.c").is_file());
        taut_syntax::sync_dependencies_with_options(&app_dir, None, true)
            .expect("offline sync must succeed with vendored deps");

        // 6. Diamond SemVer conflict (`pkg_b` needs `pkg_c ^1.0.0`, `app_conflict` needs `pkg_c ^2.0.0`) -> MUST fail fast!
        let conflict_dir = root.join("app_conflict");
        fs::create_dir_all(&conflict_dir).unwrap();
        fs::write(
            conflict_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"app_conflict\"\nversion = \"0.1.0\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"{0}\"\n\n[dependencies.pkg_c]\nversion = \"^2.0.0\"\nregistry = \"{0}\"\n",
                reg_url
            ),
        )
        .unwrap();
        let conflict_err = taut_syntax::sync_dependencies_with_options(&conflict_dir, None, false)
            .expect_err("diamond SemVer conflict MUST error");
        assert!(
            conflict_err.contains("conflict"),
            "expected diamond conflict diagnostic, got: {}",
            conflict_err
        );

        // 7. Root `[patch.pkg_c]` cleanly overrides transitive `pkg_c` without touching `pkg_b`!
        let patch_c = root.join("local_patch_c");
        fs::create_dir_all(&patch_c).unwrap();
        fs::write(patch_c.join("taut.toml"), "[package]\nname = \"pkg_c\"\nversion = \"1.10.1\"\n").unwrap();
        fs::write(patch_c.join("c.taut"), "pub pure fn c_ver() Int { 500 }\n").unwrap();
        fs::write(
            app_dir.join("taut.toml"),
            format!(
                "[package]\nname = \"app_transitive\"\nversion = \"0.1.0\"\n\n[registries.corp]\nurl = \"{}\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"corp\"\n\n[patch.pkg_c]\npath = \"../local_patch_c\"\n",
                reg_url
            ),
        )
        .unwrap();
        let patched_prog = taut_syntax::load_package(&app_dir.join("main.taut"), taut_syntax::LoadMode::Production)
            .expect("load patched app");
        let patched_jit = taut_codegen::JitProgram::compile(&patched_prog).expect("JIT patched app");
        assert_eq!(patched_jit.call_0("main").unwrap(), 501, "[patch.pkg_c] must override transitive dep");

        // Logout & restore env
        assert_eq!(cmd_pkg(&["logout".into(), "--registry".into(), reg_url.clone()]), ExitCode::SUCCESS);
        match prev_cache {
            Some(v) => unsafe { env::set_var("TAUT_CACHE_DIR", v); },
            None => unsafe { env::remove_var("TAUT_CACHE_DIR"); },
        }
        match prev_creds {
            Some(v) => unsafe { env::set_var("TAUT_CREDENTIALS_FILE", v); },
            None => unsafe { env::remove_var("TAUT_CREDENTIALS_FILE"); },
        }
        match prev_tok {
            Some(v) => unsafe { env::set_var("TAUT_REGISTRY_TOKEN", v); },
            None => unsafe { env::remove_var("TAUT_REGISTRY_TOKEN"); },
        }
        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = fs::remove_dir_all(&root);
    }
}
