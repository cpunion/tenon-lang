mod llm;
mod lsp;

use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use tenon_codegen::JitProgram;
use tenon_dist::agent::TenonAgentRuntime;
use tenon_dist::agent_tools::AgentToolkit;
use tenon_dist::authority::{AuthorityStore, ExecSlice};
use tenon_dist::openai_responses::OpenAIResponsesConfig;
use tenon_dist::run_distributed_qualification;
use tenon_dist::server::{serve_http, serve_http_with_options};
use tenon_dist::sync_kernel::UniversalSyncKernel;
use tenon_dist::worker::{http_rpc, run_external_worker};
use tenon_syntax::{Item, discover_test_packages, load_program_for_test, load_program_with_imports};
use tenon_verify::{
    ProofTier, check_evolution, check_program, check_program_protocols, export_program_tla_specs,
    export_tla_specs, run_all_protocol_checks, verify_runtime_trace,
};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

#[tokio::main]
async fn main() -> ExitCode {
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
        "serve" => cmd_serve(&args[2..]).await,
        "authority" => cmd_authority(&args[2..]).await,
        "worker" => cmd_worker(&args[2..]).await,
        "cluster-demo" => cmd_cluster_demo(&args[2..]).await,
        "agent" => cmd_agent(&args[2..]).await,
        "build" => cmd_build_aot(&args[2..]),
        "targets" => cmd_targets(&args[2..]),
        "build-wasm" => cmd_build_wasm(&args[2..]),
        "verify-proofs" => cmd_verify_proofs(&args[2..]),
        "pkg" => cmd_pkg(&args[2..]),
        "cache" => cmd_cache(&args[2..]),
        "new" => cmd_new(&args[2..]),
        "doc" => cmd_doc(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "llm" => llm::cmd_llm(&args[2..]).await,
        "fmt" => cmd_fmt(&args[2..]),
        "bindgen" => cmd_bindgen(&args[2..]),
        "lsp" => lsp::run_lsp_stdio(),
        "-h" | "--help" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown subcommand `{}`", other);
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!(
        r#"tenon — Verified Systems, Web & Distributed Application Language

USAGE:
  tenon check <file.tn> [--json] [--profile-proofs] [--emit-proofs <dir>] [--emit-repro-test <out.tn>]
                                                  Run L0 + L1 (Z3) Fail-Closed verification & Protocol Solver
  tenon verify-proofs <dir> [--solver z3|cvc5|auto]
                                                  Independently audit exported SMT-LIB2 proof certificates
  tenon run <file.tn>                             Verify and execute `main()` via Cranelift native JIT
  tenon test [file.tn|pkg_dir] [--filter <substr>] [-r|--recursive] [--no-leak-check]
                                                  Verify and run `test fn` tests with per-test Perceus zero-leak checks
  tenon build <file.tn> -o <out> [--opt O0|O2|O3] [--target <name|triple|json>] [--lib static|shared|obj]
        [--sysroot <dir>] [--linker <ld>] [--checked-overflow] [--emit-header <h>] [--emit-llvm <ll>]
        [--export python|node|swift|java|kotlin|cpp|rust|zig|go|all] [--export-dir <dir>]
        [--emit-python <dir>] [--emit-napi <dir>] [--emit-cpp <hpp>] [--emit-jni <c>] [--emit-java <java>]
        [--emit-swift <sw>] [--emit-kotlin <kt>] [--emit-rust <rs>] [--emit-zig <zig>] [--emit-go <go>]
        [-g|--debug] [-l <lib>] [-L <dir>] [--c-src <c>]
                                                  Verify (Fail-Closed) & AOT-compile to native/cross/embedded/Wasm/polyglot libs
  tenon targets                                   List built-in cross-compilation targets (OS/arch/mobile/Wasm/embedded MCUs)
  tenon bindgen <header.h> [-o <out.tn>] [-I <dir>] [-D <MACRO>] [--lib <name>]
                                                  Generate verified Tenon FFI bindings via Clang AST JSON
  tenon build-wasm <app.tn> [-o <out.wasm>]       Compile declarative .tn view/pacing to binary WebAssembly store
  tenon evolve check <v1.tn> <v2.tn> [--lock <file>] [--emit-migration <sql>] [--json]
                                                  Verify schema evolution compatibility, ledger & Expand-Contract SQL
  tenon modelcheck [file.tn] [--export-tla <dir>] [--replay <trace.jsonl>] [--json]
                                                  Run L2-b protocol safety/liveness model checker & trace replay
  tenon pkg <init|lock|verify|tree|add|sync|publish|search> [dir]
                                                  Manage `tenon.toml`, `tenon.lock` SHA-256 ledger, git deps & local registry
  tenon new <name> [--template cli|lib|web|gpui|openui-web|tui|gpu]
                                                  Scaffold a new verified Tenon project with tests & manifest
  tenon doc <file_or_dir> [-o <dir>] [--format md|html|both]
                                                  Generate Markdown & HTML API reference from verified AST
  tenon bench <file.tn> [--iters <N>]             Compile with LLVM -O3 and run timed benchmark iterations
  tenon llm <model.gguf> [--chat "..."|--serve 127.0.0.1:8080] [--max-vram-gb N] [--ctx 4096]
                                                  Run streaming GGUF LLM CLI or OpenAI `/v1/chat/completions` SSE server
  tenon serve|authority|worker|cluster-demo|agent Distributed runtime, Fenced Authority/Worker & CLI Agent
  tenon fmt <file.tn> [--check]                   Format Tenon source file with canonical indentation
  tenon lsp                                       Run Language Server Protocol (JSON-RPC 2.0 over stdio)"#
    );
}

fn load_and_parse(path: &str) -> Result<tenon_syntax::Program, String> {
    load_program_with_imports(Path::new(path))
}

fn is_verification_diag_code(code: &str) -> bool {
    code.starts_with("V10")
        || matches!(
            code,
            "E0410" | "E0411" | "E0412" | "E0413" | "E0420" | "E0421" | "E0430" | "E0440" | "E0441" | "E0442" | "E0443"
        )
}

pub(crate) fn extract_span_snippet(src: &str, span: tenon_syntax::Span) -> Option<String> {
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

fn format_rich_diagnostic(file: &str, prog: &tenon_syntax::Program, d: &tenon_verify::Diagnostic) -> String {
    format_rich_diagnostic_with_src(file, prog, d, None)
}

pub(crate) fn format_rich_diagnostic_with_src(
    file: &str,
    prog: &tenon_syntax::Program,
    d: &tenon_verify::Diagnostic,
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

fn emit_sarif_report(file: &str, prog: &tenon_syntax::Program, report: &tenon_verify::CheckReport) -> String {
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
                    "name": "tenon",
                    "version": "1.0.0",
                    "informationUri": "https://github.com/cpunion/tenon-lang"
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
            "--json" | "--profile-proofs" | "--workspace" => i += 1,
            s if !s.starts_with('-') && file_opt.is_none() => {
                file_opt = Some(s);
                i += 1;
            }
            _ => i += 1,
        }
    }
    if workspace_mode {
        let start = Path::new(file_opt.unwrap_or("."));
        let members = match tenon_syntax::resolve_workspace_member_dirs(start) {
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
        eprintln!("usage: tenon check <file.tn|pkg_dir|--workspace> [--json] [--profile-proofs] [--format text|json|sarif] [--emit-proofs <dir>] [--emit-repro-test <out.tn>]");
        return ExitCode::from(2);
    };

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };

    let use_disk_cache = emit_proofs.is_none()
        && emit_repro_test.is_none()
        && std::env::var("TENON_NO_CACHE").as_deref() != Ok("1");
    if emit_proofs.is_some() {
        tenon_verify::begin_proof_recording();
    }
    let t_start = std::time::Instant::now();
    let (report, disk_cache_hit) = if use_disk_cache {
        tenon_verify::check_program_cached_on_disk(&prog, Path::new(".tenon-cache"))
    } else {
        (check_program(&prog), false)
    };
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    if let Some(pdir) = emit_proofs {
        let certs = tenon_verify::end_proof_recording();
        match tenon_verify::export_proof_certificates(&pdir, &certs) {
            Ok(n) => println!(
                "Exported {} independent SMT-LIB2 proof certificate(s) -> `{}`",
                n,
                pdir.display()
            ),
            Err(e) => eprintln!("warning: failed to export proof certificates: {}", e),
        }
    }
    if let Some(rpath) = emit_repro_test {
        let repro = tenon_verify::emit_repro_test_from_diagnostics(file, Some(&prog), &report.diagnostics);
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
        println!(
            "PASS  {}  (proofs: {} L0-fast, {} L1-Z3, {:.1}ms, cache={})",
            file,
            l0_count,
            l1_count,
            elapsed_ms,
            if disk_cache_hit { "HIT" } else { "MISS" }
        );
        for item in &prog.items {
            if let Item::Fn(f) = item {
                if f.attrs.iter().any(|a| a.name == "kernel") {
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
                println!("=== Verified @gpu_graph Plans ===");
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
        eprintln!("usage: tenon run <file.tn>");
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
    let report = check_program(&prog);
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

    tenon_codegen::perceus::reset_stats();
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
    tenon_codegen::perceus::set_abort_on_host_error(true);
    let call_res = jit.call_0("main");
    tenon_codegen::perceus::set_abort_on_host_error(false);
    match call_res {
        Ok(val) => {
            let st = tenon_codegen::perceus::snapshot_stats();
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
                eprintln!("unknown option `{}` for `tenon test`", other);
                eprintln!("usage: tenon test [file.tn|pkg_dir] [--workspace] [--filter <substr>] [-r|--recursive]");
                return ExitCode::from(2);
            }
        }
    }

    let root_str = target.unwrap_or_else(|| ".".to_string());
    let root_path = Path::new(&root_str);
    let packages: Vec<PathBuf> = if workspace_mode {
        match tenon_syntax::resolve_workspace_member_dirs(root_path) {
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
                eprintln!("No Tenon packages found under `{}`.", root_str);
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
        let report = check_program(&prog);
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
            tenon_codegen::perceus::reset_stats();
            match jit.call_0(name) {
                Ok(_) => {
                    let elapsed = t0.elapsed();
                    let st = tenon_codegen::perceus::snapshot_stats();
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
        eprintln!("usage: tenon evolve check <v1.tn> <v2.tn> [--json] [--lock <evolution.lock>] [--emit-migration <out.sql>]");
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
        match tenon_verify::append_evolution_lock(lp, &rep, v1_path, v2_path) {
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
        let sql = tenon_verify::emit_expand_contract_sql(&v1, &v2, &rep);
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
    let export_dir = args
        .windows(2)
        .find(|w| w[0] == "--export-tla")
        .map(|w| w[1].as_str());
    let replay_trace = args
        .windows(2)
        .find(|w| w[0] == "--replay")
        .map(|w| w[1].as_str());
    if let Some(tpath) = replay_trace {
        return match tenon_verify::replay_trace_jsonl_file(Path::new(tpath)) {
            Ok(tr) => {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&tr).unwrap());
                } else {
                    println!(
                        "Tenon Trace Refinement Replay (`{}`): {} ({} event(s) checked)",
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
    // Optional `.tn` file argument (skipping flag values like `--export-tla <dir>`)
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

    let (report, exported) = if let Some(path) = file_arg {
        let prog = match load_and_parse(path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {}", e);
                return ExitCode::from(1);
            }
        };
        let rep = check_program_protocols(&prog);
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
        (rep, exp)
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
        (rep, exp)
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
        "Tenon L2-b Protocol Model Checker ({}):",
        file_arg.unwrap_or("built-in core protocols")
    );
    for c in &report.cases {
        let status = if c.passed { "PASS" } else { "FAIL" };
        let kind = if c.expect_violation {
            "negative-control"
        } else {
            "safety-proof"
        };
        println!(
            "  [{}] {} :: {} ({}) — {} states explored",
            status, c.protocol, c.case_name, kind, c.states_explored
        );
        if let Some(inv) = &c.violated_invariant {
            println!(
                "         {} `{}` via trace: {}",
                if c.passed { "caught" } else { "VIOLATED" },
                inv,
                c.counterexample_trace.join(" -> ")
            );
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

async fn cmd_serve(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon serve <app.tn> [--addr 127.0.0.1:8787] [--db :memory:] [--demo]");
        return ExitCode::from(2);
    };
    let demo_mode = args.iter().any(|a| a == "--demo");
    let addr = args
        .windows(2)
        .find(|w| w[0] == "--addr")
        .map(|w| w[1].as_str())
        .unwrap_or("127.0.0.1:8787");
    let db_path = args
        .windows(2)
        .find(|w| w[0] == "--db")
        .map(|w| w[1].as_str())
        .unwrap_or(":memory:");

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let report = check_program(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: cannot serve `{}` due to verification/protocol errors:", file);
        for d in &report.diagnostics {
            eprintln!("  error[{}] line {}: {}", d.code, d.span.line, d.message);
            for n in &d.notes {
                eprintln!("    note: {}", n);
            }
        }
        return ExitCode::from(1);
    }

    let Some(manifest) = report.manifest else {
        eprintln!("error: `{}` defines no distributed `@sync_view`/`@stream`/`@partition` items.", file);
        return ExitCode::from(1);
    };

    if demo_mode {
        println!("=== Tenon Distributed Prototype Demo ({}) ===", file);
        println!(
            "1) Protocol Constraint Solver compiled {} view(s), {} stream(s), {} subscriber(s) -> Universal SyncKernel",
            manifest.views.len(),
            manifest.streams.len(),
            manifest.subscribers.len()
        );
        match run_distributed_qualification(manifest.clone()).await {
            Ok(summary) => {
                println!("2) Live Multi-Worker Qualification (SQLite + Fencing + Turn DAG + Anti-Join + Channel Pacing):");
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            }
            Err(e) => {
                eprintln!("distributed qualification FAILED: {}", e);
                return ExitCode::from(1);
            }
        }

        // 3) Boot real TCP HTTP/SSE Gateway + verify live SSE streaming & Web UI over loopback!
        let store = match AuthorityStore::open(Path::new(":memory:")) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("sqlite open failed: {}", e);
                return ExitCode::from(1);
            }
        };
        let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
        let bound = match serve_http(kernel, "127.0.0.1:0").await {
            Ok(b) => b,
            Err(e) => {
                eprintln!("failed to start HTTP/SSE server: {}", e);
                return ExitCode::from(1);
            }
        };
        match smoke_test_live_http_sse(&bound).await {
            Ok((ui_bytes, manifest_ok, sse_events)) => {
                println!(
                    "3) Live TCP HTTP/SSE Gateway smoke test on http://{}/ PASSED:",
                    bound
                );
                println!("   - GET / (Web UI with 33ms coalesce_window): {} bytes", ui_bytes);
                println!("   - GET /api/manifest: ok={}", manifest_ok);
                println!(
                    "   - POST /api/sessions/main/send + GET /api/client/stream received {} live SSE frames (hello + snapshot + streaming deltas + committed handoff)",
                    sse_events
                );
            }
            Err(e) => {
                eprintln!("live HTTP/SSE smoke test FAILED: {}", e);
                return ExitCode::from(1);
            }
        }
        return ExitCode::SUCCESS;
    }

    let store = match AuthorityStore::open(Path::new(db_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open authority store `{}`: {}", db_path, e);
            return ExitCode::from(1);
        }
    };
    let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
    let bound = match serve_http(kernel, addr).await {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to bind `{}`: {}", addr, e);
            return ExitCode::from(1);
        }
    };
    println!("Tenon Distributed Runtime serving `{}`:", file);
    println!("  Web UI:      http://{}/", bound);
    println!("  SSE Stream:  http://{}/api/client/stream", bound);
    println!("  Manifest:    http://{}/api/manifest", bound);
    println!("  Channels:    http://{}/api/channels", bound);
    println!("Press Ctrl-C to stop.");
    let _ = tokio::signal::ctrl_c().await;
    ExitCode::SUCCESS
}

async fn smoke_test_live_http_sse(addr: &str) -> Result<(usize, bool, usize), String> {
    // 1. GET / & GET /tenon_client_store.wasm
    let ui_resp = http_request(addr, "GET", "/", None).await?;
    if !ui_resp.starts_with("HTTP/1.1 200") || !ui_resp.contains("tenon_client_store.wasm") {
        return Err("GET / did not serve expected WASM-backed 33ms Web UI".into());
    }
    let wasm_resp = http_request(addr, "GET", "/tenon_client_store.wasm", None).await?;
    if !wasm_resp.starts_with("HTTP/1.1 200") || !wasm_resp.contains("application/wasm") {
        return Err("GET /tenon_client_store.wasm did not return valid application/wasm".into());
    }

    // 2. GET /api/manifest
    let man_resp = http_request(addr, "GET", "/api/manifest", None).await?;
    let manifest_ok = man_resp.starts_with("HTTP/1.1 200") && man_resp.contains("FencedIncremental");
    if !manifest_ok {
        return Err("GET /api/manifest missing FencedIncremental archetype".into());
    }

    // 3. Open live SSE stream BEFORE sending message (subscribe-before-read invariant!)
    let mut sse_sock = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    let sse_req = format!(
        "GET /api/client/stream HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\n\r\n",
        addr
    );
    sse_sock
        .write_all(sse_req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut sse_reader = BufReader::new(sse_sock);

    // Read HTTP headers
    loop {
        let mut line = String::new();
        sse_reader
            .read_line(&mut line)
            .await
            .map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            break;
        }
    }

    // Read initial hello + snapshot frames
    let mut saw_hello = false;
    let mut saw_delta = false;
    let mut saw_final_snapshot = false;
    let mut frames = 0usize;

    // Trigger POST /api/sessions/main/send in parallel so background worker streams tokens!
    let addr_owned = addr.to_string();
    tokio::spawn(async move {
        let _ = http_request(
            &addr_owned,
            "POST",
            "/api/sessions/main/send",
            Some(r#"{"client_msg_id":"demo_1","text":"hello tenon live sse"}"#),
        )
        .await;
    });

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(4);
    while tokio::time::Instant::now() < deadline {
        let mut line = String::new();
        let read_res = tokio::time::timeout(
            std::time::Duration::from_millis(800),
            sse_reader.read_line(&mut line),
        )
        .await;
        match read_res {
            Ok(Ok(0)) => break,
            Ok(Ok(_)) => {
                if let Some(payload) = line.strip_prefix("data: ") {
                    frames += 1;
                    if payload.contains(r#""event":"hello""#) {
                        saw_hello = true;
                    }
                    if payload.contains(r#""event":"session.delta""#) {
                        saw_delta = true;
                    }
                    if payload.contains(r#""event":"session.snapshot""#)
                        && payload.contains("verified and complete.")
                        && payload.contains(r#""live_bubble":null"#)
                    {
                        saw_final_snapshot = true;
                        break;
                    }
                }
            }
            _ => break,
        }
    }

    if !saw_hello || !saw_delta || !saw_final_snapshot {
        return Err(format!(
            "incomplete SSE flow (hello={}, delta={}, final_snapshot={}, frames={})",
            saw_hello, saw_delta, saw_final_snapshot, frames
        ));
    }

    Ok((ui_resp.len(), manifest_ok, frames))
}

async fn http_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<String, String> {
    let mut sock = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    let payload = body.unwrap_or("");
    let req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        method,
        path,
        addr,
        payload.len(),
        payload
    );
    sock.write_all(req.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    sock.read_to_end(&mut buf)
        .await
        .map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

async fn cmd_authority(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon authority <app.tn> [--addr 127.0.0.1:8787] [--db :memory:]");
        return ExitCode::from(2);
    };
    let addr = args
        .windows(2)
        .find(|w| w[0] == "--addr")
        .map(|w| w[1].as_str())
        .unwrap_or("127.0.0.1:8787");
    let db_path = args
        .windows(2)
        .find(|w| w[0] == "--db")
        .map(|w| w[1].as_str())
        .unwrap_or(":memory:");

    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let report = check_program(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`.", file);
        return ExitCode::from(1);
    }
    let Some(manifest) = report.manifest else {
        eprintln!("error: `{}` defines no distributed manifest.", file);
        return ExitCode::from(1);
    };
    let store = match AuthorityStore::open(Path::new(db_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open authority store `{}`: {}", db_path, e);
            return ExitCode::from(1);
        }
    };
    let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
    let bound = match serve_http_with_options(kernel, addr, false).await {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to bind `{}`: {}", addr, e);
            return ExitCode::from(1);
        }
    };
    println!(
        "[authority pid={}] listening on http://{} (external worker mode, db={})",
        std::process::id(),
        bound,
        db_path
    );
    let _ = tokio::signal::ctrl_c().await;
    ExitCode::SUCCESS
}

async fn cmd_worker(args: &[String]) -> ExitCode {
    let authority = args
        .windows(2)
        .find(|w| w[0] == "--authority")
        .map(|w| w[1].as_str())
        .unwrap_or("http://127.0.0.1:8787");
    let worker_id = args
        .windows(2)
        .find(|w| w[0] == "--id")
        .map(|w| w[1].as_str())
        .unwrap_or("worker-1");
    let session = args
        .windows(2)
        .find(|w| w[0] == "--session")
        .map(|w| w[1].as_str())
        .unwrap_or("main");
    let delay_ms: u64 = args
        .windows(2)
        .find(|w| w[0] == "--delay-ms")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(40);
    let takeover = args.iter().any(|a| a == "--takeover");
    let once = args.iter().any(|a| a == "--once");

    match run_external_worker(authority, worker_id, session, delay_ms, takeover, once).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[worker {}] error: {}", worker_id, e);
            ExitCode::from(1)
        }
    }
}

/// Real Multi-Process Distributed Chaos Qualification:
/// Spawns separate OS processes for Authority, Worker-1 (killed with real SIGKILL mid-flight!),
/// Worker-2 (live takeover + Fabric Sandbox child process!), verifies HTTP 409 Fencing,
/// HTTP 410 Gone (reset_required) after Journal GC, and Runtime Trace Refinement!
async fn cmd_cluster_demo(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon cluster-demo <app.tn>");
        return ExitCode::from(2);
    };
    let exe = match env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("failed to locate current exe: {}", e);
            return ExitCode::from(1);
        }
    };

    // Reserve a free loopback TCP port cleanly
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        l.local_addr().unwrap().port()
    };
    let addr = format!("127.0.0.1:{}", port);
    let db_file = format!("/tmp/tenon_cluster_demo_{}.db", std::process::id());
    let _ = fs::remove_file(&db_file);

    println!("=== Tenon Multi-Process Distributed Chaos Demo ({}) ===", file);
    let mut auth_proc = match std::process::Command::new(&exe)
        .args(["authority", file, "--addr", &addr, "--db", &db_file])
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("failed to spawn authority process: {}", e);
            return ExitCode::from(1);
        }
    };
    let auth_pid = auth_proc.id();

    // Wait until Authority TCP endpoint is ready
    let mut ready = false;
    for _ in 0..40 {
        if let Ok((200, _)) = http_rpc(&addr, "GET", "/api/state", "").await {
            ready = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    if !ready {
        let _ = auth_proc.kill();
        eprintln!("authority process did not become ready");
        return ExitCode::from(1);
    }

    // 1. Spawn Worker-1 OS process (slow streaming so we can SIGKILL it mid-flight!)
    let mut w1_proc = std::process::Command::new(&exe)
        .args([
            "worker",
            "--authority",
            &format!("http://{}", addr),
            "--id",
            "worker-1",
            "--delay-ms",
            "250",
        ])
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn worker-1");
    let w1_pid = w1_proc.id();

    // 2. Send user task -> wait for Worker-1 to claim Epoch 1 and enter `executing`!
    let (sc, _) = http_rpc(
        &addr,
        "POST",
        "/api/sessions/main/send",
        r#"{"client_msg_id":"cluster_m1","text":"survive sigkill failover"}"#,
    )
    .await
    .unwrap();
    assert_eq!(sc, 200);

    let mut w1_claimed = false;
    for _ in 0..50 {
        if let Ok((200, body)) = http_rpc(&addr, "GET", "/api/state", "").await {
            if body.contains(r#""phase": "executing""#) && body.contains(r#""exec_epoch": 1"#) {
                w1_claimed = true;
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    }
    if !w1_claimed {
        let _ = w1_proc.kill();
        let _ = auth_proc.kill();
        eprintln!("worker-1 did not claim epoch 1");
        return ExitCode::from(1);
    }

    // 3. REAL SIGKILL on Worker-1 mid-flight!
    println!(
        ">>> Injecting REAL SIGKILL (kill -9) on Worker-1 (pid={}) mid-execution on epoch=1!",
        w1_pid
    );
    let _ = w1_proc.kill();
    let _ = w1_proc.wait();

    // 4. Spawn Worker-2 OS process to take over Epoch 1 -> Epoch 2, execute Fabric Sandbox, and commit!
    let mut w2_proc = std::process::Command::new(&exe)
        .args([
            "worker",
            "--authority",
            &format!("http://{}", addr),
            "--id",
            "worker-2",
            "--takeover",
            "--once",
            "--delay-ms",
            "10",
        ])
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn worker-2");
    let w2_pid = w2_proc.id();
    let w2_status = w2_proc.wait().expect("wait worker-2");
    assert!(w2_status.success(), "worker-2 failed");

    // 5. Verify zombie stale Epoch 1 RPCs get HTTP 409 Conflict from Authority (BOTH Proxy AND Storage)!
    let stale_slice = ExecSlice {
        session_id: "main".into(),
        worker_id: "zombie-worker-1".into(),
        conv_gen: 1,
        branch_id: 1,
        run_id: "run_cluster_m1".into(),
        stream_id: "stream_stale".into(),
        exec_epoch: 1,
        prompt: "stale".into(),
    };
    let (proxy_409, proxy_body) = http_rpc(
        &addr,
        "POST",
        "/rpc/proxy/token",
        &serde_json::json!({"slice": stale_slice, "seq": 99, "delta": "zombie"}).to_string(),
    )
    .await
    .unwrap();
    let (commit_409, commit_body) = http_rpc(
        &addr,
        "POST",
        "/rpc/commit",
        &serde_json::json!({"slice": stale_slice, "assistant_text": "zombie commit"}).to_string(),
    )
    .await
    .unwrap();

    // 6. Trigger Journal GC Floor and verify offline client receives HTTP 410 Gone (reset_required)!
    let (_, gc_body) = http_rpc(&addr, "POST", "/api/admin/gc_floor", r#"{"retain_last":0}"#)
        .await
        .unwrap();
    let (sync_410, sync_body) = http_rpc(&addr, "GET", "/api/sessions/main/sync?since_seq=0", "")
        .await
        .unwrap();

    // 7. Read authoritative state & live Trace Refinement verification report!
    let (_, state_body) = http_rpc(&addr, "GET", "/api/state", "").await.unwrap();
    let (_, trace_body) = http_rpc(&addr, "GET", "/api/trace", "").await.unwrap();

    let _ = auth_proc.kill();
    let _ = auth_proc.wait();
    let _ = fs::remove_file(&db_file);
    let _ = fs::remove_file(format!("{}-wal", db_file));
    let _ = fs::remove_file(format!("{}-shm", db_file));

    println!("=== Multi-Process Cluster Qualification Summary ===");
    println!("  OS Processes: authority pid={}, killed worker-1 pid={}, takeover worker-2 pid={}", auth_pid, w1_pid, w2_pid);
    println!("  Stale Proxy RPC (epoch=1 vs 2):   HTTP {} -> {}", proxy_409, proxy_body.trim());
    println!("  Stale Storage RPC (epoch=1 vs 2): HTTP {} -> {}", commit_409, commit_body.trim());
    println!("  Journal GC floor advance:         {}", gc_body.trim());
    println!("  Offline Sync (since_seq=0):       HTTP {} -> {}", sync_410, sync_body.trim());
    println!("  Trace Refinement Verification:    {}", trace_body.trim());

    let ok = proxy_409 == 409
        && commit_409 == 409
        && sync_410 == 410
        && state_body.contains("worker-2")
        && state_body.contains("sandbox_pid=")
        && trace_body.contains(r#""ok": true"#);

    if ok {
        println!("MULTI-PROCESS CLUSTER DEMO PASSED 100%");
        ExitCode::SUCCESS
    } else {
        eprintln!("MULTI-PROCESS CLUSTER DEMO FAILED; state={}", state_body);
        ExitCode::from(1)
    }
}

fn cmd_build_wasm(args: &[String]) -> ExitCode {
    let Some(file) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: tenon build-wasm <app.tn> [-o <out.wasm>]");
        return ExitCode::from(2);
    };
    let out_path = args
        .windows(2)
        .find(|w| w[0] == "-o")
        .map(|w| w[1].as_str())
        .unwrap_or("target/tenon_client_store.wasm");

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
    let report = check_program(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`.", file);
        return ExitCode::from(1);
    }
    if let Some(ts_path) = &emit_ts {
        let ts = tenon_codegen::bindings::emit_typescript_bindings(&prog);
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
        // General-purpose Tenon -> standalone `.wasm` compilation!
        let bytes = match tenon_codegen::wasm_general::compile_program_to_wasm(&prog) {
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

    let bytes = tenon_codegen::wasm_client::compile_wasm_client_store(
        tenon_codegen::wasm_client::WasmClientConfig {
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
    let list = tenon_codegen::targets::list_builtin_targets();
    println!("Tenon Declarative Cross-Compilation Targets ({} built-in; custom `.json` with `inherits` & raw LLVM triples also supported):", list.len());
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
    println!("  tenon build app.tn --target linux-x86_64 --lib obj -o app_linux_x64.o");
    println!("  tenon build examples/showcase/tenon_llm_server_cuda.tn --target linux-x86_64-cuda -o tenon_llm_server_cuda");
    println!("  tenon build fw.tn  --target esp32c3 --lib static -o libfw_esp32c3.a");
    println!("  tenon build fw.tn  --target rp2040 --lib static -o libfw_rp2040.a");
    println!("  tenon build mod.tn --target targets/custom_board.json --lib obj -o mod.o");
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
    if out.is_empty() { "TenonLib".into() } else { out }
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
    prog: &tenon_syntax::Program,
    file: &str,
    export_spec: &str,
    export_dir: &Path,
    base_opts: &tenon_codegen::llvm_aot::BuildOptions,
) -> Result<(), String> {
    fs::create_dir_all(export_dir).map_err(|e| e.to_string())?;
    let mod_stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("tenon_mod");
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
    lib_opts.output_kind = tenon_codegen::llvm_aot::OutputKind::StaticLib;
    lib_opts.emit_header_path = Some(header_path.clone());
    let art = tenon_codegen::llvm_aot::compile_with_options(prog, &static_lib_path, &lib_opts)?;
    let abi_path = export_dir.join(format!("{}.abi.json", mod_name));
    fs::write(&abi_path, tenon_codegen::polyglot::emit_abi_json(prog, &mod_name))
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
        fs::write(&py_c, tenon_codegen::polyglot::emit_python_c_ext(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        fs::write(&py_i, tenon_codegen::polyglot::emit_python_pyi(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        let py_proj = export_dir.join("pyproject.toml");
        fs::write(&py_proj, tenon_codegen::polyglot::emit_python_pyproject(&mod_name))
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
        fs::write(&napi_c, tenon_codegen::polyglot::emit_napi_c_addon(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        fs::write(&napi_dts, tenon_codegen::polyglot::emit_napi_dts(prog, &mod_name))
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
        fs::write(&sw_path, tenon_codegen::polyglot::emit_swift_rich_bindings(prog))
            .map_err(|e| e.to_string())?;
        fs::write(
            &mm_path,
            tenon_codegen::polyglot::emit_swift_modulemap(&mod_name, &format!("{}.h", mod_name)),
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
        fs::write(&jni_c, tenon_codegen::polyglot::emit_jni_c_bridge(prog, "", &class_name))
            .map_err(|e| e.to_string())?;
        fs::write(
            &java_src,
            tenon_codegen::polyglot::emit_java_bindings(prog, "", &class_name, &jni_lib_stem),
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            &kt_src,
            tenon_codegen::bindings::emit_kotlin_bindings(prog, "com.tenon.generated"),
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
        fs::write(&hpp, tenon_codegen::polyglot::emit_cpp_header(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        println!("  [cpp]    `{}`", hpp.display());
    }

    // 7. Safe Rust Wrapper
    if has("rust") || has("rs") {
        let rs = export_dir.join(format!("{}.rs", mod_name));
        fs::write(&rs, tenon_codegen::polyglot::emit_rust_bindings(prog, &mod_name))
            .map_err(|e| e.to_string())?;
        println!("  [rust]   `{}`", rs.display());
    }

    // 8. Zig Wrapper
    if has("zig") {
        let zg = export_dir.join(format!("{}.zig", mod_name));
        fs::write(&zg, tenon_codegen::polyglot::emit_zig_bindings(prog))
            .map_err(|e| e.to_string())?;
        println!("  [zig]    `{}`", zg.display());
    }

    // 9. Go cgo Bindings
    if has("go") || has("golang") {
        let go_f = export_dir.join(format!("{}.go", mod_name));
        fs::write(
            &go_f,
            tenon_codegen::bindings::emit_go_cgo_bindings(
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
    let mut out_bin = "target/tenon_out".to_string();
    let mut opts = tenon_codegen::llvm_aot::BuildOptions::default();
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
                unsafe { env::set_var("TENON_GPU_OPT", &args[i + 1]); }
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
                    "static" => tenon_codegen::llvm_aot::OutputKind::StaticLib,
                    "shared" | "dylib" | "so" => tenon_codegen::llvm_aot::OutputKind::SharedLib,
                    "obj" | "object" => tenon_codegen::llvm_aot::OutputKind::Object,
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
            "usage: tenon build <file.tn> [-o <out>] [--opt O3] [--target <name|triple|json>] [--lib static|shared|obj] [--export python|node|swift|java|kotlin|cpp|rust|zig|go|all] [--export-dir <dir>] [-g]"
        );
        return ExitCode::from(2);
    };

    if let Some(tspec) = &target_spec {
        match tenon_codegen::targets::resolve_target(tspec) {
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
    if opts.output_kind == tenon_codegen::llvm_aot::OutputKind::Executable
        && Path::new(&out_bin)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "o" || e == "obj")
    {
        opts.output_kind = tenon_codegen::llvm_aot::OutputKind::Object;
    }

    let prog = match load_and_parse(&file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let report = check_program(&prog);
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
        .unwrap_or("tenon_mod")
        .to_string();
    let class_name = to_pascal_case(&mod_stem);

    if let Some(p) = &emit_ts {
        let _ = fs::write(p, tenon_codegen::bindings::emit_typescript_bindings(&prog));
        println!("Emitted TypeScript bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_mjs {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(p, tenon_codegen::bindings::emit_wasm_mjs_loader(&prog));
        println!("Emitted Wasm32 ESM Auto-Bridge -> `{}`", p.display());
    }
    if let Some(p) = &emit_swift {
        let _ = fs::write(p, tenon_codegen::polyglot::emit_swift_rich_bindings(&prog));
        println!("Emitted Swift 6 Native Bridge -> `{}`", p.display());
    }
    if let Some(p) = &emit_modulemap {
        let hdr = opts
            .emit_header_path
            .as_ref()
            .and_then(|h| h.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| format!("{}.h", mod_stem));
        let _ = fs::write(p, tenon_codegen::polyglot::emit_swift_modulemap(&mod_stem, &hdr));
        println!("Emitted Swift module.modulemap -> `{}`", p.display());
    }
    if let Some(p) = &emit_kotlin {
        let _ = fs::write(p, tenon_codegen::bindings::emit_kotlin_bindings(&prog, "com.tenon.generated"));
        println!("Emitted Kotlin bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_java {
        let _ = fs::write(
            p,
            tenon_codegen::polyglot::emit_java_bindings(&prog, "", &class_name, &format!("{}_jni", mod_stem)),
        );
        println!("Emitted Java JNI class -> `{}`", p.display());
    }
    if let Some(p) = &emit_jni {
        let _ = fs::write(p, tenon_codegen::polyglot::emit_jni_c_bridge(&prog, "", &class_name));
        println!("Emitted JNI C glue -> `{}`", p.display());
    }
    if let Some(p) = &emit_cpp {
        let _ = fs::write(p, tenon_codegen::polyglot::emit_cpp_header(&prog, &mod_stem));
        println!("Emitted C++17 RAII header -> `{}`", p.display());
    }
    if let Some(p) = &emit_rust {
        let _ = fs::write(p, tenon_codegen::polyglot::emit_rust_bindings(&prog, &mod_stem));
        println!("Emitted Safe Rust bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_zig {
        let _ = fs::write(p, tenon_codegen::polyglot::emit_zig_bindings(&prog));
        println!("Emitted Zig FFI bindings -> `{}`", p.display());
    }
    if let Some(p) = &emit_abi_json {
        let _ = fs::write(p, tenon_codegen::polyglot::emit_abi_json(&prog, &mod_stem));
        println!("Emitted ABI JSON manifest -> `{}`", p.display());
    }
    if let Some(dir) = &emit_python {
        let _ = fs::create_dir_all(dir);
        let c_p = dir.join(format!("{}_pyext.c", mod_stem));
        let i_p = dir.join(format!("{}.pyi", mod_stem));
        let _ = fs::write(&c_p, tenon_codegen::polyglot::emit_python_c_ext(&prog, &mod_stem));
        let _ = fs::write(&i_p, tenon_codegen::polyglot::emit_python_pyi(&prog, &mod_stem));
        println!("Emitted Python C-API extension -> `{}` + `{}`", c_p.display(), i_p.display());
    }
    if let Some(dir) = &emit_napi {
        let _ = fs::create_dir_all(dir);
        let c_p = dir.join(format!("{}_napi.c", mod_stem));
        let d_p = dir.join(format!("{}.d.ts", mod_stem));
        let _ = fs::write(&c_p, tenon_codegen::polyglot::emit_napi_c_addon(&prog, &mod_stem));
        let _ = fs::write(&d_p, tenon_codegen::polyglot::emit_napi_dts(&prog, &mod_stem));
        println!("Emitted Node-API v8 addon -> `{}` + `{}`", c_p.display(), d_p.display());
    }
    if let Some(p) = &emit_go {
        let hdr = opts
            .emit_header_path
            .as_ref()
            .and_then(|h| h.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "tenon.h".into());
        let lib_stem = Path::new(&out_bin)
            .file_stem()
            .map(|s| s.to_string_lossy().trim_start_matches("lib").to_string())
            .unwrap_or_else(|| "tenon".into());
        let _ = fs::write(
            p,
            tenon_codegen::bindings::emit_go_cgo_bindings(&prog, "main", &hdr, &lib_stem),
        );
        println!("Emitted Go cgo bindings -> `{}`", p.display());
    }
    opts.apply_verified_mir(&report.mir);
    let ssa_mir = tenon_mir::lower_program_to_ssa_mir(&prog, &report.mir.to_mir_hints());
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
        let _ = fs::write(p, tenon_mir::format_mir(&ssa_mir));
        println!("Emitted Tenon SSA/CFG MIR -> `{}`", p.display());
    }
    if [&emit_msl, &emit_cuda, &emit_stablehlo, &emit_wgsl, &emit_webgpu, &emit_spirv_glsl].iter().any(|p| p.is_some()) {
        if let Err(error) = tenon_codegen::gpu_shader::validate_graph_export_precision(&report.mir) {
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
        let msl = tenon_codegen::gpu_shader::emit_msl(&prog, &report.mir);
        let _ = fs::write(p, &msl);
        println!("Emitted Apple Metal MSL ({} bytes) -> `{}`", msl.len(), p.display());
    }
    if let Some(p) = &emit_wgsl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let wgsl = match tenon_codegen::gpu_shader::emit_wgsl(&prog, &report.mir) {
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
        let cuda = tenon_codegen::gpu_shader::emit_cuda(&prog, &report.mir);
        let _ = fs::write(p, &cuda);
        println!("Emitted NVIDIA CUDA C++/PTX ({} bytes) -> `{}`", cuda.len(), p.display());
    }
    if let Some(p) = &emit_spirv_glsl {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let glsl = tenon_codegen::gpu_shader::emit_spirv_glsl(&prog, &report.mir);
        let _ = fs::write(p, &glsl);
        println!("Emitted Vulkan 1.3 GLSL/SPIR-V ({} bytes) -> `{}`", glsl.len(), p.display());
    }
    if let Some(p) = &emit_stablehlo {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let mlir = match tenon_codegen::gpu_shader::emit_stablehlo(&prog, &report.mir) {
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
        let mjs = match tenon_codegen::gpu_shader::emit_webgpu_host_mjs(&prog, &report.mir) {
            Ok(source) => source,
            Err(error) => { eprintln!("{error}"); return ExitCode::from(1); }
        };
        if let Err(error) = fs::write(p, &mjs) { eprintln!("{}: {error}", p.display()); return ExitCode::from(1); }
        println!("Emitted Browser WebGPU ESM Host ({} bytes) -> `{}`", mjs.len(), p.display());
    }
    if opts.resolved_target.as_ref().is_some_and(|t| t.is_wasm()) {
        if tenon_codegen::wasm_llvm::has_llvm_wasm32_toolchain() {
            return match tenon_codegen::wasm_llvm::compile_program_to_wasm32_llvm(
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
        return match tenon_codegen::wasm_general::compile_program_to_wasm(&prog) {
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
        opts.build_cache_dir = Some(project_root.join(".tenon-cache").join("build"));
    }

    match tenon_codegen::llvm_aot::compile_with_options(&prog, Path::new(&out_bin), &opts) {
        Ok(art) => {
            let kind_str = match opts.output_kind {
                tenon_codegen::llvm_aot::OutputKind::Executable => "native binary",
                tenon_codegen::llvm_aot::OutputKind::StaticLib => "static library",
                tenon_codegen::llvm_aot::OutputKind::SharedLib => "shared library",
                tenon_codegen::llvm_aot::OutputKind::Object => "relocatable object",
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
                    .unwrap_or_else(tenon_codegen::llvm_aot::default_build_cache_dir);
                let (c_files, c_bytes) = tenon_codegen::llvm_aot::cache_dir_stats(&bdir);
                let (v_files, v_bytes) = tenon_codegen::llvm_aot::cache_dir_stats(Path::new(".tenon-cache"));
                println!(
                    "Artifact Size Report:\n  output binary : {:>10} bytes ({:.1} KiB)  [opt={}, strip={}]\n  LLVM IR total : {:>10} bytes ({:.1} KiB)\n  obj cache     : {:>10} bytes ({:.1} KiB, {} files) in `{}`\n  verify cache  : {:>10} bytes ({:.1} KiB, {} files) in `.tenon-cache`",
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
        eprintln!("usage: tenon verify-proofs <proof_dir> [--solver z3|cvc5|auto]");
        return ExitCode::from(2);
    };
    match tenon_verify::verify_proof_certificates_dir(Path::new(dir), solver) {
        Ok(rep) => {
            println!(
                "Tenon Independent Proof Auditor (`{}` via `{}`): {} ({}/{} certificates proved unsat)",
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

fn map_c_type_to_tenon(raw: &str) -> String {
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
            other => format!("Ptr[{}]", map_c_type_to_tenon(other)),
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

fn sanitize_tenon_param(name: &str, idx: usize) -> String {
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
    map_c_type_to_tenon(trimmed)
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
                            fields.push((sanitize_tenon_param(fname, fields.len()), map_clang_qual_type(qt)));
                        }
                    }
                }
                if !fields.is_empty() && seen_structs.insert(sname.to_string()) {
                    let mut s = format!("@repr(C)\npub record {} {{\n", sname);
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
                let tenon_ret = map_clang_qual_type(raw_ret);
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
                                sanitize_tenon_param(pname, pi),
                                map_clang_qual_type(pqt)
                            ));
                        }
                    }
                }
                if node.get("variadic").and_then(|b| b.as_bool()) == Some(true) {
                    tparams.push("...".into());
                }
                let ret_part = if tenon_ret == "CVoid" {
                    String::new()
                } else {
                    format!(" {}", tenon_ret)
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
        "// Auto-generated by `tenon bindgen` (Clang AST JSON) from `{}`\n\n",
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
            rendered.push_str(&format!("@link(\"{}\")\n", lib));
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

/// Industrial Clang AST JSON C `.h` header importer (`tenon bindgen <header.h> [-o <out.tn>] [-I <dir>] [-D <MACRO>] [--lib <name>]`):
/// translates C structs/enums/constants/prototypes into `@repr(C)` Tenon records & `extern "C"` blocks!
fn cmd_bindgen(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: tenon bindgen <header.h> [-o <out.tn>] [-I <dir>] [-D <MACRO>] [--lib <name>] [--sysroot <dir>] [--no-clang]");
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
        eprintln!("usage: tenon bindgen <header.h> [-o <out.tn>] [-I <dir>] [-D <MACRO>] [--lib <name>]");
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
                        "Generated Tenon C bindings via Clang AST ({} record(s), {} fn(s), {} const(s)) -> `{}`",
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

    let mut out = format!("// Auto-generated by `tenon bindgen` from `{}`\n\n", hpath);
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
                        fields.push((fname.to_string(), map_c_type_to_tenon(&cty)));
                    }
                }
                li += 1;
            }
            if !sname.is_empty() {
                out.push_str("@repr(C)\npub record ");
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
                        let tenon_ret = map_c_type_to_tenon(&rty);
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
                                    tparams.push(format!("{} {}", pn, map_c_type_to_tenon(&pty)));
                                } else {
                                    tparams.push(format!("arg{} {}", pi, map_c_type_to_tenon(pseg)));
                                }
                            }
                        }
                        let ret_part = if tenon_ret == "CVoid" {
                            String::new()
                        } else {
                            format!(" {}", tenon_ret)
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
        println!("Generated Tenon C bindings ({} fn(s)) -> `{}`", extern_fns.len(), op);
    } else {
        print!("{}", out);
    }
    ExitCode::SUCCESS
}

fn default_registry_dir() -> PathBuf {
    if let Ok(r) = std::env::var("TENON_REGISTRY") {
        return PathBuf::from(r);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".tenon").join("registry")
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
                } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "tn" || e == "toml") {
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
        if name == ".git" || name == "target" || name == ".tenon-cache" {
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
            PathBuf::from(".tenon-cache").join("build"),
            PathBuf::from(".tenon-cache"),
            tenon_codegen::llvm_aot::default_build_cache_dir(),
        ]
    };
    match sub {
        "status" | "info" => {
            let mut total_files = 0usize;
            let mut total_bytes = 0u64;
            for d in &build_dirs {
                let (f, b) = tenon_codegen::llvm_aot::cache_dir_stats(d);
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
                match tenon_codegen::llvm_aot::prune_build_cache(d, max_bytes) {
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
            eprintln!("unknown `tenon cache` subcommand `{}` (expected status|gc|clean)", other);
            ExitCode::from(2)
        }
    }
}

fn cmd_pkg(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!("usage: tenon pkg <init|lock|verify|tree|add|sync|publish|search|serve|check> [dir]");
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
                        .unwrap_or("tenon_pkg")
                        .to_string()
                });
            let toml = dir.join("tenon.toml");
            if !toml.exists() {
                let _ = fs::write(&toml, format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\n", name));
            }
            let lib = dir.join("lib.tn");
            if !lib.exists() {
                let _ = fs::write(&lib, "@export\npub fn pkg_version() Int { 1 }\n");
            }
            println!("Initialized Tenon package `{}` in `{}`", name, dir.display());
            ExitCode::SUCCESS
        }
        "publish" => {
            let dir = PathBuf::from(args.get(1).filter(|a| !a.starts_with('-')).map(|s| s.as_str()).unwrap_or("."));
            let allow_private = args.iter().any(|a| a == "--allow-private");
            let reg_arg = args
                .windows(2)
                .find(|w| w[0] == "--registry")
                .map(|w| w[1].clone());
            let Ok(Some(manifest)) = tenon_syntax::TenonManifest::load_from_dir(&dir) else {
                eprintln!("error: missing `{}`", dir.join("tenon.toml").display());
                return ExitCode::from(1);
            };
            let pkg_name = manifest.name.clone();
            let pkg_ver = if manifest.version.is_empty() {
                "0.1.0".to_string()
            } else {
                manifest.version.clone()
            };
            if pkg_name.is_empty() {
                eprintln!("error: `tenon.toml` missing package `name`");
                return ExitCode::from(1);
            }
            let raw_reg = reg_arg
                .clone()
                .or_else(|| env::var("TENON_REGISTRY").ok().filter(|s| !s.trim().is_empty()))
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
                let (digest, bundle_json) = match tenon_syntax::pack_package_json(&dir, &pkg_name, &pkg_ver) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("error: failed to pack package: {}", e);
                        return ExitCode::from(1);
                    }
                };
                let base = reg_spec.trim_end_matches('/');
                let put_url = format!("{}/packages/{}/{}", base, pkg_name, pkg_ver);
                let token = tenon_syntax::resolve_auth_token(base, auth_env, false);
                match tenon_syntax::http_request_with_auth(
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
                let digest = tenon_syntax::hash_package_dir(&dir)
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
                .or_else(|| env::var("TENON_REGISTRY").ok().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| default_registry_dir().to_string_lossy().to_string());
            let entries: Vec<serde_json::Value> = if reg_spec.starts_with("http://") || reg_spec.starts_with("https://") {
                let base = reg_spec.trim_end_matches('/');
                let idx_url = format!("{}/index.json", base);
                let token = tenon_syntax::resolve_auth_token(base, None, false);
                match tenon_syntax::http_request_with_auth("GET", &idx_url, None, None, token.as_deref()) {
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
                .or_else(|| env::var("TENON_REGISTRY_TOKEN").ok());
            let (Some(scope), Some(token)) = (reg, tok) else {
                eprintln!("usage: tenon pkg login --registry <url-or-host> --token <token>");
                return ExitCode::from(2);
            };
            match tenon_syntax::save_credential(&scope, &token) {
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
                eprintln!("usage: tenon pkg logout --registry <url-or-host>");
                return ExitCode::from(2);
            };
            match tenon_syntax::remove_credential(&scope) {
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
                .or_else(|| env::var("TENON_REGISTRY_SERVER_TOKEN").ok().filter(|s| !s.trim().is_empty()));
            let _ = fs::create_dir_all(&reg);
            let listener = match std::net::TcpListener::bind(&addr) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: failed to bind registry server on `{}`: {}", addr, e);
                    return ExitCode::from(1);
                }
            };
            println!(
                "Tenon HTTP Package Registry serving `{}` on http://{}{}",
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
                match tenon_syntax::resolve_workspace_member_dirs(&dir) {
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
                match tenon_syntax::generate_lockfile(&tdir) {
                    Ok((content, count)) => {
                        let lock_path = tdir.join("tenon.lock");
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
            match tenon_syntax::verify_lockfile(&dir) {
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
            let dir = PathBuf::from(args.get(1).map(|s| s.as_str()).unwrap_or("."));
            match tenon_syntax::format_dep_tree(&dir) {
                Ok(tree) => {
                    print!("{}", tree);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {}", e);
                    ExitCode::from(1)
                }
            }
        }
        "add" => {
            if args.len() < 2 {
                eprintln!("usage: tenon pkg add <name> [--path <dir>] [--git <url> [--rev <r>]] [--version <v>] [--registry <url>] [--dir <pkg_dir>]");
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
            let toml_path = pkg_dir.join("tenon.toml");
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
                match tenon_syntax::resolve_workspace_member_dirs(&dir) {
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
                match tenon_syntax::sync_dependencies_with_options(&tdir, reg.as_deref(), offline) {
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
            match tenon_syntax::vendor_dependencies(&dir, reg.as_deref()) {
                Ok(vendored) => {
                    println!("Vendored {} dependency(ies) into `{}`", vendored.len(), dir.join(".tenon/deps").display());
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
            let toml_path = dir.join("tenon.toml");
            if !toml_path.exists() {
                eprintln!("error: missing `{}`", toml_path.display());
                return ExitCode::from(1);
            }
            match tenon_syntax::format_dep_tree(&dir) {
                Ok(tree) => {
                    print!("{}", tree);
                    if dir.join("tenon.lock").exists() {
                        match tenon_syntax::verify_lockfile(&dir) {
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
                        println!("PASS: manifest valid in `{}` (run `tenon pkg lock` to generate `tenon.lock`)", dir.display());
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
            eprintln!("unknown `tenon pkg` command `{}` (expected init|lock|verify|tree|add|sync|vendor|publish|search|login|logout|serve|check|info)", other);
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
        eprintln!("usage: tenon new <project_dir> [--template cli|lib|web|gpui|openui-web|tui|gpu]");
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(name);
    let pkg_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tenon_app");
    if let Err(e) = fs::create_dir_all(&dir) {
        eprintln!("failed to create `{}`: {}", dir.display(), e);
        return ExitCode::from(1);
    }
    let manifest = format!(
        "[package]\nname = \"{}\"\nversion = \"0.1.0\"\n",
        pkg_name
    );
    let _ = fs::write(dir.join("tenon.toml"), manifest);
    match template {
        "lib" => {
            let lib_src = format!(
                "// {} — Verified Tenon Library\n\npub type Positive = Int where self > 0\n\npub pure fn add_pos(a Positive, b Positive) Positive {{\n    a + b\n}}\n",
                pkg_name
            );
            let test_src = "test fn test_add_pos() {\n    assert add_pos(2, 3) == 5\n}\n";
            let _ = fs::write(dir.join("lib.tn"), lib_src);
            let _ = fs::write(dir.join("lib_test.tn"), test_src);
        }
        "web" => {
            let web_src = format!(
                "// {} — Tenon Web Service\nimport \"std/web/app.tn\"\n\n@get(\"/health\")\npub pure fn health(ctx Context) HttpResponse {{\n    ctx.ok(\"ok\")\n}}\n\ngen!(mount_annotated_routes())\n\npub fn main() Int {{\n    let app = mount_routes(web_app_new())\n    let h = app.into_handler()\n    let req = HttpRequest {{ method = \"GET\", target = \"/health\", path = \"/health\", query = \"\", headers = [], body = \"\", keep_alive = true }}\n    h(req).status\n}}\n",
                pkg_name
            );
            let test_src = "test fn test_health() {\n    assert main() == 200\n}\n";
            let _ = fs::write(dir.join("main.tn"), web_src);
            let _ = fs::write(dir.join("main_test.tn"), test_src);
        }
        "gpui" => {
            let gpui_src = format!(
                "// {} — Native Apple Silicon Metal Desktop App (`tenon-gpui`)\n// Build & run:\n//   tenon build --c-src std/gpu/window/metal_window.m -o target/{} main.tn && ./target/{}\nimport \"std/core/types.tn\"\nimport \"std/ui/vdom.tn\"\nimport \"std/ui/openui.tn\"\nimport \"std/ui/layout.tn\"\nimport \"std/ui/scene.tn\"\nimport \"std/gpu/window/window.tn\"\n\npure fn push_q(inout buf List[Float32], q GpuQuad) {{\n    buf = push(buf, q.x)\n    buf = push(buf, q.y)\n    buf = push(buf, q.w)\n    buf = push(buf, q.h)\n    buf = push(buf, q.r)\n    buf = push(buf, q.g)\n    buf = push(buf, q.b)\n    buf = push(buf, q.a)\n    buf = push(buf, q.radius)\n    buf = push(buf, q.border_w)\n    buf = push(buf, q.br)\n    buf = push(buf, q.bg)\n}}\n\npub fn main() Int {{\n    let src = \"root = Card([hdr, row])\\nhdr = Header(\\\"{}\\\", \\\"Native Metal GPUI + R8 Glyph Atlas\\\")\\nrow = Row([m1, m2])\\nm1 = Metric(\\\"FPS\\\", \\\"120Hz\\\", \\\"VSync\\\")\\nm2 = Metric(\\\"Leaks\\\", \\\"0\\\", \\\"Perceus\\\")\\n\"\n    let doc = openui_parse_stream(src, true)\n    let vdom = openui_to_vdom(doc, ui_store_new())\n    let boxes = layout_vdom(vdom, 760.0, 440.0)\n    let scene = layout_to_scene(boxes, 760, 440)\n    let smoke = sys_env(\"TENON_GUI_SMOKE\") == \"1\"\n    if !win_open(\"{}\", 760, 440, smoke) {{ return 1 }}\n    var qf List[Float32] = []\n    var i = 0\n    while i < len(scene.quads) {{\n        push_q(qf, scene.quads[i])\n        i += 1\n    }}\n    win_begin_text()\n    win_draw_text(\"{} — Ready on \" ++ win_gpu_name(), 32, 24, 18, true, 248, 250, 252)\n    if smoke {{\n        let _ = win_save_png(qf, len(scene.quads), 11, 17, 32, \"/tmp/{}_preview.png\")\n        return 0\n    }}\n    let _ = win_present(qf, len(scene.quads), 11, 17, 32)\n    var running = true\n    while running {{\n        let ev = win_poll_event(16)\n        if ev.kind == 3 || (ev.kind == 1 && (ev.a == 27 || ev.a == 113)) {{ running = false }}\n    }}\n    0\n}}\n",
                pkg_name, pkg_name, pkg_name, pkg_name, pkg_name, pkg_name, pkg_name
            );
            let _ = fs::write(dir.join("main.tn"), gpui_src);
        }
        "openui-web" => {
            let wasm_src = format!(
                "// {} — OpenUI + Wasm32 Surgical VDOM Kernel\n// Build:\n//   tenon build --target wasm32 --emit-mjs dist/app.mjs -o dist/app.wasm main.tn\nimport \"std/core/types.tn\"\nimport \"std/ui/vdom.tn\"\nimport \"std/ui/openui.tn\"\n\n@export\npub pure fn render_openui_html(src Text, value Text) Text {{\n    let doc = openui_parse_stream(src, true)\n    let store = ui_store_set(ui_store_new(), \"val\", value)\n    vnode_to_html(openui_to_vdom(doc, store))\n}}\n\n@export\npub pure fn diff_openui_json(src Text, old_val Text, new_val Text) Text {{\n    let doc = openui_parse_stream(src, true)\n    let t1 = openui_to_vdom(doc, ui_store_set(ui_store_new(), \"val\", old_val))\n    let t2 = openui_to_vdom(doc, ui_store_set(ui_store_new(), \"val\", new_val))\n    patches_to_json(diff_vdom(t1, t2))\n}}\n\npub fn main() Int {{ 0 }}\n",
                pkg_name
            );
            let html_src = format!(
                "<!doctype html>\n<html><head><meta charset=\"utf-8\"/><title>{} — Tenon OpenUI Web</title></head>\n<body style=\"background:#0b1120;color:#e2e8f0;font-family:system-ui;padding:24px\">\n<h1>{} (Tenon Wasm32 OpenUI)</h1>\n<div id=\"app\">Build with <code>tenon build --target wasm32 --emit-mjs dist/app.mjs -o dist/app.wasm main.tn</code></div>\n<script type=\"module\">\nimport {{ loadTenonWasm }} from './dist/app.mjs';\nconst api = await loadTenonWasm(await (await fetch('./dist/app.wasm')).arrayBuffer());\nconst src = 'root = Card([hdr, m1])\\nhdr = Header(\"{}\", \"Wasm32 ESM Bridge\")\\nm1 = Metric(\"Live\", $val, \"+100%\")\\n';\ndocument.getElementById('app').innerHTML = api.render_openui_html(src, '42');\n</script>\n</body></html>\n",
                pkg_name, pkg_name, pkg_name
            );
            let _ = fs::write(dir.join("main.tn"), wasm_src);
            let _ = fs::write(dir.join("index.html"), html_src);
        }
        "tui" => {
            let tui_src = format!(
                "// {} — Verified Double-Buffered ANSI TUI App\nimport \"std/core/types.tn\"\nimport \"std/ui/vdom.tn\"\nimport \"std/ui/openui.tn\"\nimport \"std/ui/tui.tn\"\n\npub fn main() Int {{\n    let src = \"root = Card([hdr, row])\\nhdr = Header(\\\"{}\\\", \\\"OpenUI -> VDOM -> Double-Buffered TUI\\\")\\nrow = Row([m1, m2])\\nm1 = Metric(\\\"Status\\\", $status, \\\"OK\\\")\\nm2 = Metric(\\\"Leaks\\\", \\\"0\\\", \\\"Perceus\\\")\\n\"\n    let doc = openui_parse_stream(src, true)\n    let b1 = render_vdom_to_tui(openui_to_vdom(doc, ui_store_set(ui_store_new(), \"status\", \"BOOT\")), 64, 14)\n    let b2 = render_vdom_to_tui(openui_to_vdom(doc, ui_store_set(ui_store_new(), \"status\", \"LIVE\")), 64, 14)\n    let diff = tui_diff_ansi(b1, b2)\n    println(tui_buffer_to_plain_text(b2))\n    println(\"ANSI minimal diff bytes = \" ++ int_to_text(len(diff)))\n    0\n}}\n",
                pkg_name, pkg_name
            );
            let test_src = "test fn test_tui_main() {\n    assert main() == 0\n}\n";
            let _ = fs::write(dir.join("main.tn"), tui_src);
            let _ = fs::write(dir.join("main_test.tn"), test_src);
        }
        "gpu" => {
            let gpu_src = format!(
                "// {} — Single-Source Declarative GPU Compute App (`@kernel` + `@gpu_graph`)\n// Emit MSL + WGSL + Browser WebGPU ESM:\n//   tenon build --emit-msl dist/kernels.metal --emit-wgsl dist/kernels.wgsl --emit-webgpu dist/gpu.mjs -o target/{} main.tn\n\n@gpu_struct\npub record ScaleParams {{\n    n    UInt32\n    gain Float32\n}}\n\n@kernel(\"elementwise\")\npub pure fn scale_bias(x List[Float32], bias List[Float32], inout out List[Float32], total UInt32) {{\n    let i = gpu_global_id_x() as Int\n    if i < (total as Int) {{\n        out[i] = x[i] + bias[i]\n    }}\n}}\n\n@kernel(\"elementwise\")\npub pure fn relu_clamp(x List[Float32], inout out List[Float32], total UInt32) {{\n    let i = gpu_global_id_x() as Int\n    if i < (total as Int) {{\n        let v = x[i]\n        out[i] = if v > (0.0 as Float32) {{ v }} else {{ 0.0 as Float32 }}\n    }}\n}}\n\n@gpu_graph\npub pure fn fused_pipeline(x List[Float32], bias List[Float32], total UInt32) List[Float32] {{\n    var biased List[Float32] = list_filled(16, 0.0 as Float32)\n    var out List[Float32] = list_filled(16, 0.0 as Float32)\n    scale_bias(x, bias, biased, total)\n    relu_clamp(biased, out, total)\n    out\n}}\n\npub fn main() Int {{\n    let _ = sys_write_stdout(\"{}: verified @kernel (E0842/E0843) & fused @gpu_graph ready for MSL/WGSL/WebGPU!\\n\")\n    0\n}}\n",
                pkg_name, pkg_name, pkg_name
            );
            let test_src = "test fn test_gpu_main() {\n    assert main() == 0\n}\n";
            let _ = fs::write(dir.join("main.tn"), gpu_src);
            let _ = fs::write(dir.join("main_test.tn"), test_src);
        }
        "cli" => {
            let cli_src = format!(
                "// {} — Verified Tenon CLI Application\n\npub type Range[LO Int, HI Int] = Int where self >= LO && self <= HI\n\npub pure fn clamp_score(x Range[0, 100]) Range[0, 200] {{\n    x * 2\n}}\n\npub fn main() Int {{\n    clamp_score(21)\n}}\n",
                pkg_name
            );
            let test_src = "test fn test_clamp_score() {\n    assert clamp_score(21) == 42\n}\n";
            let _ = fs::write(dir.join("main.tn"), cli_src);
            let _ = fs::write(dir.join("main_test.tn"), test_src);
        }
        other => {
            eprintln!("unknown template `{}` (expected cli|lib|web|gpui|openui-web|tui|gpu)", other);
            return ExitCode::from(2);
        }
    }
    println!("Created Tenon `{}` project -> `{}`", template, dir.display());
    ExitCode::SUCCESS
}

fn cmd_doc(args: &[String]) -> ExitCode {
    let mut target_opt: Option<&str> = None;
    let mut out_dir = PathBuf::from("target/tenon-doc");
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
        eprintln!("usage: tenon doc <file.tn|pkg_dir> [-o <out_dir>] [--format md|html|both]");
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

    let mut md = format!("# Tenon API Reference — `{}`\n\n", target);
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
            "<!doctype html><html><head><meta charset='utf-8'><title>Tenon Docs: {}</title><style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}}h1{{color:#38bdf8}}.item{{background:#1e293b;border-radius:10px;padding:1rem 1.2rem;margin:1rem 0;border:1px solid #334155}}.badge{{display:inline-block;background:#0284c7;color:#fff;font-size:.75rem;padding:2px 8px;border-radius:999px;margin-bottom:.4rem}}code{{color:#f8fafc}}</style></head><body><h1>Tenon API Reference: {}</h1>{}</body></html>",
            target, target, html_items
        );
        let _ = fs::write(out_dir.join("index.html"), html);
    }
    println!("Generated Tenon API docs ({} public item(s)) -> `{}`", count, out_dir.display());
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
        eprintln!("usage: tenon bench <file.tn> [--iters <N>]");
        return ExitCode::from(2);
    };
    let prog = match load_and_parse(file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    };
    let report = check_program(&prog);
    if !report.ok {
        eprintln!("FAIL-CLOSED: verification failed for `{}`", file);
        return ExitCode::from(1);
    }
    let bin = std::env::temp_dir().join(format!("tenon_bench_{}", std::process::id()));
    let mut opts = tenon_codegen::llvm_aot::BuildOptions::default();
    opts.apply_verified_mir(&report.mir);
    let ssa_mir = tenon_mir::lower_program_to_ssa_mir(&prog, &report.mir.to_mir_hints());
    opts.apply_ssa_mir(&ssa_mir);
    let art = match tenon_codegen::llvm_aot::compile_with_options(&prog, &bin, &opts) {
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

fn format_tenon_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut indent: usize = 0;
    let mut prev_blank = false;

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !out.is_empty() && !prev_blank {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        // Count leading closing braces on this line to dedent before printing
        let mut leading_closes = 0usize;
        for ch in trimmed.chars() {
            if ch == '}' {
                leading_closes += 1;
            } else {
                break;
            }
        }
        let line_indent = indent.saturating_sub(leading_closes);
        for _ in 0..line_indent {
            out.push_str("    ");
        }
        out.push_str(trimmed);
        out.push('\n');

        // Scan net `{` / `}` delta outside string literals and `//` comments
        let mut opens = 0usize;
        let mut closes = 0usize;
        let bytes = trimmed.as_bytes();
        let mut idx = 0usize;
        let mut in_str = false;
        while idx < bytes.len() {
            let b = bytes[idx];
            if in_str {
                if b == b'\\' && idx + 1 < bytes.len() {
                    idx += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
            } else {
                if b == b'/' && idx + 1 < bytes.len() && bytes[idx + 1] == b'/' {
                    break;
                }
                if b == b'"' {
                    in_str = true;
                } else if b == b'{' {
                    opens += 1;
                } else if b == b'}' {
                    closes += 1;
                }
            }
            idx += 1;
        }
        indent = indent.saturating_add(opens).saturating_sub(closes);
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

fn cmd_fmt(args: &[String]) -> ExitCode {
    let check_only = args.iter().any(|a| a == "--check");
    let files: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    if files.is_empty() {
        eprintln!("usage: tenon fmt <file.tn> [--check]");
        return ExitCode::from(2);
    }
    let mut dirty = false;
    for file in files {
        let src = match fs::read_to_string(file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error reading `{}`: {}", file, e);
                return ExitCode::from(1);
            }
        };
        if let Err(e) = tenon_syntax::parse(&src) {
            eprintln!("syntax error in `{}`: {}", file, e);
            return ExitCode::from(1);
        }
        let formatted = format_tenon_source(&src);
        if formatted != src {
            if check_only {
                eprintln!("would reformat `{}`", file);
                dirty = true;
            } else {
                if let Err(e) = fs::write(file, &formatted) {
                    eprintln!("error writing `{}`: {}", file, e);
                    return ExitCode::from(1);
                }
                println!("Formatted `{}`", file);
            }
        }
    }
    if dirty {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

async fn cmd_agent(args: &[String]) -> ExitCode {
    let model_arg = args
        .windows(2)
        .find(|w| w[0] == "--model" || w[0] == "-m")
        .map(|w| w[1].as_str())
        .unwrap_or("gpt-6-luna");
    let effort_arg = args
        .windows(2)
        .find(|w| w[0] == "--effort")
        .map(|w| w[1].as_str());
    let spec_file = args
        .windows(2)
        .find(|w| w[0] == "--spec")
        .map(|w| w[1].as_str())
        .unwrap_or("examples/dast_os_kernel/kernel_v2.tn");
    let db_path = args
        .windows(2)
        .find(|w| w[0] == "--db")
        .map(|w| w[1].as_str())
        .unwrap_or(":memory:");
    let session_id = args
        .windows(2)
        .find(|w| w[0] == "--session")
        .map(|w| w[1].as_str())
        .unwrap_or("main");
    let env_file = args
        .windows(2)
        .find(|w| w[0] == "--env-file")
        .map(|w| Path::new(w[1].as_str()));
    let workspace = args
        .windows(2)
        .find(|w| w[0] == "--workspace" || w[0] == "-C")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let allow_outside = args.iter().any(|a| a == "--allow-outside-workspace");
    let single_prompt = args
        .windows(2)
        .find(|w| w[0] == "--prompt" || w[0] == "-p")
        .map(|w| w[1].clone());

    // 1. Load & verify `.tn` distributed kernel manifest (or fall back to default verified manifest if run outside repo)
    let manifest = if Path::new(spec_file).exists() {
        let prog = match load_and_parse(spec_file) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error loading spec `{}`: {}", spec_file, e);
                return ExitCode::from(1);
            }
        };
        let rep = check_program(&prog);
        if !rep.ok {
            eprintln!("FAIL-CLOSED: spec `{}` failed verification.", spec_file);
            return ExitCode::from(1);
        }
        rep.manifest.unwrap_or_else(default_agent_manifest)
    } else {
        default_agent_manifest()
    };

    // 2. Load OpenAI Responses API config (dast-os models: gpt-6-luna / gpt-6.1-sol / gpt-6.1-terra / gpt-6-astra)
    let llm_cfg = match OpenAIResponsesConfig::load(model_arg, env_file, effort_arg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("OpenAI configuration error: {}", e);
            eprintln!("Hint: export OPENAI_API_KEY=... or pass --env-file /path/to/.env");
            return ExitCode::from(1);
        }
    };

    let store = match AuthorityStore::open(Path::new(db_path)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open SQLite authority `{}`: {}", db_path, e);
            return ExitCode::from(1);
        }
    };
    let kernel = Arc::new(UniversalSyncKernel::new(store, manifest));
    let toolkit = AgentToolkit::new(workspace, allow_outside);
    let mut agent = TenonAgentRuntime::new(kernel, llm_cfg, toolkit, session_id);

    // Single-shot mode (`-p "..."`)
    if let Some(prompt) = single_prompt {
        println!(
            "Tenon Agent [model={} effort={} workspace={}]",
            agent.llm_cfg.model,
            agent.llm_cfg.reasoning_effort,
            agent.toolkit.workspace_root.display()
        );
        match agent.run_turn(&prompt, true).await {
            Ok(rep) => {
                let trace_ok = verify_runtime_trace(&agent.kernel.snapshot_trace()).ok;
                println!(
                    "[done] branch=#{} epoch={} rounds={} tools={} tokens(in={} cached={} out={}) cost=${:.6} trace_refinement={}",
                    rep.branch_id,
                    rep.exec_epoch,
                    rep.rounds,
                    rep.tool_calls_executed.len(),
                    rep.usage.input_tokens,
                    rep.usage.cached_tokens,
                    rep.usage.output_tokens,
                    rep.usage.estimated_cost_usd,
                    trace_ok
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("agent error: {}", e);
                return ExitCode::from(1);
            }
        }
    }

    // Interactive CLI REPL Mode!
    println!("==================================================================");
    println!("  Tenon Interactive CLI Agent (dast-os OpenAI Responses API)");
    println!("  Model:     {} (reasoning={})", agent.llm_cfg.model, agent.llm_cfg.reasoning_effort);
    println!("  Workspace: {}", agent.toolkit.workspace_root.display());
    println!("  Tools:     shell, read_file, write_file, edit_file, list_dir, grep_search");
    println!("  Authority: SQLite WAL ({}) | Hard exec_epoch Fencing | Turn DAG", db_path);
    println!("  Commands:  /model <luna|sol|terra|astra>  /state  /trace  /clear  /help  /exit");
    println!("==================================================================");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        print!("\ntenon[{}]> ", agent.llm_cfg.model);
        let _ = io::stdout().flush();

        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => {
                println!("\nBye.");
                break;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("stdin error: {}", e);
                break;
            }
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "exit" | "quit") {
            println!("Bye.");
            break;
        }
        if trimmed == "/help" {
            println!("Commands:");
            println!("  /model <luna|terra|sol|astra|<id>>  Switch OpenAI model (gpt-6-luna / gpt-6.1-terra / gpt-6.1-sol / gpt-6-astra)");
            println!("  /state                              Inspect SQLite Turn DAG branch, epoch, history & receipts");
            println!("  /trace                              Verify live Runtime Trace Refinement invariants");
            println!("  /steer <msg>                        Enqueue P0 steering instruction for next turn");
            println!("  /clear                              Reset conversation context");
            println!("  /exit                               Quit interactive agent");
            continue;
        }
        if let Some(m) = trimmed.strip_prefix("/model ") {
            agent.switch_model(m.trim());
            println!(
                "Switched model -> {} (reasoning={})",
                agent.llm_cfg.model, agent.llm_cfg.reasoning_effort
            );
            continue;
        }
        if trimmed == "/state" || trimmed == "/branch" {
            match agent.kernel.authority.read_session_view(&agent.session_id) {
                Ok(v) => println!(
                    "session={} branch=#{} epoch={} phase={} history_turns={} audit_receipts={} journal_head={}",
                    v.session_id,
                    v.active_branch,
                    v.exec_epoch,
                    v.phase,
                    v.history.len(),
                    v.late_audit_receipts,
                    v.journal_head_seq
                ),
                Err(e) => eprintln!("state error: {}", e),
            }
            continue;
        }
        if trimmed == "/trace" {
            let tr = verify_runtime_trace(&agent.kernel.snapshot_trace());
            println!("{}", serde_json::to_string_pretty(&tr).unwrap());
            continue;
        }
        if let Some(st) = trimmed.strip_prefix("/steer ") {
            let cid = format!("steer_{}", agent.conversation_items.len());
            match agent
                .kernel
                .authority
                .enqueue_steer(&agent.session_id, &cid, st.trim())
            {
                Ok(()) => println!("Enqueued P0 steering instruction."),
                Err(e) => eprintln!("steer error: {}", e),
            }
            continue;
        }
        if trimmed == "/clear" {
            agent.reset_conversation();
            println!("Cleared conversation context.");
            continue;
        }

        // Run live fenced agent turn with Ctrl-C cancellation support!
        let run_fut = agent.run_turn(trimmed, true);
        tokio::select! {
            res = run_fut => {
                match res {
                    Ok(rep) => {
                        println!(
                            "\n[branch=#{} epoch={} rounds={} tools={} in={} cached={} out={} cost=${:.6}]",
                            rep.branch_id,
                            rep.exec_epoch,
                            rep.rounds,
                            rep.tool_calls_executed.len(),
                            rep.usage.input_tokens,
                            rep.usage.cached_tokens,
                            rep.usage.output_tokens,
                            rep.usage.estimated_cost_usd
                        );
                    }
                    Err(e) => eprintln!("\n[agent error] {}", e),
                }
            }
            _ = tokio::signal::ctrl_c() => {
                println!("\n[interrupted] Ctrl-C received; fencing active epoch and opening clean branch...");
                let cid = format!("ctrlc_{}", std::process::id());
                let _ = agent.kernel.authority.interrupt(&agent.session_id, &cid, "(interrupted by Ctrl-C)");
            }
        }
    }
    ExitCode::SUCCESS
}

fn default_agent_manifest() -> tenon_verify::DistributedAppManifest {
    tenon_verify::DistributedAppManifest {
        partitioned_entities: vec!["AgentSession".into()],
        streams: vec![tenon_verify::ResolvedStreamSpec {
            name: "ActiveTurnStream".into(),
            durability: "Volatile".into(),
            db_writes_per_delta: 0,
            slow_consumer_policy: "DropAndResync".into(),
        }],
        views: vec![tenon_verify::ResolvedViewSpec {
            name: "SessionMsgList".into(),
            sync_id: "session.msg_list".into(),
            archetype: tenon_verify::SyncArchetypeKind::FencedIncremental,
            max_items: 50,
            max_payload_bytes: 16 * 1024 * 1024,
            max_frame_bytes: 4 * 1024 * 1024,
            journal_budget_bytes: Some(16 * 1024 * 1024),
            bounded_reset: true,
            uses_anti_join_overlay: true,
        }],
        subscribers: vec![],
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
        let root = std::env::temp_dir().join(format!("tenon_step7_pkg_reg_{}", pid));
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
            pub_pkg.join("tenon.toml"),
            "[package]\nname = \"reg_math\"\nversion = \"1.2.0\"\n",
        )
        .unwrap();
        fs::write(
            pub_pkg.join("math.tn"),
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
            git_pkg.join("tenon.toml"),
            "[package]\nname = \"git_util\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            git_pkg.join("util.tn"),
            "pub pure fn base_val() Int { 10 }\n",
        )
        .unwrap();
        let run_git = |args: &[&str]| -> String {
            let out = std::process::Command::new("git")
                .current_dir(&git_pkg)
                .env("GIT_AUTHOR_NAME", "Tenon Test")
                .env("GIT_AUTHOR_EMAIL", "test@tenon.local")
                .env("GIT_COMMITTER_NAME", "Tenon Test")
                .env("GIT_COMMITTER_EMAIL", "test@tenon.local")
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
            git_pkg.join("util.tn"),
            "pub pure fn base_val() Int { 999 }\n",
        )
        .unwrap();
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "v2"]);

        // 4. Create consumer_app depending on BOTH HTTP registry dep & pinned Git dep
        fs::write(
            app_dir.join("tenon.toml"),
            format!(
                "[package]\nname = \"consumer_app\"\nversion = \"0.1.0\"\n\n[dependencies.reg_math]\nversion = \"^1.0.0\"\nregistry = \"{}\"\n\n[dependencies.git_util]\ngit = \"{}\"\nrev = \"{}\"\n",
                reg_url,
                git_pkg.display(),
                rev1
            ),
        )
        .unwrap();
        fs::write(
            app_dir.join("main.tn"),
            "import reg_math\nimport git_util\n\npub fn main() Int {\n    reg_math.add_hundred(git_util.base_val())\n}\n",
        )
        .unwrap();

        // Sync both remote deps into isolated cache dir
        // Safety: test-scoped cache env var
        let prev_cache = env::var("TENON_CACHE_DIR").ok();
        unsafe { env::set_var("TENON_CACHE_DIR", &cache_dir); }

        let synced = tenon_syntax::sync_all_dependencies(&app_dir, Some(&reg_url))
            .expect("sync HTTP + git dependencies");
        assert_eq!(synced.len(), 2, "expected 2 synced deps: {:?}", synced);

        // Lock & verify lockfile
        let (lock_txt, lock_cnt) = tenon_syntax::generate_lockfile(&app_dir).expect("generate lockfile");
        assert_eq!(lock_cnt, 3, "consumer_app + reg_math + git_util");
        fs::write(app_dir.join("tenon.lock"), &lock_txt).unwrap();
        assert_eq!(tenon_syntax::verify_lockfile(&app_dir).unwrap(), 3);

        // Load, formally verify, JIT, and verify exact result `10 + 100 == 110`!
        let prog = tenon_syntax::load_package(&app_dir.join("main.tn"), tenon_syntax::LoadMode::Production)
            .expect("load consumer_app with remote deps");
        let rep = tenon_verify::check_program(&prog);
        assert!(rep.ok, "consumer_app verify failed: {:?}", rep.diagnostics);
        let jit = tenon_codegen::JitProgram::compile(&prog).expect("JIT consumer_app");
        assert_eq!(jit.call_0("main").unwrap(), 110);

        // Tamper with synced registry dependency -> verify_lockfile MUST Fail-Closed!
        let reg_cached_math = synced
            .iter()
            .find(|(n, _)| n == "reg_math")
            .unwrap()
            .1
            .join("math.tn");
        fs::write(&reg_cached_math, "pub pure fn add_hundred(x Int) Int { x + 9999 }\n").unwrap();
        assert!(
            tenon_syntax::verify_lockfile(&app_dir).is_err(),
            "tampered registry package MUST fail lockfile SHA-256 verification"
        );

        // Restore env & shut down server
        match prev_cache {
            Some(v) => unsafe { env::set_var("TENON_CACHE_DIR", v); },
            None => unsafe { env::remove_var("TENON_CACHE_DIR"); },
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
            "tenon_pkg_private_e2e_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let reg_dir = root.join("private_reg");
        let cache_dir = root.join("cache");
        let creds_file = root.join("credentials.toml");
        fs::create_dir_all(&reg_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let prev_cache = env::var("TENON_CACHE_DIR").ok();
        let prev_creds = env::var("TENON_CREDENTIALS_FILE").ok();
        let prev_tok = env::var("TENON_REGISTRY_TOKEN").ok();
        unsafe {
            env::set_var("TENON_CACHE_DIR", &cache_dir);
            env::set_var("TENON_CREDENTIALS_FILE", &creds_file);
            env::remove_var("TENON_REGISTRY_TOKEN");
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
        fs::write(pkg_c_19.join("tenon.toml"), "[package]\nname = \"pkg_c\"\nversion = \"1.9.0\"\n").unwrap();
        fs::write(pkg_c_19.join("c.tn"), "pub pure fn c_ver() Int { 19 }\n").unwrap();

        fs::write(
            pkg_c_110.join("tenon.toml"),
            format!(
                "[package]\nname = \"pkg_c\"\nversion = \"1.10.0\"\nprivate = true\npublish_registries = [\"corp\"]\n\n[registries.corp]\nurl = \"{}\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(pkg_c_110.join("c.tn"), "pub pure fn c_ver() Int { 110 }\n").unwrap();
        fs::write(pkg_c_110.join("native_helper.c"), "int c_native_magic(void) { return 777; }\n").unwrap();

        fs::write(pkg_c_20.join("tenon.toml"), "[package]\nname = \"pkg_c\"\nversion = \"2.0.0\"\n").unwrap();
        fs::write(pkg_c_20.join("c.tn"), "pub pure fn c_ver() Int { 200 }\n").unwrap();

        fs::write(pkg_priv.join("tenon.toml"), "[package]\nname = \"secret_only\"\nversion = \"0.1.0\"\nprivate = true\n").unwrap();
        fs::write(pkg_priv.join("s.tn"), "pub pure fn s() Int { 1 }\n").unwrap();

        // 2a. Unauthenticated publish MUST fail (401 Unauthorized)
        assert_ne!(
            cmd_pkg(&["publish".into(), pkg_c_19.to_string_lossy().into_owned(), "--registry".into(), reg_url.clone()]),
            ExitCode::SUCCESS,
            "unauthenticated publish to private registry MUST fail"
        );

        // 2b. Login via `tenon pkg login` -> stores 0600 token in credentials.toml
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
            pkg_b.join("tenon.toml"),
            format!(
                "[package]\nname = \"pkg_b\"\nversion = \"1.0.0\"\n\n[dependencies.pkg_c]\nversion = \"^1.0.0\"\nregistry = \"{}\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(
            pkg_b.join("b.tn"),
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
            app_dir.join("tenon.toml"),
            format!(
                "[package]\nname = \"app_transitive\"\nversion = \"0.1.0\"\n\n[registries.corp]\nurl = \"{}\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"corp\"\n",
                reg_url
            ),
        )
        .unwrap();
        fs::write(
            app_dir.join("main.tn"),
            "import pkg_b\npub fn main() Int { pkg_b.from_b() }\n",
        )
        .unwrap();

        let synced = tenon_syntax::sync_dependencies_with_options(&app_dir, None, false)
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
        let (lock_txt, lock_cnt) = tenon_syntax::generate_lockfile(&app_dir).expect("lockfile");
        assert_eq!(lock_cnt, 3, "expected app + pkg_b + pkg_c in lockfile:\n{}", lock_txt);
        fs::write(app_dir.join("tenon.lock"), &lock_txt).unwrap();
        assert_eq!(tenon_syntax::verify_lockfile(&app_dir).unwrap(), 3);

        // Compile & JIT -> must return 110 + 1 = 111 (proving 1.10.0 was loaded transitively!)
        let prog = tenon_syntax::load_package(&app_dir.join("main.tn"), tenon_syntax::LoadMode::Production)
            .expect("load transitive app");
        let rep = tenon_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        let jit = tenon_codegen::JitProgram::compile(&prog).expect("JIT transitive app");
        assert_eq!(jit.call_0("main").unwrap(), 111);

        // 5. Vendor + Offline sync works without network!
        let vendored = tenon_syntax::vendor_dependencies(&app_dir, None).expect("vendor deps");
        assert_eq!(vendored.len(), 2);
        assert!(app_dir.join(".tenon/deps/pkg_c/native_helper.c").is_file());
        tenon_syntax::sync_dependencies_with_options(&app_dir, None, true)
            .expect("offline sync must succeed with vendored deps");

        // 6. Diamond SemVer conflict (`pkg_b` needs `pkg_c ^1.0.0`, `app_conflict` needs `pkg_c ^2.0.0`) -> MUST fail fast!
        let conflict_dir = root.join("app_conflict");
        fs::create_dir_all(&conflict_dir).unwrap();
        fs::write(
            conflict_dir.join("tenon.toml"),
            format!(
                "[package]\nname = \"app_conflict\"\nversion = \"0.1.0\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"{0}\"\n\n[dependencies.pkg_c]\nversion = \"^2.0.0\"\nregistry = \"{0}\"\n",
                reg_url
            ),
        )
        .unwrap();
        let conflict_err = tenon_syntax::sync_dependencies_with_options(&conflict_dir, None, false)
            .expect_err("diamond SemVer conflict MUST error");
        assert!(
            conflict_err.contains("conflict"),
            "expected diamond conflict diagnostic, got: {}",
            conflict_err
        );

        // 7. Root `[patch.pkg_c]` cleanly overrides transitive `pkg_c` without touching `pkg_b`!
        let patch_c = root.join("local_patch_c");
        fs::create_dir_all(&patch_c).unwrap();
        fs::write(patch_c.join("tenon.toml"), "[package]\nname = \"pkg_c\"\nversion = \"1.10.1\"\n").unwrap();
        fs::write(patch_c.join("c.tn"), "pub pure fn c_ver() Int { 500 }\n").unwrap();
        fs::write(
            app_dir.join("tenon.toml"),
            format!(
                "[package]\nname = \"app_transitive\"\nversion = \"0.1.0\"\n\n[registries.corp]\nurl = \"{}\"\n\n[dependencies.pkg_b]\nversion = \"^1.0.0\"\nregistry = \"corp\"\n\n[patch.pkg_c]\npath = \"../local_patch_c\"\n",
                reg_url
            ),
        )
        .unwrap();
        let patched_prog = tenon_syntax::load_package(&app_dir.join("main.tn"), tenon_syntax::LoadMode::Production)
            .expect("load patched app");
        let patched_jit = tenon_codegen::JitProgram::compile(&patched_prog).expect("JIT patched app");
        assert_eq!(patched_jit.call_0("main").unwrap(), 501, "[patch.pkg_c] must override transitive dep");

        // Logout & restore env
        assert_eq!(cmd_pkg(&["logout".into(), "--registry".into(), reg_url.clone()]), ExitCode::SUCCESS);
        match prev_cache {
            Some(v) => unsafe { env::set_var("TENON_CACHE_DIR", v); },
            None => unsafe { env::remove_var("TENON_CACHE_DIR"); },
        }
        match prev_creds {
            Some(v) => unsafe { env::set_var("TENON_CREDENTIALS_FILE", v); },
            None => unsafe { env::remove_var("TENON_CREDENTIALS_FILE"); },
        }
        match prev_tok {
            Some(v) => unsafe { env::set_var("TENON_REGISTRY_TOKEN", v); },
            None => unsafe { env::remove_var("TENON_REGISTRY_TOKEN"); },
        }
        stop.store(true, Ordering::Relaxed);
        let _ = server.join();
        let _ = fs::remove_dir_all(&root);
    }
}
