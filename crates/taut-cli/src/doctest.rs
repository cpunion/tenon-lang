use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "jit")]
use taut_codegen::JitProgram;
use taut_syntax::{
    DocBlockMode, DocCodeBlock, Item, LoadMode, extract_html_blocks, extract_markdown_blocks,
    has_literate_directive, has_no_run_directive, is_html_path, is_literate_module_path,
    is_markdown_path, load_package, load_package_with_overlays, parse,
};
use crate::verify_program_cached;

static DOCTEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct DoctestStats {
    files: usize,
    passed: usize,
    executed: usize,
    compile_fail_passed: usize,
    ignored: usize,
    failed: usize,
}

pub fn cmd_doctest(args: &[String]) -> ExitCode {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut check_only = false;
    let mut verbose = false;

    for arg in args {
        match arg.as_str() {
            "--check-only" | "--no-run" => check_only = true,
            "-v" | "--verbose" => verbose = true,
            "-h" | "--help" => {
                println!(
                    "USAGE:\n  taut doctest <file_or_dir>... [--check-only] [--verbose]\n\n\
                     Extracts and verifies Taut code blocks from Markdown (`.md`, `.taut.md`) and HTML (`.html`) files.\n\
                     Fence/attribute directives: `no_run`, `compile_fail`, `compile_fail=E0XXX`, `ignore`, `group=<name>`.\n\
                     Whole-file literate mode: `.taut.md` or `<!-- taut:literate -->`."
                );
                return ExitCode::SUCCESS;
            }
            s if s.starts_with('-') => {
                eprintln!("unknown option `{}` for `taut doctest`", s);
                return ExitCode::from(2);
            }
            p => paths.push(PathBuf::from(p)),
        }
    }

    if paths.is_empty() {
        paths.push(PathBuf::from("README.md"));
        if Path::new("docs").is_dir() {
            paths.push(PathBuf::from("docs"));
        }
        if Path::new("site").is_dir() {
            paths.push(PathBuf::from("site"));
        }
    }

    let mut doc_files = Vec::new();
    for p in &paths {
        if let Err(e) = collect_doc_files(p, &mut doc_files) {
            eprintln!("error: {}", e);
            return ExitCode::from(1);
        }
    }
    doc_files.sort();
    doc_files.dedup();

    if doc_files.is_empty() {
        eprintln!("no `.md` or `.html` files found");
        return ExitCode::from(1);
    }

    let mut stats = DoctestStats::default();
    for file in &doc_files {
        run_file_doctests(file, check_only, verbose, &mut stats);
    }

    if stats.failed > 0 {
        eprintln!(
            "\nDoctest FAILED: {} failed, {} verified ({} executed, {} compile_fail, {} ignored) across {} file(s)",
            stats.failed,
            stats.passed,
            stats.executed,
            stats.compile_fail_passed,
            stats.ignored,
            stats.files
        );
        ExitCode::from(1)
    } else {
        println!(
            "Doctest PASSED: {} verified ({} executed, {} compile_fail, {} ignored) across {} file(s)",
            stats.passed,
            stats.executed,
            stats.compile_fail_passed,
            stats.ignored,
            stats.files
        );
        ExitCode::SUCCESS
    }
}

fn collect_doc_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !path.exists() {
        return Err(format!("path does not exist: `{}`", path.display()));
    }
    if path.is_file() {
        if is_markdown_path(path) || is_html_path(path) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    let entries = fs::read_dir(path)
        .map_err(|e| format!("failed to read directory `{}`: {}", path.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.')
            || name == "target"
            || name == "node_modules"
            || name == "vendor"
        {
            continue;
        }
        if p.is_dir() {
            collect_doc_files(&p, out)?;
        } else if is_markdown_path(&p) || is_html_path(&p) {
            out.push(p);
        }
    }
    Ok(())
}

struct TestUnit {
    label: String,
    start_line: usize,
    code: String,
    mode: DocBlockMode,
}

fn group_blocks(blocks: Vec<DocCodeBlock>) -> Vec<TestUnit> {
    let mut units: Vec<TestUnit> = Vec::new();
    let mut group_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut group_end_line: BTreeMap<String, usize> = BTreeMap::new();

    for blk in blocks {
        if let Some(gname) = blk.group {
            if let Some(&uidx) = group_idx.get(&gname) {
                let prev_end = group_end_line[&gname];
                let pad_lines = blk.start_line.saturating_sub(prev_end);
                for _ in 0..pad_lines {
                    units[uidx].code.push('\n');
                }
                units[uidx].code.push_str(&blk.code);
                let line_cnt = blk.code.lines().count();
                group_end_line.insert(gname, blk.start_line + line_cnt);
                if matches!(blk.mode, DocBlockMode::NoRun)
                    && units[uidx].mode == DocBlockMode::Run
                {
                    units[uidx].mode = DocBlockMode::NoRun;
                } else if matches!(blk.mode, DocBlockMode::CompileFail(_)) {
                    units[uidx].mode = blk.mode;
                }
            } else {
                let line_cnt = blk.code.lines().count();
                let uidx = units.len();
                group_idx.insert(gname.clone(), uidx);
                group_end_line.insert(gname.clone(), blk.start_line + line_cnt);
                units.push(TestUnit {
                    label: format!("group:{}", gname),
                    start_line: blk.start_line,
                    code: blk.code,
                    mode: blk.mode,
                });
            }
        } else {
            units.push(TestUnit {
                label: blk.label.unwrap_or_else(|| format!("line_{}", blk.start_line)),
                start_line: blk.start_line,
                code: blk.code,
                mode: blk.mode,
            });
        }
    }

    units
}

fn run_file_doctests(path: &Path, check_only: bool, verbose: bool, stats: &mut DoctestStats) {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("FAIL `{}`: {}", path.display(), e);
            stats.failed += 1;
            return;
        }
    };

    let is_md = is_markdown_path(path);
    let is_literate_whole =
        is_md && (is_literate_module_path(path) || has_literate_directive(&raw));

    if is_literate_whole {
        stats.files += 1;
        let blocks = extract_markdown_blocks(&raw);
        let run_allowed = !check_only && !has_no_run_directive(&raw);
        match load_package(path, LoadMode::Test) {
            Ok(prog) => {
                let (rep, _) = verify_program_cached(&prog);
                if !rep.ok {
                    eprintln!("FAIL `{}` (literate module):", path.display());
                    for d in &rep.diagnostics {
                        eprintln!("  [{}] line {}: {}", d.code, d.span.line, d.message);
                    }
                    stats.failed += 1;
                } else {
                    let mut exec_ok = true;
                    let mut did_exec = false;
                    if run_allowed {
                        if let Err(e) = execute_program_tests_or_main(&prog, &mut did_exec) {
                            eprintln!("FAIL `{}` (literate run): {}", path.display(), e);
                            exec_ok = false;
                            stats.failed += 1;
                        }
                    }
                    if exec_ok {
                        stats.passed += 1;
                        if did_exec {
                            stats.executed += 1;
                        }
                        if verbose {
                            println!(
                                "  [OK] {} (literate{})",
                                path.display(),
                                if did_exec { ", executed" } else { "" }
                            );
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("FAIL `{}` (literate load): {}", path.display(), e);
                stats.failed += 1;
            }
        }
        // Also verify any explicit `compile_fail` blocks inside the literate doc
        for blk in blocks {
            match blk.mode {
                DocBlockMode::Ignore => stats.ignored += 1,
                DocBlockMode::CompileFail(ref expected) => {
                    verify_compile_fail_snippet(
                        path,
                        blk.label.as_deref().unwrap_or("compile_fail"),
                        blk.start_line,
                        &blk.code,
                        expected.as_deref(),
                        verbose,
                        stats,
                    );
                }
                _ => {}
            }
        }
        return;
    }

    let blocks = if is_md {
        extract_markdown_blocks(&raw)
    } else if is_html_path(path) {
        extract_html_blocks(&raw)
    } else {
        return;
    };

    if blocks.is_empty() {
        return;
    }
    stats.files += 1;

    let units = group_blocks(blocks);
    for unit in units {
        match unit.mode {
            DocBlockMode::Ignore => {
                stats.ignored += 1;
            }
            DocBlockMode::CompileFail(ref expected) => {
                verify_compile_fail_snippet(
                    path,
                    &unit.label,
                    unit.start_line,
                    &unit.code,
                    expected.as_deref(),
                    verbose,
                    stats,
                );
            }
            DocBlockMode::Run | DocBlockMode::NoRun => {
                let should_run = !check_only && unit.mode == DocBlockMode::Run;
                verify_positive_snippet(
                    path,
                    &unit.label,
                    unit.start_line,
                    &unit.code,
                    should_run,
                    verbose,
                    stats,
                );
            }
        }
    }
}

/// Build an isolated snippet source preserving the original 1-based `start_line`
/// so parse/check errors point directly to the line inside the `.md` / `.html` document.
/// Returns `(prepared_source, has_user_entry)`.
fn prepare_snippet_source(raw_code: &str, start_line: usize) -> (String, bool) {
    let prefix = "\n".repeat(start_line.saturating_sub(1));
    let has_entry = raw_code.contains("fn main") || raw_code.contains("@test");

    if has_entry {
        return (format!("{}{}", prefix, raw_code), true);
    }

    // If it already parses cleanly as top-level Taut items (types, records, fns, imports, ...),
    // keep exact line alignment and just append a dummy `pub fn main() Int { 0 }`.
    if parse(raw_code).is_ok() {
        return (
            format!("{}{}\npub fn main() Int {{ 0 }}\n", prefix, raw_code),
            false,
        );
    }

    // Otherwise, try splitting leading `import ...` lines and wrapping the body in `pub fn main() Int { ... }`.
    let mut imports = Vec::new();
    let mut body = Vec::new();
    let mut seen_non_import = false;
    for line in raw_code.lines() {
        let t = line.trim();
        if !seen_non_import && (t.is_empty() || t.starts_with("//") || t.starts_with("import ")) {
            imports.push(line);
        } else {
            seen_non_import = true;
            body.push(line);
        }
    }
    let wrapped_plain = format!(
        "{}\npub fn main() Int {{\n{}\n    0\n}}\n",
        imports.join("\n"),
        body.join("\n")
    );
    if parse(&wrapped_plain).is_ok() {
        // Note: `pub fn main() Int {` shifts body lines by +1, acceptable for bare-statement fragments.
        return (format!("{}{}", prefix, wrapped_plain), false);
    }

    // Fall back to raw top-level form so the real parse error surfaces cleanly!
    (
        format!("{}{}\npub fn main() Int {{ 0 }}\n", prefix, raw_code),
        false,
    )
}

fn load_snippet_program(src: String) -> Result<taut_syntax::Program, String> {
    let id = DOCTEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let synth_path = std::env::temp_dir().join(format!(
        "__taut_doctest_{}_{}.taut",
        std::process::id(),
        id
    ));
    let mut overlays = BTreeMap::new();
    overlays.insert(synth_path.clone(), src);
    load_package_with_overlays(&synth_path, LoadMode::Test, &BTreeMap::new(), &overlays)
}

fn execute_program_tests_or_main(
    prog: &taut_syntax::Program,
    did_exec: &mut bool,
) -> Result<(), String> {
    let test_fns: Vec<(String, bool)> = prog
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Fn(f) if f.is_test && f.params.is_empty() => {
                let returns_int = f
                    .ret_ty
                    .as_ref()
                    .is_some_and(|t| t.display_name() != "Unit");
                Some((f.name.clone(), returns_int))
            }
            _ => None,
        })
        .collect();
    let main_info: Option<bool> = prog.items.iter().find_map(|it| match it {
        Item::Fn(f) if f.name == "main" && f.params.is_empty() => {
            let returns_int = f
                .ret_ty
                .as_ref()
                .is_some_and(|t| t.display_name() != "Unit");
            Some(returns_int)
        }
        _ => None,
    });

    if test_fns.is_empty() && main_info.is_none() {
        return Ok(());
    }

    #[cfg(not(feature = "jit"))]
    {
        let _ = (prog, did_exec, &test_fns, &main_info);
        return Err(
            "doctest JIT execution requires the `jit` feature (rebuild with `--features jit` or pass `--check-only`)"
                .to_string(),
        );
    }

    #[cfg(feature = "jit")]
    {
    let jit = JitProgram::compile(prog).map_err(|e| format!("JIT compile failed: {}", e))?;
    for (tf, returns_int) in &test_fns {
        *did_exec = true;
        let rc = jit
            .call_0(tf)
            .map_err(|e| format!("test `{}` trapped: {}", tf, e))?;
        if *returns_int && rc != 0 {
            return Err(format!("test `{}` returned non-zero ({})", tf, rc));
        }
    }
    if let Some(returns_int) = main_info {
        *did_exec = true;
        let rc = jit
            .call_0("main")
            .map_err(|e| format!("`main()` trapped: {}", e))?;
        if returns_int && rc != 0 {
            return Err(format!("`main()` returned non-zero ({})", rc));
        }
    }
    Ok(())
    }
}

fn verify_positive_snippet(
    path: &Path,
    label: &str,
    start_line: usize,
    raw_code: &str,
    should_run: bool,
    verbose: bool,
    stats: &mut DoctestStats,
) {
    let (prepared, has_user_entry) = prepare_snippet_source(raw_code, start_line);
    let prog = match load_snippet_program(prepared) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAIL `{}:{}` [{}]: {}", path.display(), start_line, label, e);
            stats.failed += 1;
            return;
        }
    };
    let (rep, _) = verify_program_cached(&prog);
    if !rep.ok {
        eprintln!(
            "FAIL `{}:{}` [{}]: verification failed:",
            path.display(),
            start_line,
            label
        );
        for d in &rep.diagnostics {
            eprintln!("  [{}] line {}: {}", d.code, d.span.line, d.message);
        }
        stats.failed += 1;
        return;
    }

    let mut did_exec = false;
    if should_run && has_user_entry {
        if let Err(e) = execute_program_tests_or_main(&prog, &mut did_exec) {
            eprintln!(
                "FAIL `{}:{}` [{}] (run): {}",
                path.display(),
                start_line,
                label,
                e
            );
            stats.failed += 1;
            return;
        }
    }

    stats.passed += 1;
    if did_exec {
        stats.executed += 1;
    }
    if verbose {
        println!(
            "  [OK] {}:{} [{}]{}",
            path.display(),
            start_line,
            label,
            if did_exec { " (executed)" } else { "" }
        );
    }
}

fn verify_compile_fail_snippet(
    path: &Path,
    label: &str,
    start_line: usize,
    raw_code: &str,
    expected_code: Option<&str>,
    verbose: bool,
    stats: &mut DoctestStats,
) {
    let (prepared, _) = prepare_snippet_source(raw_code, start_line);
    match load_snippet_program(prepared) {
        Err(err) => {
            if let Some(exp) = expected_code {
                if !err.contains(exp) {
                    eprintln!(
                        "FAIL `{}:{}` [{}]: expected error `{}`, got load/parse error: {}",
                        path.display(),
                        start_line,
                        label,
                        exp,
                        err
                    );
                    stats.failed += 1;
                    return;
                }
            }
            stats.passed += 1;
            stats.compile_fail_passed += 1;
            if verbose {
                println!(
                    "  [OK] {}:{} [{}] (compile_fail verified)",
                    path.display(),
                    start_line,
                    label
                );
            }
        }
        Ok(prog) => {
            let (rep, _) = verify_program_cached(&prog);
            if rep.ok {
                eprintln!(
                    "FAIL `{}:{}` [{}]: marked `compile_fail`{} but compiled & verified cleanly!",
                    path.display(),
                    start_line,
                    label,
                    expected_code
                        .map(|c| format!("={}", c))
                        .unwrap_or_default()
                );
                stats.failed += 1;
                return;
            }
            if let Some(exp) = expected_code {
                if !rep.diagnostics.iter().any(|d| d.code == exp) {
                    let got: Vec<&str> = rep.diagnostics.iter().map(|d| d.code.as_str()).collect();
                    eprintln!(
                        "FAIL `{}:{}` [{}]: expected diagnostic `{}`, got {:?}",
                        path.display(),
                        start_line,
                        label,
                        exp,
                        got
                    );
                    stats.failed += 1;
                    return;
                }
            }
            stats.passed += 1;
            stats.compile_fail_passed += 1;
            if verbose {
                println!(
                    "  [OK] {}:{} [{}] (compile_fail{} verified)",
                    path.display(),
                    start_line,
                    label,
                    expected_code
                        .map(|c| format!("={}", c))
                        .unwrap_or_default()
                );
            }
        }
    }
}
