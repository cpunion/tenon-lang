use super::common::{load_and_parse, verify_program_cached};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
#[cfg(feature = "jit")]
use taut_codegen::JitProgram;
use taut_syntax::{Item, discover_test_packages, load_program_for_test};

pub(crate) fn cmd_run(args: &[String]) -> ExitCode {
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

    #[cfg(not(feature = "jit"))]
    {
        let _ = (&prog, &report);
        eprintln!(
            "error: `taut run` requires the Cranelift `jit` feature (rebuild with `--features jit`, or compile natively via `taut build {}`).",
            file
        );
        return ExitCode::from(1);
    }

    #[cfg(feature = "jit")]
    {
    let mut jit_prog = prog.clone();
    if let Err(e) = taut_gpu::gpu_shader::inline_embedded_gpu_shaders_with_mir(
        &mut jit_prog,
        Some(&report.mir),
    ) {
        eprintln!("gpu shader inline error: {}", e);
        return ExitCode::from(1);
    }
    taut_rt::perceus::reset_stats();
    let jit = match JitProgram::compile(&jit_prog) {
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
    taut_rt::perceus::set_abort_on_host_error(true);
    let call_res = jit.call_0("main");
    taut_rt::perceus::set_abort_on_host_error(false);
    match call_res {
        Ok(val) => {
            let st = taut_rt::perceus::snapshot_stats();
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
}

pub(crate) fn cmd_test(args: &[String]) -> ExitCode {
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

        #[cfg(not(feature = "jit"))]
        {
            let _ = (&prog, &report, check_leaks, &mut total_passed);
            eprintln!(
                "FAIL `{}`: `taut test` JIT execution requires the `jit` feature (rebuild with `--features jit`)",
                pkg.display()
            );
            total_failed += selected.len();
            continue;
        }

        #[cfg(feature = "jit")]
        {
        let mut jit_prog = prog.clone();
        if let Err(e) = taut_gpu::gpu_shader::inline_embedded_gpu_shaders_with_mir(
        &mut jit_prog,
        Some(&report.mir),
    ) {
            eprintln!("FAIL `{}` gpu shader inline error: {}", pkg.display(), e);
            total_failed += selected.len();
            continue;
        }
        let jit = match JitProgram::compile(&jit_prog) {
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
            taut_rt::perceus::reset_stats();
            match jit.call_0(name) {
                Ok(_) => {
                    let elapsed = t0.elapsed();
                    let st = taut_rt::perceus::snapshot_stats();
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


pub(crate) fn cmd_bench(args: &[String]) -> ExitCode {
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
    let mut opts = taut_llvm::llvm_aot::BuildOptions::default();
    opts.apply_verified_mir(&report.mir);
    let ssa_mir = taut_mir::lower_program_to_ssa_mir(&prog, &report.mir.to_mir_hints());
    opts.apply_ssa_mir(&ssa_mir);
    let art = match taut_llvm::llvm_aot::compile_with_options(&prog, &bin, &opts) {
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

