use super::common::{
    disk_cache_enabled, emit_sarif_report, format_rich_diagnostic, load_and_parse,
    modelcheck_program_cached,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use taut_evolve::{append_evolution_lock, check_evolution, emit_expand_contract_sql};
use taut_syntax::Item;
use taut_verify::{
    ProofTier, check_program, export_kernel_proof_bundle_with_witnesses, export_program_quint_specs,
    export_program_tla_specs, export_quint_specs, export_tla_specs, run_all_protocol_checks,
};

pub(crate) fn cmd_check(args: &[String]) -> ExitCode {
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
        let vdir = taut_syntax::cache::verify_cache_dir();
        taut_verify::check_program_cached_on_disk(&prog, &vdir)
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
        match export_kernel_proof_bundle_with_witnesses(
            &pdir,
            &report.proofs,
            &certs,
            &report.kernel_witnesses,
        ) {
            Ok(kn) => println!(
                "Exported {} minimal-TCB kernel proof certificate(s) -> `{}`",
                kn,
                pdir.join("kernel_proofs.json").display()
            ),
            Err(e) => eprintln!("warning: failed to export kernel proof bundle: {}", e),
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
                ", mir_cfg={} proved/{} ast_fallback ({:.1}% MIR)",
                ms.mir_proved,
                ms.mir_unsupported_fallback,
                ms.mir_coverage_pct()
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
        if use_disk_cache {
            taut_syntax::cache::maybe_spawn_async_gc(&taut_syntax::cache::cache_root());
        }
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}


pub(crate) fn cmd_evolve(args: &[String]) -> ExitCode {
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

pub(crate) fn cmd_modelcheck(args: &[String]) -> ExitCode {
    let as_json = args.iter().any(|a| a == "--json");
    let no_cache = args.iter().any(|a| a == "--no-cache");
    let export_dir = args
        .windows(2)
        .find(|w| w[0] == "--export-tla")
        .map(|w| w[1].as_str());
    let export_quint_dir = args
        .windows(2)
        .find(|w| w[0] == "--export-quint")
        .map(|w| w[1].as_str());
    let backend = args
        .windows(2)
        .find(|w| w[0] == "--backend")
        .map(|w| w[1].as_str())
        .unwrap_or("rust");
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
        if a == "--export-tla" || a == "--export-quint" || a == "--backend" || a == "--replay" {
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
        let mut exp = if let Some(dir) = export_dir {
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
        if let Some(qdir) = export_quint_dir {
            match export_program_quint_specs(&prog, Path::new(qdir)) {
                Ok(files) => exp.extend(files),
                Err(e) => {
                    eprintln!("failed to export Quint specs: {}", e);
                    return ExitCode::from(1);
                }
            }
        } else if backend == "quint" {
            let tmp_q = std::env::temp_dir().join("taut_quint_specs");
            if let Ok(files) = export_program_quint_specs(&prog, &tmp_q) {
                exp.extend(files);
            }
        }
        (rep, exp, hit)
    } else {
        let rep = run_all_protocol_checks();
        let mut exp = if let Some(dir) = export_dir {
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
        if let Some(qdir) = export_quint_dir {
            match export_quint_specs(Path::new(qdir)) {
                Ok(files) => exp.extend(files),
                Err(e) => {
                    eprintln!("failed to export Quint specs: {}", e);
                    return ExitCode::from(1);
                }
            }
        } else if backend == "quint" {
            let tmp_q = std::env::temp_dir().join("taut_quint_specs");
            if let Ok(files) = export_quint_specs(&tmp_q) {
                exp.extend(files);
            }
        }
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
        println!("Exported formal protocol specs (TLA+/Quint):");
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


pub(crate) fn cmd_verify_proofs(args: &[String]) -> ExitCode {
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
        eprintln!("usage: taut verify-proofs <proof_dir> [--solver kernel|z3|cvc5|all|auto]");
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

