use crate::l0::{AbsInt, Interval, L0Env, L0Result};
use crate::mir::{
    MirFnSummary, VerifiedMir, access_paths_overlap, analyze_function_escapes,
    compute_stack_promotable_vars, extract_access_path, prove_binop_no_overflow,
    type_expr_to_linear_name, verify_arena_function, verify_checkfree_function,
    verify_fip_function, verify_linear_tokens,
};
use crate::smt::{SmtOutcome, SmtQuery};
use crate::sync_solver::{DistributedAppManifest, solve_distributed_manifest};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use taut_syntax::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProofTier {
    L0Fast,
    L1Smt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofRecord {
    pub obligation: String,
    pub tier: ProofTier,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostic {
    pub code: String,
    pub message: String,
    pub span: Span,
    pub notes: Vec<String>,
    pub counterexample: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CastVerdict {
    /// Statically proved `src <: dst` (zero runtime check, returns `T`).
    Infallible,
    /// Partial overlap: requires runtime check returning `Result[T, Text]`.
    Fallible,
    /// Provably disjoint (`src ∩ dst == ∅`): cast can never succeed (`E0416`).
    Disjoint(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub ok: bool,
    pub proofs: Vec<ProofRecord>,
    pub diagnostics: Vec<Diagnostic>,
    pub manifest: Option<DistributedAppManifest>,
    /// Byte offsets (`span.start`) of `target[index]` expressions statically proved in-bounds (`0 <= i < len(target)`).
    #[serde(default)]
    pub proved_safe_indices: BTreeSet<usize>,
    /// Byte offsets (`span.start`) of `refine_cast[T](x)` / `x as? T` statically proved infallible (`S <: T`).
    #[serde(default)]
    pub infallible_casts: BTreeSet<usize>,
    /// Resolved display type name for every `refine_cast[T](x)` call (`T` vs `Result[T, Text]`).
    #[serde(default)]
    pub refine_cast_types: BTreeMap<usize, String>,
    /// Unified verified middle-end IR facts (bounds elision, overflow-free ops, Tier-2 escape analysis, `@mem.fip`).
    #[serde(default)]
    pub mir: VerifiedMir,
}

use crate::checker_builtins::{BUILTIN_SIGS, is_unsafe_builtin, lookup_builtin};

fn named_ty(name: &str) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args: Vec::new(),
        span: Span::default(),
    }
}

fn generic_ty(name: &str, args: Vec<TypeExpr>) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args,
        span: Span::default(),
    }
}

pub fn check_program(program: &Program) -> CheckReport {
    check_program_with_options(program, false, false)
}

pub(crate) fn check_program_with_options(
    program: &Program,
    force_serial: bool,
    bypass_fn_cache: bool,
) -> CheckReport {
    let mut ctx = CheckerCtx::new(program);
    ctx.check_all_with_options(program, force_serial, bypass_fn_cache);

    // Compile-time ghost field non-interference check (`E0703`):
    // ensures `ghost` record fields cannot influence production branches, loops, non-ghost writes,
    // return values, or side effects before Cranelift/LLVM runtime layout erasure.
    for diag in crate::ghost::check_ghost_field_non_interference(program) {
        ctx.diagnostics.push(diag);
    }
    let mut f64_shader_items = BTreeSet::new();
    for item in &program.items {
        match item {
            Item::Record(r) if taut_syntax::has_gpu_struct(&r.attrs) => {
                if r.fields.iter().any(|f| ctx.kernel_type_uses_scalar(&f.ty, ScalarKind::F64, &mut BTreeSet::new())) {
                    f64_shader_items.insert(r.name.clone());
                }
                if r.fields.iter().any(|f| ctx.kernel_type_uses_scalar(&f.ty, ScalarKind::BF16, &mut BTreeSet::new())) {
                    ctx.bf16_shader_items.insert(r.name.clone());
                }
            }
            Item::Fn(f) if crate::gpu_graph::has_gpu_graph_attr(&f.attrs) => {
                if f.params.iter().map(|p| &p.ty).chain(f.ret_ty.iter()).any(|ty|
                    ctx.kernel_type_uses_scalar(ty, ScalarKind::F64, &mut BTreeSet::new())) {
                    f64_shader_items.insert(f.name.clone());
                }
            }
            _ => {}
        }
    }

    // Surface structured diagnostics emitted during module attribute resolution or `@comptime.check` hooks
    // (e.g. `E0216` unknown/unimported attribute, `P2010`/`P2014` from `std/sync/topology.taut`,
    // `E0953` from `std/lock/lock.taut`, or custom diagnostics from user domain libraries!).
    for cd in &program.comptime_diagnostics {
        ctx.diagnostics.push(Diagnostic {
            code: cd.code.clone(),
            message: cd.message.clone(),
            span: cd.span,
            notes: cd.notes.clone(),
            counterexample: BTreeMap::new(),
        });
    }

    // Read Derived DistributedAppManifest emitted by pure-Taut `std/sync/topology.taut`
    let manifest = match solve_distributed_manifest(program) {
        Ok(m) => m,
        Err(errs) => {
            for e in errs {
                ctx.diagnostics.push(e);
            }
            None
        }
    };

    // Run Protocol / Lock-Lattice / Executable StateMachine Model Checks (Fail-Closed!)
    // Ensures `taut check`, `taut build`, `taut test`, and `taut lsp` NEVER silently exit 0
    // on violated protocol invariants, invalid negative controls, or fail-closed `Unknown` outcomes.
    let has_comptime_lock_diag = program.comptime_diagnostics.iter().any(|d| d.code == "E0953");
    let proto_report = crate::modelcheck::check_program_protocols(program);
    for c in &proto_report.cases {
        let span = c.diagnostic_span.unwrap_or(Span::new(0, 0, 1, 1));
        if c.passed {
            ctx.proofs.push(ProofRecord {
                obligation: format!(
                    "modelcheck({:?}, {} states): {} :: {}",
                    c.verdict, c.states_explored, c.protocol, c.case_name
                ),
                tier: ProofTier::L1Smt,
                span,
            });
        } else {
            if c.protocol.starts_with("Lock") && has_comptime_lock_diag {
                continue;
            }
            let (code, headline) = match c.verdict {
                crate::modelcheck::ModelCheckVerdict::Unknown => (
                    "E0951",
                    format!(
                        "model check `{}` :: `{}` returned Unknown (fail-closed): {}",
                        c.protocol,
                        c.case_name,
                        c.reason.as_deref().unwrap_or("exploration incomplete or unsupported construct")
                    ),
                ),
                crate::modelcheck::ModelCheckVerdict::CounterexampleFound if c.protocol.starts_with("Lock") => (
                    "E0953",
                    format!(
                        "lock ordering violation in `{}` :: `{}`: {}",
                        c.protocol,
                        c.case_name,
                        c.reason
                            .as_deref()
                            .or(c.violated_invariant.as_deref())
                            .unwrap_or("lock lattice violated")
                    ),
                ),
                crate::modelcheck::ModelCheckVerdict::CounterexampleFound if c.expect_violation => (
                    "E0952",
                    format!(
                        "negative-control fault `{}` :: `{}` failed validation: {}",
                        c.protocol,
                        c.case_name,
                        c.reason.as_deref().unwrap_or("fault did not trigger expected invariant")
                    ),
                ),
                crate::modelcheck::ModelCheckVerdict::CounterexampleFound => (
                    "E0950",
                    format!(
                        "protocol invariant `{}` violated in `{}` :: `{}` ({} states explored)",
                        c.violated_invariant.as_deref().unwrap_or("<unknown>"),
                        c.protocol,
                        c.case_name,
                        c.states_explored
                    ),
                ),
                _ => (
                    "E0952",
                    format!(
                        "negative-control fault `{}` :: `{}` did not violate any invariant ({} states explored)",
                        c.protocol, c.case_name, c.states_explored
                    ),
                ),
            };
            let mut notes = Vec::new();
            if let Some(r) = &c.reason {
                if !headline.contains(r.as_str()) {
                    notes.push(r.clone());
                }
            }
            if !c.counterexample_trace.is_empty() {
                notes.push(format!(
                    "counterexample trace: {}",
                    c.counterexample_trace.join(" -> ")
                ));
            }
            if let Some(last_state) = c.counterexample_states.last() {
                notes.push(format!("violating state: {}", last_state));
            }
            ctx.diagnostics.push(Diagnostic {
                code: code.into(),
                message: headline,
                span,
                notes,
                counterexample: BTreeMap::new(),
            });
        }
    }

    // Polish verification diagnostics: sanitize counterexample models to business-level
    // variables (stripping internal SSA/temp symbols & unrelated global constants, formatting
    // flattened fields as `order.qty`) and explicitly classify concrete refutation vs
    // fail-closed undetermined obligations.
    polish_diagnostics_for_program(program, &mut ctx.diagnostics);

    let refine_cast_types: BTreeMap<usize, String> = ctx
        .refine_cast_types
        .into_iter()
        .map(|(k, v)| (k, v.display_name()))
        .collect();
    let mir = VerifiedMir {
        proved_safe_indices: ctx.proved_safe_indices.clone(),
        proved_no_overflow: ctx.proved_no_overflow.clone(),
        infallible_casts: ctx.infallible_casts.clone(),
        refine_cast_types: refine_cast_types.clone(),
        non_escaping_vars: ctx.non_escaping_vars,
        stack_promotable_vars: ctx.stack_promotable_vars,
        fip_verified_fns: ctx.fip_verified_fns,
        arena_verified_fns: ctx.arena_verified_fns,
        checkfree_verified_fns: ctx.checkfree_verified_fns,
        gpu_graphs: ctx.gpu_graphs,
        bf16_shader_items: Some(ctx.bf16_shader_items),
        f64_shader_items,
        fn_summaries: ctx.fn_summaries,
    };

    // Flush batched SMT VC disk cache once at the end of module verification (eliminates O(N^2) writes).
    crate::smt::flush_vc_disk_cache();

    CheckReport {
        ok: ctx.diagnostics.is_empty(),
        proofs: ctx.proofs,
        diagnostics: ctx.diagnostics,
        manifest,
        proved_safe_indices: ctx.proved_safe_indices,
        infallible_casts: ctx.infallible_casts,
        refine_cast_types,
        mir,
    }
}

/// Standalone refinement subsumption check between two types in `program` (used by `taut-codegen`
/// and `taut lsp` for `refine_cast[T](x)` / `as?` lowering and hover).
pub fn check_type_subsumption(program: &Program, src_ty: &TypeExpr, dst_ty: &TypeExpr) -> CastVerdict {
    let ctx = CheckerCtx::new(program);
    ctx.eval_type_subsumption(src_ty, dst_ty)
}

/// Shared compiler-frontend static type/name/call/method oracle used by `evolve.rs` so
/// evolution verification reuses the exact frontend checker (`E02xx`/`E03xx`/`E05xx`) and
/// expression type inference instead of maintaining a divergent static checker.
pub(crate) struct FrontendTypeOracle {
    ctx: CheckerCtx,
}

impl FrontendTypeOracle {
    pub(crate) fn new(program: &Program) -> Self {
        let mut expanded = program.clone();
        taut_syntax::expand_derives(&mut expanded);
        let mut ctx = CheckerCtx::new(&expanded);
        // Standalone evolution files often implement `Eq` without importing `std/core/ops.taut`;
        // register the standard prelude `Eq` interface if the file did not define one explicitly.
        if !ctx.interfaces.contains_key("Eq") {
            if let Ok(prelude) = taut_syntax::parse("interface Eq { fn eq(self, other Self) Bool }") {
                if let Some(Item::Interface(iface)) = prelude.items.into_iter().next() {
                    Arc::make_mut(&mut ctx.interfaces).insert("Eq".into(), iface);
                }
            }
        }
        Self { ctx }
    }

    /// Runs the compiler frontend static checker and returns unconditional static
    /// type/name/arity/method/exhaustiveness/interface diagnostics (`E02xx`/`E03xx`/`E05xx`).
    pub(crate) fn audit_static_diagnostics(&mut self, program: &Program) -> Vec<Diagnostic> {
        self.ctx.diagnostics.clear();
        self.ctx.check_all(program);
        self.ctx
            .diagnostics
            .iter()
            .filter(|d| {
                d.code.starts_with("E02")
                    || d.code.starts_with("E03")
                    || d.code.starts_with("E05")
            })
            .cloned()
            .collect()
    }

    #[allow(dead_code)]
    pub(crate) fn infer_expr_type(
        &self,
        expr: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        self.ctx.infer_expr_type(expr, var_types)
    }
}

/// Synthesizes runnable minimal `test fn` regression tests directly from Z3 counterexamples
/// (`taut check --emit-repro-test <out.taut>`), binding concrete counterexample values directly
/// to the enclosing function's parameters so the generated test executes immediately.
pub fn emit_repro_test_from_diagnostics(
    source_label: &str,
    program: Option<&Program>,
    diags: &[Diagnostic],
) -> String {
    let mut out = format!(
        "// Auto-generated by Taut Counterexample-to-Test (`--emit-repro-test`) from `{}`\n\n",
        source_label
    );
    let mut fns: Vec<&FnDecl> = Vec::new();
    let mut records: BTreeMap<String, &RecordDecl> = BTreeMap::new();
    if let Some(prog) = program {
        for item in &prog.items {
            match item {
                Item::Fn(f) => fns.push(f),
                Item::Record(r) => {
                    records.insert(r.name.clone(), r);
                }
                _ => {}
            }
        }
    }
    let mut count = 0usize;
    for d in diags {
        if d.counterexample.is_empty() {
            continue;
        }
        count += 1;
        out.push_str(&format!(
            "// Reproduces {} at line {}: {}\n",
            d.code, d.span.line, d.message
        ));
        // Find the enclosing function covering `d.span` (or nearest preceding fn by line)
        let target_fn = fns
            .iter()
            .copied()
            .filter(|f| f.span.line <= d.span.line)
            .max_by_key(|f| f.span.line);

        let fn_test_name = if let Some(f) = target_fn {
            let clean_fn: String = f
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                .collect();
            format!("repro_{}_{}", clean_fn, count)
        } else {
            format!("repro_counterexample_{}", count)
        };

        out.push_str(&format!("@test fn {}() {{\n", fn_test_name));
        let ce_val = |name: &str| -> Option<String> {
            d.counterexample
                .get(name)
                .or_else(|| d.counterexample.get(&format!("{}_0", name)))
                .cloned()
        };

        if let Some(f) = target_fn {
            let mut call_args = Vec::new();
            for p in &f.params {
                let p_var = format!("ce_{}", p.name);
                if let Some(v) = ce_val(&p.name) {
                    let kw = if p.is_inout { "var" } else { "let" };
                    out.push_str(&format!("    {} {} = {}\n", kw, p_var, v));
                    call_args.push(p_var);
                } else if let TypeExpr::Named { name: rname, .. } = &p.ty {
                    if let Some(rdecl) = records.get(rname) {
                        let mut f_inits = Vec::new();
                        for rf in &rdecl.fields {
                            let fv = ce_val(&format!("{}__{}", p.name, rf.name))
                                .or_else(|| ce_val(&format!("{}.{}", p.name, rf.name)))
                                .or_else(|| ce_val(&rf.name))
                                .unwrap_or_else(|| default_literal_for_ty(&rf.ty));
                            f_inits.push(format!("{} = {}", rf.name, fv));
                        }
                        let kw = if p.is_inout { "var" } else { "let" };
                        out.push_str(&format!(
                            "    {} {} = {} {{ {} }}\n",
                            kw,
                            p_var,
                            rname,
                            f_inits.join(", ")
                        ));
                        call_args.push(p_var);
                    } else {
                        let kw = if p.is_inout { "var" } else { "let" };
                        out.push_str(&format!(
                            "    {} {} = {}\n",
                            kw,
                            p_var,
                            default_literal_for_ty(&p.ty)
                        ));
                        call_args.push(p_var);
                    }
                } else {
                    let kw = if p.is_inout { "var" } else { "let" };
                    out.push_str(&format!(
                        "    {} {} = {}\n",
                        kw,
                        p_var,
                        default_literal_for_ty(&p.ty)
                    ));
                    call_args.push(p_var);
                }
            }
            if f.ret_ty.is_some() {
                out.push_str(&format!("    let _res = {}({})\n", f.name, call_args.join(", ")));
            } else {
                out.push_str(&format!("    {}({})\n", f.name, call_args.join(", ")));
            }
            out.push_str("    assert true\n}\n\n");
        } else {
            for (k, v) in &d.counterexample {
                let clean_k: String = k
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                    .collect();
                out.push_str(&format!("    let ce_{} = {}\n", clean_k, v));
            }
            out.push_str("    assert true\n}\n\n");
        }
    }
    if count == 0 {
        out.push_str("// No SMT counterexamples were reported.\n");
    }
    out
}

fn is_verification_diag_code(code: &str) -> bool {
    code.starts_with("V10")
        || matches!(
            code,
            "E0410" | "E0411" | "E0412" | "E0413" | "E0420" | "E0421" | "E0430" | "E0440" | "E0441" | "E0442" | "E0443"
        )
}

fn is_undetermined_diag(d: &Diagnostic) -> bool {
    matches!(d.code.as_str(), "V1005" | "E0411" | "E0441" | "E0443")
        || d.message.contains("unproved ")
        || d.message.contains("not proved ")
        || d.message.contains("(Fail-Closed)")
}

fn collect_expr_user_idents(e: &Expr, out: &mut BTreeSet<String>) {
    match &e.kind {
        ExprKind::Ident(name) => {
            out.insert(name.clone());
        }
        ExprKind::Unary { expr, .. }
        | ExprKind::Old(expr)
        | ExprKind::Try(expr)
        | ExprKind::Await(expr)
        | ExprKind::Cast { expr, .. }
        | ExprKind::TryCast { expr, .. }
        | ExprKind::GenericInst { expr, .. }
        | ExprKind::ArrayRepeat { value: expr, .. } => {
            collect_expr_user_idents(expr, out);
        }
        ExprKind::Unsafe(b) | ExprKind::Comptime(b) | ExprKind::Block(b) => {
            collect_block_user_idents(b, out);
        }
        ExprKind::Binary { left, right, .. } => {
            collect_expr_user_idents(left, out);
            collect_expr_user_idents(right, out);
        }
        ExprKind::Range { start, end } => {
            collect_expr_user_idents(start, out);
            collect_expr_user_idents(end, out);
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            collect_expr_user_idents(target, out);
        }
        ExprKind::Index { target, index } => {
            collect_expr_user_idents(target, out);
            collect_expr_user_idents(index, out);
        }
        ExprKind::Call { callee, args } => {
            collect_expr_user_idents(callee, out);
            for a in args {
                collect_expr_user_idents(&a.value, out);
            }
        }
        ExprKind::MacroCall { args, .. } => {
            for a in args {
                collect_expr_user_idents(a, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (fname, fexpr) in fields {
                out.insert(fname.clone());
                collect_expr_user_idents(fexpr, out);
            }
        }
        ExprKind::List(elems) | ExprKind::Tuple(elems) => {
            for el in elems {
                collect_expr_user_idents(el, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_expr_user_idents(cond, out);
            collect_block_user_idents(then_block, out);
            if let Some(eb) = else_branch {
                collect_expr_user_idents(eb, out);
            }
        }
        ExprKind::ComptimeFor { binding, iter, body } => {
            out.insert(binding.clone());
            collect_expr_user_idents(iter, out);
            collect_block_user_idents(body, out);
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_user_idents(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_expr_user_idents(g, out);
                }
                collect_expr_user_idents(&arm.body, out);
            }
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            out.insert(var.clone());
            collect_expr_user_idents(lo, out);
            collect_expr_user_idents(hi, out);
            collect_expr_user_idents(body, out);
        }
        ExprKind::Lambda { params, body, .. } => {
            for p in params {
                out.insert(p.name.clone());
            }
            collect_expr_user_idents(body, out);
        }
        _ => {}
    }
}

fn collect_block_user_idents(b: &Block, out: &mut BTreeSet<String>) {
    for st in &b.stmts {
        match st {
            Stmt::Let { name, value, .. } => {
                out.insert(name.clone());
                collect_expr_user_idents(value, out);
            }
            Stmt::LetTuple { names, value, .. } => {
                for n in names {
                    out.insert(n.clone());
                }
                collect_expr_user_idents(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_expr_user_idents(target, out);
                collect_expr_user_idents(value, out);
            }
            Stmt::Return { value: Some(v), .. } => collect_expr_user_idents(v, out),
            Stmt::Assert { cond, .. } => collect_expr_user_idents(cond, out),
            Stmt::Expr { expr, .. } => collect_expr_user_idents(expr, out),
            Stmt::Mutate { target, body, .. } => {
                out.insert(target.clone());
                collect_block_user_idents(body, out);
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                collect_expr_user_idents(cond, out);
                for inv in invariants {
                    collect_expr_user_idents(inv, out);
                }
                if let Some(dec) = decreases {
                    collect_expr_user_idents(dec, out);
                }
                collect_block_user_idents(body, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                match binding {
                    ForBinding::Ident(v) => {
                        out.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            out.insert(v.clone());
                        }
                    }
                }
                collect_expr_user_idents(iter, out);
                collect_block_user_idents(body, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_block_user_idents(body, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &b.tail {
        collect_expr_user_idents(t, out);
    }
}

fn collect_fn_user_idents(f: &FnDecl) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for p in &f.params {
        out.insert(p.name.clone());
    }
    for req in &f.requires {
        collect_expr_user_idents(req, &mut out);
    }
    for ens in &f.ensures {
        collect_expr_user_idents(ens, &mut out);
    }
    collect_block_user_idents(&f.body, &mut out);
    out
}

fn clean_counterexample_key(
    raw: &str,
    user_vars: Option<&BTreeSet<String>>,
    global_consts: &BTreeSet<String>,
    strict_scope: bool,
) -> Option<String> {
    if raw.is_empty() || raw.contains('!') || raw.starts_with('@') {
        return None;
    }
    // Special human-readable rewrites for verifier-encoded business properties
    if let Some(rest) = raw.strip_prefix("__len__") {
        // Only surface `len(...)` in counterexamples if the enclosing function actually uses `len(...)`
        if let Some(uv) = user_vars {
            if !uv.is_empty() && !uv.contains("len") {
                return None;
            }
        }
        let dotted = rest.replace("__", ".");
        let root = dotted.split('.').next().unwrap_or("");
        if root.is_empty() || root.starts_with('_') {
            return None;
        }
        if strict_scope {
            if let Some(uv) = user_vars {
                if !uv.is_empty() && !uv.contains(root) && root != "result" && root != "self" {
                    return None;
                }
            }
        }
        return Some(format!("len({})", dotted));
    }
    if let Some(rest) = raw.strip_prefix("__old_") {
        let dotted = rest.replace("__", ".");
        let root = dotted.split('.').next().unwrap_or("");
        if root.is_empty() || root.starts_with('_') {
            return None;
        }
        if strict_scope {
            if let Some(uv) = user_vars {
                if !uv.is_empty() && !uv.contains(root) {
                    return None;
                }
            }
        }
        return Some(format!("old({})", dotted));
    }
    if let Some(rest) = raw.strip_prefix("__ret_") {
        // Internal return symbol created when a parameter is named `result` (e.g. `__ret_0` or `__ret_0__qty`)
        if let Some((_, field_part)) = rest.split_once("__") {
            let field_dotted = field_part.replace("__", ".");
            return Some(format!("result.{}", field_dotted));
        }
        if rest.chars().all(|c| c.is_ascii_digit()) {
            return Some("result".to_string());
        }
        return None;
    }
    // Strip all other internal verifier symbols (`__ssa_*`, `__dec_entry_*`, `__call_ret_*`,
    // `__sh_*`, `__phi_*`, `__val`, `__val_*`, `__discard_*`, `__for_*`, `__tmp_*`, etc.)
    if raw.starts_with("__") {
        return None;
    }
    let dotted = raw.replace("__", ".");
    let root = dotted.split('.').next().unwrap_or("");
    if root.is_empty() || root.starts_with('_') {
        return None;
    }
    if global_consts.contains(root) {
        let used_in_fn = user_vars.is_some_and(|uv| uv.contains(root));
        if !used_in_fn {
            return None;
        }
    }
    if strict_scope {
        if let Some(uv) = user_vars {
            if !uv.is_empty() && !uv.contains(root) && root != "result" && root != "self" {
                return None;
            }
        }
    }
    Some(dotted)
}

fn polish_diagnostics_for_program(program: &Program, diagnostics: &mut [Diagnostic]) {
    let mut global_consts: BTreeSet<String> = BTreeSet::new();
    let mut all_fns: Vec<&FnDecl> = Vec::new();
    for item in &program.items {
        match item {
            Item::Const(c) => {
                global_consts.insert(c.name.clone());
            }
            Item::Fn(f) => all_fns.push(f),
            Item::Impl(imp) => {
                for m in &imp.methods {
                    all_fns.push(m);
                }
            }
            _ => {}
        }
    }

    for d in diagnostics.iter_mut() {
        // 1. Locate enclosing function (same file_id, preferring exact span containment, else nearest preceding)
        let enclosing_fn = all_fns
            .iter()
            .copied()
            .filter(|f| f.span.file_id == d.span.file_id)
            .filter(|f| {
                (f.span.start <= d.span.start && d.span.start <= f.body.span.end)
                    || (f.span.line <= d.span.line && d.span.line <= f.body.span.line.max(f.span.line))
            })
            .max_by_key(|f| f.span.start)
            .or_else(|| {
                all_fns
                    .iter()
                    .copied()
                    .filter(|f| f.span.file_id == d.span.file_id && f.span.line <= d.span.line)
                    .max_by_key(|f| f.span.line)
            });

        let user_vars = enclosing_fn.map(collect_fn_user_idents);

        // 2. Sanitize counterexample model into clean business-level variables
        if !d.counterexample.is_empty() {
            let mut strict_clean: BTreeMap<String, String> = BTreeMap::new();
            for (k, v) in &d.counterexample {
                if let Some(ck) = clean_counterexample_key(k, user_vars.as_ref(), &global_consts, true) {
                    strict_clean.entry(ck).or_insert_with(|| v.clone());
                }
            }
            if !strict_clean.is_empty() {
                d.counterexample = strict_clean;
            } else {
                // Soft fallback: still strip internal `__*` symbols and unrelated global constants
                let mut soft_clean: BTreeMap<String, String> = BTreeMap::new();
                for (k, v) in &d.counterexample {
                    if let Some(ck) = clean_counterexample_key(k, user_vars.as_ref(), &global_consts, false) {
                        soft_clean.entry(ck).or_insert_with(|| v.clone());
                    }
                }
                if !soft_clean.is_empty() {
                    d.counterexample = soft_clean;
                } else if let Some(val) = d.counterexample.get("__val").cloned() {
                    let mut fallback = BTreeMap::new();
                    fallback.insert("value".to_string(), val);
                    d.counterexample = fallback;
                } else {
                    d.counterexample.clear();
                }
            }
            // Drop dummy scalar root placeholders (e.g. `result = 0` or `o = 0`) whenever
            // structured field entries (`result.remaining_qty`, `o.qty`) are present.
            let roots_with_fields: BTreeSet<String> = d
                .counterexample
                .keys()
                .filter_map(|k| k.split_once('.').map(|(r, _)| r.to_string()))
                .collect();
            for r in roots_with_fields {
                d.counterexample.remove(&r);
            }
        }

        // 3. Classify verification verdict explicitly: concrete counterexample vs undetermined (fail-closed)
        if is_verification_diag_code(&d.code)
            && !d.notes.iter().any(|n| n.starts_with("verdict:"))
        {
            let verdict = if is_undetermined_diag(d) {
                "verdict: undetermined (solver could not prove obligation — fail-closed, no concrete counterexample)"
            } else if !d.counterexample.is_empty() {
                "verdict: refuted (concrete counterexample found)"
            } else {
                "verdict: refuted (static contradiction proved by L0)"
            };
            d.notes.insert(0, verdict.to_string());
        }
    }
}

fn default_literal_for_ty(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { name, .. } => match name.as_str() {
            "Bool" => "false".into(),
            "Float" | "Float64" => "0.0".into(),
            "Float32" => "0.0 as Float32".into(),
            "Text" => "\"\"".into(),
            "List" => "[]".into(),
            _ => "0".into(),
        },
        _ => "0".into(),
    }
}

#[derive(Debug, Clone)]
struct VariantInfo {
    enum_name: String,
    payload_tys: Vec<TypeExpr>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ItemCheckDelta {
    pub fip_verified_fns: BTreeSet<String>,
    pub arena_verified_fns: BTreeSet<String>,
    pub checkfree_verified_fns: BTreeSet<String>,
    pub proved_safe_indices: BTreeSet<usize>,
    pub proved_no_overflow: BTreeSet<usize>,
    pub proved_nonzero_divs: BTreeSet<usize>,
    pub infallible_casts: BTreeSet<usize>,
    pub refine_cast_types: BTreeMap<usize, TypeExpr>,
    pub non_escaping_vars: BTreeMap<String, BTreeSet<String>>,
    pub stack_promotable_vars: BTreeMap<String, BTreeSet<String>>,
    pub gpu_graphs: Vec<crate::gpu_graph::GpuGraphPlan>,
    pub bf16_shader_items: BTreeSet<String>,
    pub fn_summaries: BTreeMap<String, MirFnSummary>,
    pub proofs: Vec<ProofRecord>,
    pub diagnostics: Vec<Diagnostic>,
}

struct CheckerCtx {
    type_aliases: Arc<BTreeMap<String, TypeAliasDecl>>,
    records: Arc<BTreeMap<String, RecordDecl>>,
    enums: Arc<BTreeMap<String, EnumDecl>>,
    enum_variants: Arc<BTreeMap<String, VariantInfo>>,
    bitfields: Arc<BTreeMap<String, BitfieldDecl>>,
    unions: Arc<BTreeMap<String, UnionDecl>>,
    extern_fns: Arc<BTreeMap<String, ExternFnDecl>>,
    consts: Arc<BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>>,
    layout: Arc<LayoutEngine>,
    interfaces: Arc<BTreeMap<String, InterfaceDecl>>,
    inherent_methods: Arc<BTreeMap<(String, String), Vec<FnDecl>>>,
    interface_impls: Arc<BTreeMap<(String, String), ImplDecl>>,
    impl_methods: Arc<BTreeMap<(String, String), Vec<(String, FnDecl)>>>,
    /// Associated type bindings: `(TypeName, assoc_name) -> (impl_type_params, raw_assoc_ty)`
    type_assoc_types: Arc<BTreeMap<(String, String), (Vec<String>, TypeExpr)>>,
    pure_fns: Arc<BTreeMap<String, FnDecl>>,
    pure_fn_overloads: Arc<BTreeMap<String, Vec<FnDecl>>>,
    smt_pure_fns: Arc<BTreeMap<String, FnDecl>>,
    smt_pure_overloads: Arc<BTreeMap<String, Vec<String>>>,
    smt_float_fns: Arc<BTreeMap<String, crate::smt::SmtSort>>,
    smt_fn_param_sorts: Arc<BTreeMap<String, Vec<crate::smt::SmtSort>>>,
    no_heap_fns: Arc<BTreeSet<String>>,
    fip_fns: Arc<BTreeSet<String>>,
    fip_verified_fns: BTreeSet<String>,
    arena_verified_fns: BTreeSet<String>,
    checkfree_verified_fns: BTreeSet<String>,
    linear_records: Arc<BTreeSet<String>>,
    must_use_types: Arc<BTreeMap<String, Option<String>>>,
    all_fns: Arc<BTreeMap<String, FnDecl>>,
    fn_overloads: Arc<BTreeMap<String, Vec<FnDecl>>>,
    async_fns: Arc<BTreeSet<String>>,
    cur_type_params: BTreeSet<String>,
    cur_type_param_bounds: BTreeMap<String, Vec<String>>,
    in_unsafe: bool,
    in_ghost: bool,
    in_critical_section: Option<&'static str>,
    ssa_counter: usize,
    cur_float_sorts: BTreeMap<String, crate::smt::SmtSort>,
    cur_bool_vars: BTreeSet<String>,
    cur_shadowed_consts: BTreeSet<String>,
    cur_used_idents: BTreeSet<String>,
    cur_call_ret_syms: BTreeMap<(usize, usize), String>,
    cur_resolved_calls: BTreeMap<(usize, usize), FnDecl>,
    cur_outer_mutable_vars: BTreeSet<String>,
    cur_closure_mutated_vars: BTreeSet<String>,
    cur_file_id: u32,
    file_packages: Arc<Vec<u32>>,
    test_file_ids: Arc<BTreeSet<u32>>,
    file_visibility: Arc<Vec<FileVisibility>>,
    proved_safe_indices: BTreeSet<usize>,
    proved_no_overflow: BTreeSet<usize>,
    proved_nonzero_divs: BTreeSet<usize>,
    infallible_casts: BTreeSet<usize>,
    refine_cast_types: BTreeMap<usize, TypeExpr>,
    non_escaping_vars: BTreeMap<String, BTreeSet<String>>,
    stack_promotable_vars: BTreeMap<String, BTreeSet<String>>,
    gpu_graphs: Vec<crate::gpu_graph::GpuGraphPlan>,
    bf16_shader_items: BTreeSet<String>,
    fn_summaries: BTreeMap<String, MirFnSummary>,
    proofs: Vec<ProofRecord>,
    diagnostics: Vec<Diagnostic>,
}

fn is_lock_acquire_expr(expr: &Expr) -> bool {
    if let ExprKind::Call { callee, .. } = &expr.kind {
        match &callee.kind {
            ExprKind::Ident(n) => n == "mutex_lock",
            ExprKind::Field { field, .. } => field == "lock",
            _ => false,
        }
    } else {
        false
    }
}

fn is_lock_release_expr(expr: &Expr) -> bool {
    if let ExprKind::Call { callee, .. } = &expr.kind {
        match &callee.kind {
            ExprKind::Ident(n) => n == "mutex_unlock",
            ExprKind::Field { field, .. } => field == "unlock",
            _ => false,
        }
    } else {
        false
    }
}

fn type_head_name(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { name, .. } => name.clone(),
        TypeExpr::Dyn { interface, .. } => format!("dyn {}", interface),
        TypeExpr::Tuple(_, _) => "Tuple".into(),
        TypeExpr::Fn { .. } => "Fn".into(),
        TypeExpr::Array { .. } => "Array".into(),
    }
}

fn subst_type_expr(ty: &TypeExpr, subst: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    match ty {
        TypeExpr::Named {
            name,
            version,
            args,
            span,
        } => {
            if args.is_empty() {
                if let Some(rep) = subst.get(name) {
                    return rep.clone();
                }
                if let Some((head, assoc)) = name.split_once('.') {
                    if let Some(TypeExpr::Named {
                        name: hname,
                        args: hargs,
                        ..
                    }) = subst.get(head)
                    {
                        if hargs.is_empty() {
                            return TypeExpr::Named {
                                name: format!("{hname}.{assoc}"),
                                version: None,
                                args: Vec::new(),
                                span: *span,
                            };
                        }
                    }
                }
            }
            TypeExpr::Named {
                name: name.clone(),
                version: version.clone(),
                args: args.iter().map(|a| subst_type_expr(a, subst)).collect(),
                span: *span,
            }
        }
        TypeExpr::Dyn {
            interface,
            args,
            span,
        } => TypeExpr::Dyn {
            interface: interface.clone(),
            args: args.iter().map(|a| subst_type_expr(a, subst)).collect(),
            span: *span,
        },
        TypeExpr::Tuple(es, span) => TypeExpr::Tuple(
            es.iter().map(|e| subst_type_expr(e, subst)).collect(),
            *span,
        ),
        TypeExpr::Fn { params, ret, span } => TypeExpr::Fn {
            params: params.iter().map(|p| subst_type_expr(p, subst)).collect(),
            ret: ret.as_ref().map(|r| Box::new(subst_type_expr(r, subst))),
            span: *span,
        },
        TypeExpr::Array { elem, len, span } => TypeExpr::Array {
            elem: Box::new(subst_type_expr(elem, subst)),
            len: *len,
            span: *span,
        },
    }
}

fn subst_fn_with_assoc(
    f: &FnDecl,
    self_ty: &TypeExpr,
    assoc_bindings: &[(String, TypeExpr)],
) -> FnDecl {
    let mut subst = BTreeMap::new();
    subst.insert("Self".into(), self_ty.clone());
    let tname = type_head_name(self_ty);
    for (aname, aty) in assoc_bindings {
        subst.insert(format!("Self.{aname}"), aty.clone());
        subst.insert(format!("{tname}.{aname}"), aty.clone());
    }
    let mut out = f.clone();
    for p in &mut out.params {
        p.ty = subst_type_expr(&p.ty, &subst);
    }
    if let Some(rt) = &out.ret_ty {
        out.ret_ty = Some(subst_type_expr(rt, &subst));
    }
    out
}

fn subst_fn_self(f: &FnDecl, self_ty: &TypeExpr) -> FnDecl {
    subst_fn_with_assoc(f, self_ty, &[])
}

fn iface_method_to_fn_decl_with_assoc(
    m: &InterfaceMethodDecl,
    self_ty: &TypeExpr,
    assoc_bindings: &[(String, TypeExpr)],
) -> FnDecl {
    let f = FnDecl {
        attrs: m.attrs.clone(),
        is_pub: true,
        is_pure: m.is_pure,
        is_async: m.is_async,
        is_test: false,
        is_unsafe: false,
        is_comptime: false,
        is_ghost: false,
        name: m.name.clone(),
        type_params: m.type_params.clone(),
        type_param_bounds: m.type_param_bounds.clone(),
        params: m.params.clone(),
        ret_ty: m.ret_ty.clone(),
        requires: m.requires.clone(),
        ensures: m.ensures.clone(),
        body: m.default_body.clone().unwrap_or(Block {
            stmts: vec![],
            tail: None,
            span: m.span,
        }),
        span: m.span,
    };
    subst_fn_with_assoc(&f, self_ty, assoc_bindings)
}

fn iface_method_to_fn_decl(m: &InterfaceMethodDecl, self_ty: &TypeExpr) -> FnDecl {
    iface_method_to_fn_decl_with_assoc(m, self_ty, &[])
}

fn extract_must_use_attr(attrs: &[Attr]) -> Option<Option<String>> {
    let a = attrs.iter().find(|a| a.name == "must_use")?;
    let msg = a.args.iter().find_map(|arg| match &arg.value.kind {
        ExprKind::Str(s) => Some(s.clone()),
        _ => None,
    });
    Some(msg)
}

impl CheckerCtx {
    fn new(program: &Program) -> Self {
        let mut type_aliases = BTreeMap::new();
        let mut records = BTreeMap::new();
        let mut enums = BTreeMap::new();
        let mut enum_variants = BTreeMap::new();
        let mut bitfields = BTreeMap::new();
        let mut unions = BTreeMap::new();
        let mut extern_fns = BTreeMap::new();
        let mut raw_consts = Vec::new();
        let layout = LayoutEngine::from_program(program);
        let mut interfaces = BTreeMap::new();
        let mut inherent_methods: BTreeMap<(String, String), Vec<FnDecl>> = BTreeMap::new();
        let mut interface_impls = BTreeMap::new();
        let mut impl_methods: BTreeMap<(String, String), Vec<(String, FnDecl)>> = BTreeMap::new();
        let mut type_assoc_types: BTreeMap<(String, String), (Vec<String>, TypeExpr)> =
            BTreeMap::new();
        let mut pure_fns = BTreeMap::new();
        let mut pure_fn_overloads: BTreeMap<String, Vec<FnDecl>> = BTreeMap::new();
        let mut no_heap_fns = BTreeSet::new();
        let mut fip_fns = BTreeSet::new();
        let mut linear_records = BTreeSet::new();
        let mut must_use_types: BTreeMap<String, Option<String>> = BTreeMap::new();
        must_use_types.insert(
            "Result".into(),
            Some("`Result` may contain an error and must be handled".into()),
        );
        let mut all_fns = BTreeMap::new();
        let mut fn_overloads: BTreeMap<String, Vec<FnDecl>> = BTreeMap::new();
        let mut async_fns = BTreeSet::new();
        let mut init_diagnostics: Vec<Diagnostic> = Vec::new();
        async_fns.insert("yield_val".into());

        for item in &program.items {
            match item {
                Item::TypeAlias(t) => {
                    if let Some(reason) = extract_must_use_attr(&t.attrs) {
                        must_use_types.insert(t.name.clone(), reason);
                    }
                    type_aliases.insert(t.name.clone(), t.clone());
                }
                Item::Record(r) => {
                    if r.attrs.iter().any(|a| a.name == "linear") {
                        linear_records.insert(r.name.clone());
                    }
                    if let Some(reason) = extract_must_use_attr(&r.attrs) {
                        must_use_types.insert(r.name.clone(), reason);
                    }
                    records.insert(r.name.clone(), r.clone());
                }
                Item::Enum(e) => {
                    if let Some(reason) = extract_must_use_attr(&e.attrs) {
                        must_use_types.insert(e.name.clone(), reason);
                    }
                    enums.insert(e.name.clone(), e.clone());
                    for v in &e.variants {
                        let payload_tys: Vec<TypeExpr> =
                            v.fields.iter().map(|f| f.ty.clone()).collect();
                        let info = VariantInfo {
                            enum_name: e.name.clone(),
                            payload_tys,
                        };
                        enum_variants.insert(v.name.clone(), info.clone());
                        enum_variants.insert(format!("{}.{}", e.name, v.name), info);
                    }
                }
                Item::Bitfield(bf) => {
                    bitfields.insert(bf.name.clone(), bf.clone());
                }
                Item::Union(u) => {
                    unions.insert(u.name.clone(), u.clone());
                }
                Item::ExternFn(ef) => {
                    extern_fns.insert(ef.name.clone(), ef.clone());
                }
                Item::Const(c) => {
                    raw_consts.push(c.clone());
                }
                Item::Interface(iface) => {
                    interfaces.insert(iface.name.clone(), iface.clone());
                }
                Item::Impl(_) => {}
                Item::Fn(f) => {
                    if f.is_pure {
                        pure_fns.entry(f.name.clone()).or_insert_with(|| f.clone());
                        pure_fn_overloads.entry(f.name.clone()).or_default().push(f.clone());
                    }
                    if f.attrs.iter().any(|a| a.name == "mem.no_heap") {
                        no_heap_fns.insert(f.name.clone());
                    }
                    if f.attrs.iter().any(|a| a.name == "mem.fip") {
                        fip_fns.insert(f.name.clone());
                    }
                    if f.is_async {
                        async_fns.insert(f.name.clone());
                    }
                    all_fns.entry(f.name.clone()).or_insert_with(|| f.clone());
                    fn_overloads.entry(f.name.clone()).or_default().push(f.clone());
                }
                _ => {}
            }
        }

        // Register standard prelude `StateMachine` interface if not explicitly defined/imported,
        // so standalone executable `@verify.model_check` files and doctests work without boilerplate.
        if !interfaces.contains_key("StateMachine") {
            if let Ok(prelude) = taut_syntax::parse(
                "pub interface StateMachine { type Event\n type Rejection\n pure fn step(self, event Self.Event) Result[Self, Self.Rejection] }",
            ) {
                if let Some(Item::Interface(iface)) = prelude.items.into_iter().next() {
                    interfaces.insert("StateMachine".into(), iface);
                }
            }
        }

        // Validate that overloaded top-level functions have distinct erased parameter signatures.
        for (fname, cands) in &fn_overloads {
            if cands.len() > 1 {
                let mut seen: BTreeMap<String, Span> = BTreeMap::new();
                for f in cands {
                    let sig = overload_sig_key(&f.params, &f.type_params, &type_aliases);
                    if seen.contains_key(&sig) {
                        init_diagnostics.push(Diagnostic {
                            code: "E0202".into(),
                            message: format!(
                                "duplicate function overload `{}` with identical parameter signature `{}`",
                                fname,
                                format_overload_param_sig(&f.params)
                            ),
                            span: f.span,
                            notes: vec![
                                "overloaded functions must differ in parameter count or erased base parameter types".into(),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    } else {
                        seen.insert(sig, f.span);
                    }
                }
            }
        }

        // Second pass: index all `impl` blocks (inherent and interface impls, including default methods)
        for item in &program.items {
            if let Item::Impl(imp) = item {
                let tname = type_head_name(&imp.target_ty);
                for (aname, aty) in &imp.assoc_bindings {
                    type_assoc_types.insert(
                        (tname.clone(), aname.clone()),
                        (imp.type_params.clone(), aty.clone()),
                    );
                }
                if let Some(iface_ty) = &imp.interface {
                    let iname = type_head_name(iface_ty);
                    interface_impls.insert((iname.clone(), tname.clone()), imp.clone());
                    let mut provided = BTreeSet::new();
                    for m in &imp.methods {
                        provided.insert(m.name.clone());
                        let mut sub = subst_fn_with_assoc(m, &imp.target_ty, &imp.assoc_bindings);
                        let mut combined_tps = Vec::new();
                        for tp in &imp.type_params {
                            if !combined_tps.contains(tp) {
                                combined_tps.push(tp.clone());
                            }
                        }
                        for tp in &sub.type_params {
                            if !combined_tps.contains(tp) {
                                combined_tps.push(tp.clone());
                            }
                        }
                        sub.type_params = combined_tps;
                        for (tp, bs) in &imp.type_param_bounds {
                            sub.type_param_bounds
                                .entry(tp.clone())
                                .or_default()
                                .extend(bs.iter().cloned());
                        }
                        if !sub.attrs.iter().any(|a| a.name == "must_use") {
                            if let Some(idecl) = interfaces.get(&iname) {
                                if let Some(im) = idecl.methods.iter().find(|im| im.name == m.name) {
                                    if let Some(mu_attr) = im.attrs.iter().find(|a| a.name == "must_use") {
                                        sub.attrs.push(mu_attr.clone());
                                    }
                                }
                            }
                        }
                        impl_methods
                            .entry((tname.clone(), m.name.clone()))
                            .or_default()
                            .push((iname.clone(), sub));
                    }
                    // Inherit any default methods from the interface not overridden by this impl
                    if let Some(idecl) = interfaces.get(&iname) {
                        for im in &idecl.methods {
                            if !provided.contains(&im.name) && im.default_body.is_some() {
                                let mut sub = iface_method_to_fn_decl_with_assoc(
                                    im,
                                    &imp.target_ty,
                                    &imp.assoc_bindings,
                                );
                                let mut combined_tps = Vec::new();
                                for tp in &imp.type_params {
                                    if !combined_tps.contains(tp) {
                                        combined_tps.push(tp.clone());
                                    }
                                }
                                for tp in &sub.type_params {
                                    if !combined_tps.contains(tp) {
                                        combined_tps.push(tp.clone());
                                    }
                                }
                                sub.type_params = combined_tps;
                                for (tp, bs) in &imp.type_param_bounds {
                                    sub.type_param_bounds
                                        .entry(tp.clone())
                                        .or_default()
                                        .extend(bs.iter().cloned());
                                }
                                impl_methods
                                    .entry((tname.clone(), im.name.clone()))
                                    .or_default()
                                    .push((iname.clone(), sub));
                            }
                        }
                    }
                } else {
                    for m in &imp.methods {
                        let mut sub = subst_fn_self(m, &imp.target_ty);
                        // Prepend impl-level type params (e.g. `T` on `impl[T] List[T]`) before method-level type params (e.g. `U` on `fn map[U]`)
                        let mut combined_tps = Vec::new();
                        for tp in &imp.type_params {
                            if !combined_tps.contains(tp) {
                                combined_tps.push(tp.clone());
                            }
                        }
                        for tp in &sub.type_params {
                            if !combined_tps.contains(tp) {
                                combined_tps.push(tp.clone());
                            }
                        }
                        sub.type_params = combined_tps;
                        for (tp, bs) in &imp.type_param_bounds {
                            sub.type_param_bounds
                                .entry(tp.clone())
                                .or_default()
                                .extend(bs.iter().cloned());
                        }
                        inherent_methods
                            .entry((tname.clone(), m.name.clone()))
                            .or_default()
                            .push(sub);
                    }
                }
            }
        }

        // Validate that overloaded inherent methods on the same type have distinct erased parameter signatures.
        for ((tname, mname), cands) in &inherent_methods {
            if cands.len() > 1 {
                let mut seen: BTreeMap<String, Span> = BTreeMap::new();
                for m in cands {
                    let sig = overload_sig_key(&m.params, &m.type_params, &type_aliases);
                    if seen.contains_key(&sig) {
                        init_diagnostics.push(Diagnostic {
                            code: "E0202".into(),
                            message: format!(
                                "duplicate method overload `{}.{}` with identical parameter signature `{}`",
                                tname,
                                mname,
                                format_overload_param_sig(&m.params)
                            ),
                            span: m.span,
                            notes: vec![
                                "overloaded methods must differ in receiver kind, parameter count, or erased base parameter types".into(),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    } else {
                        seen.insert(sig, m.span);
                    }
                }
            }
        }

        // Compute fixpoint subset of `pure_fn_overloads` that are strictly scalar (Int/Float/Bool) and SMT-encodable.
        // Single-definition pure functions keep their raw name; overloaded pure functions are registered under
        // their deterministic mangled overload name (`abs__ov__Int`, `abs__ov__Float`) in `smt_pure_fns` and
        // indexed via `smt_pure_overloads` so Z3 gets distinct `define-fun` symbols with zero sort collisions!
        let type_aliases_arc = Arc::new(type_aliases);
        let resolve_scalar_smt_ty = |ty: &TypeExpr| -> Option<TypeExpr> {
            let mut cur = ty;
            for _ in 0..8 {
                if let TypeExpr::Named { name, args, .. } = cur {
                    if !args.is_empty() {
                        return None;
                    }
                    if ScalarKind::from_name(name).is_some_and(|k| k.is_int() || k.is_float())
                        || name == "Bool"
                    {
                        return Some(cur.clone());
                    }
                    if let Some(alias) = type_aliases_arc.get(name) {
                        cur = &alias.base;
                        continue;
                    }
                    return None;
                }
                return None;
            }
            None
        };
        let mut consts: BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)> = BTreeMap::new();
        for c in raw_consts {
            let iv = eval_const_int(&c.value, &consts, &layout);
            let fv = eval_const_float(&c.value, &consts);
            consts.insert(c.name.clone(), (c, iv, fv));
        }

        // Flatten all pure function candidates to `(smt_key, orig_name, decl)`.
        let mut pure_smt_candidates: Vec<(String, String, FnDecl)> = Vec::new();
        for (orig_name, cands) in &pure_fn_overloads {
            let is_overloaded = fn_overloads.get(orig_name).is_some_and(|v| v.len() > 1);
            for f in cands {
                let smt_key = if is_overloaded {
                    let sig = overload_sig_key(&f.params, &f.type_params, &type_aliases_arc);
                    mangled_overload_name(orig_name, &sig)
                } else {
                    orig_name.clone()
                };
                pure_smt_candidates.push((smt_key, orig_name.clone(), f.clone()));
            }
        }

        let mut smt_pure_fns: BTreeMap<String, FnDecl> = BTreeMap::new();
        let mut smt_pure_overloads: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut known_float_fns: BTreeMap<String, crate::smt::SmtSort> = BTreeMap::new();
        let mut known_fn_param_sorts: BTreeMap<String, Vec<crate::smt::SmtSort>> = BTreeMap::new();
        loop {
            let mut added = false;
            for (smt_key, orig_name, f) in &pure_smt_candidates {
                if smt_pure_fns.contains_key(smt_key) {
                    continue;
                }
                let Some(resolved_ret) = f.ret_ty.as_ref().and_then(&resolve_scalar_smt_ty) else {
                    continue;
                };
                let mut resolved_params = Vec::with_capacity(f.params.len());
                let mut params_ok = true;
                for p in &f.params {
                    if let Some(pt) = resolve_scalar_smt_ty(&p.ty) {
                        let mut p2 = p.clone();
                        p2.ty = pt;
                        resolved_params.push(p2);
                    } else {
                        params_ok = false;
                        break;
                    }
                }
                if !params_ok {
                    continue;
                }
                let mut f_inlined = f.clone();
                f_inlined.name = smt_key.clone();
                f_inlined.params = resolved_params;
                f_inlined.ret_ty = Some(resolved_ret);
                let param_bound: BTreeSet<String> =
                    f_inlined.params.iter().map(|p| p.name.clone()).collect();
                inline_int_consts_in_block(&mut f_inlined.body, &consts, &param_bound);
                let mut callees = crate::smt::pure_fn_callees(&f_inlined);
                // Rewrite calls ONLY if this function actually calls an overloaded SMT pure fn!
                if !smt_pure_overloads.is_empty()
                    && callees.iter().any(|c| smt_pure_overloads.contains_key(c))
                {
                    let mut tmp_q = crate::smt::SmtQuery::new(smt_pure_fns.clone())
                        .with_type_aliases(Arc::clone(&type_aliases_arc))
                        .with_pure_fn_overloads(smt_pure_overloads.clone());
                    for p in &f_inlined.params {
                        if let Ok(s) =
                            crate::smt::type_to_smt_sort_enum_with_aliases(&p.ty, &type_aliases_arc)
                        {
                            tmp_q.vars.insert(p.name.clone(), s);
                        }
                    }
                    f_inlined.body =
                        tmp_q.canonicalize_block_calls_with_subst(&f_inlined.body, &BTreeMap::new());
                    callees = crate::smt::pure_fn_callees(&f_inlined);
                }
                let mut bound: BTreeSet<String> = param_bound;
                let mut free = BTreeSet::new();
                collect_captured_idents_block(&f_inlined.body, &mut bound, &mut free);
                // Ignore pure fn calls when checking unbound identifiers
                for c in &callees {
                    free.remove(c);
                }
                if !free.is_empty() {
                    continue;
                }
                if !callees
                    .iter()
                    .all(|c| c == smt_key || smt_pure_fns.contains_key(c))
                {
                    continue;
                }
                let cand_float = f_inlined.ret_ty.as_ref().and_then(|rt| {
                    crate::smt::type_to_smt_sort_enum_with_aliases(rt, &type_aliases_arc)
                        .ok()
                        .filter(|fs| fs.is_float_like())
                });
                let cand_ps =
                    crate::smt::fn_param_sorts_for_decl_with_aliases(&f_inlined, &type_aliases_arc);
                let prev_f = cand_float.and_then(|fs| known_float_fns.insert(smt_key.clone(), fs));
                let prev_p = cand_ps.as_ref().and_then(|ps| {
                    known_fn_param_sorts.insert(smt_key.clone(), ps.clone())
                });
                let ok_encode = crate::smt::can_encode_pure_fn_with_aliases(
                    &f_inlined,
                    &known_float_fns,
                    &known_fn_param_sorts,
                    &type_aliases_arc,
                );
                if !ok_encode {
                    if let Some(pf) = prev_f {
                        known_float_fns.insert(smt_key.clone(), pf);
                    } else if cand_float.is_some() {
                        known_float_fns.remove(smt_key);
                    }
                    if let Some(pp) = prev_p {
                        known_fn_param_sorts.insert(smt_key.clone(), pp);
                    } else if cand_ps.is_some() {
                        known_fn_param_sorts.remove(smt_key);
                    }
                    continue;
                }
                smt_pure_fns.insert(smt_key.clone(), f_inlined);
                if smt_key != orig_name {
                    smt_pure_overloads
                        .entry(orig_name.clone())
                        .or_default()
                        .push(smt_key.clone());
                }
                added = true;
            }
            if !added {
                break;
            }
        }

        Self {
            type_aliases: type_aliases_arc,
            records: Arc::new(records),
            enums: Arc::new(enums),
            enum_variants: Arc::new(enum_variants),
            bitfields: Arc::new(bitfields),
            unions: Arc::new(unions),
            extern_fns: Arc::new(extern_fns),
            consts: Arc::new(consts),
            layout: Arc::new(layout),
            interfaces: Arc::new(interfaces),
            inherent_methods: Arc::new(inherent_methods),
            interface_impls: Arc::new(interface_impls),
            impl_methods: Arc::new(impl_methods),
            type_assoc_types: Arc::new(type_assoc_types),
            pure_fns: Arc::new(pure_fns),
            pure_fn_overloads: Arc::new(pure_fn_overloads),
            smt_pure_fns: Arc::new(smt_pure_fns),
            smt_pure_overloads: Arc::new(smt_pure_overloads),
            smt_float_fns: Arc::new(known_float_fns),
            smt_fn_param_sorts: Arc::new(known_fn_param_sorts),
            no_heap_fns: Arc::new(no_heap_fns),
            fip_fns: Arc::new(fip_fns),
            fip_verified_fns: BTreeSet::new(),
            arena_verified_fns: BTreeSet::new(),
            checkfree_verified_fns: BTreeSet::new(),
            linear_records: Arc::new(linear_records),
            must_use_types: Arc::new(must_use_types),
            all_fns: Arc::new(all_fns),
            fn_overloads: Arc::new(fn_overloads),
            async_fns: Arc::new(async_fns),
            cur_type_params: BTreeSet::new(),
            cur_type_param_bounds: BTreeMap::new(),
            in_unsafe: false,
            in_ghost: false,
            in_critical_section: None,
            ssa_counter: 0,
            cur_float_sorts: BTreeMap::new(),
            cur_bool_vars: BTreeSet::new(),
            cur_shadowed_consts: BTreeSet::new(),
            cur_used_idents: BTreeSet::new(),
            cur_call_ret_syms: BTreeMap::new(),
            cur_resolved_calls: BTreeMap::new(),
            cur_outer_mutable_vars: BTreeSet::new(),
            cur_closure_mutated_vars: BTreeSet::new(),
            cur_file_id: 0,
            file_packages: Arc::new(program.file_packages.clone()),
            test_file_ids: Arc::new(program.test_file_ids.iter().copied().collect()),
            file_visibility: Arc::new(program.file_visibility.clone()),
            proved_safe_indices: BTreeSet::new(),
            proved_no_overflow: BTreeSet::new(),
            proved_nonzero_divs: BTreeSet::new(),
            infallible_casts: BTreeSet::new(),
            refine_cast_types: BTreeMap::new(),
            non_escaping_vars: BTreeMap::new(),
            stack_promotable_vars: BTreeMap::new(),
            gpu_graphs: Vec::new(),
            bf16_shader_items: BTreeSet::new(),
            fn_summaries: BTreeMap::new(),
            proofs: Vec::new(),
            diagnostics: init_diagnostics,
        }
    }

    /// O(1) worker fork sharing all read-only program tables via `Arc::clone` with fresh output accumulators.
    fn fork_worker(&self) -> Self {
        Self {
            type_aliases: Arc::clone(&self.type_aliases),
            records: Arc::clone(&self.records),
            enums: Arc::clone(&self.enums),
            enum_variants: Arc::clone(&self.enum_variants),
            bitfields: Arc::clone(&self.bitfields),
            unions: Arc::clone(&self.unions),
            extern_fns: Arc::clone(&self.extern_fns),
            consts: Arc::clone(&self.consts),
            layout: Arc::clone(&self.layout),
            interfaces: Arc::clone(&self.interfaces),
            inherent_methods: Arc::clone(&self.inherent_methods),
            interface_impls: Arc::clone(&self.interface_impls),
            impl_methods: Arc::clone(&self.impl_methods),
            type_assoc_types: Arc::clone(&self.type_assoc_types),
            pure_fns: Arc::clone(&self.pure_fns),
            pure_fn_overloads: Arc::clone(&self.pure_fn_overloads),
            smt_pure_fns: Arc::clone(&self.smt_pure_fns),
            smt_pure_overloads: Arc::clone(&self.smt_pure_overloads),
            smt_float_fns: Arc::clone(&self.smt_float_fns),
            smt_fn_param_sorts: Arc::clone(&self.smt_fn_param_sorts),
            no_heap_fns: Arc::clone(&self.no_heap_fns),
            fip_fns: Arc::clone(&self.fip_fns),
            fip_verified_fns: BTreeSet::new(),
            arena_verified_fns: BTreeSet::new(),
            checkfree_verified_fns: BTreeSet::new(),
            linear_records: Arc::clone(&self.linear_records),
            must_use_types: Arc::clone(&self.must_use_types),
            all_fns: Arc::clone(&self.all_fns),
            fn_overloads: Arc::clone(&self.fn_overloads),
            async_fns: Arc::clone(&self.async_fns),
            cur_type_params: BTreeSet::new(),
            cur_type_param_bounds: BTreeMap::new(),
            in_unsafe: false,
            in_ghost: false,
            in_critical_section: None,
            ssa_counter: 0,
            cur_float_sorts: BTreeMap::new(),
            cur_bool_vars: BTreeSet::new(),
            cur_shadowed_consts: BTreeSet::new(),
            cur_used_idents: BTreeSet::new(),
            cur_call_ret_syms: BTreeMap::new(),
            cur_resolved_calls: BTreeMap::new(),
            cur_outer_mutable_vars: BTreeSet::new(),
            cur_closure_mutated_vars: BTreeSet::new(),
            cur_file_id: 0,
            file_packages: Arc::clone(&self.file_packages),
            test_file_ids: Arc::clone(&self.test_file_ids),
            file_visibility: Arc::clone(&self.file_visibility),
            proved_safe_indices: BTreeSet::new(),
            proved_no_overflow: BTreeSet::new(),
            proved_nonzero_divs: BTreeSet::new(),
            infallible_casts: BTreeSet::new(),
            refine_cast_types: BTreeMap::new(),
            non_escaping_vars: BTreeMap::new(),
            stack_promotable_vars: BTreeMap::new(),
            gpu_graphs: Vec::new(),
            bf16_shader_items: BTreeSet::new(),
            fn_summaries: BTreeMap::new(),
            proofs: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    fn take_delta(&mut self) -> ItemCheckDelta {
        ItemCheckDelta {
            fip_verified_fns: std::mem::take(&mut self.fip_verified_fns),
            arena_verified_fns: std::mem::take(&mut self.arena_verified_fns),
            checkfree_verified_fns: std::mem::take(&mut self.checkfree_verified_fns),
            proved_safe_indices: std::mem::take(&mut self.proved_safe_indices),
            proved_no_overflow: std::mem::take(&mut self.proved_no_overflow),
            proved_nonzero_divs: std::mem::take(&mut self.proved_nonzero_divs),
            infallible_casts: std::mem::take(&mut self.infallible_casts),
            refine_cast_types: std::mem::take(&mut self.refine_cast_types),
            non_escaping_vars: std::mem::take(&mut self.non_escaping_vars),
            stack_promotable_vars: std::mem::take(&mut self.stack_promotable_vars),
            gpu_graphs: std::mem::take(&mut self.gpu_graphs),
            bf16_shader_items: std::mem::take(&mut self.bf16_shader_items),
            fn_summaries: std::mem::take(&mut self.fn_summaries),
            proofs: std::mem::take(&mut self.proofs),
            diagnostics: std::mem::take(&mut self.diagnostics),
        }
    }

    fn apply_delta(&mut self, d: ItemCheckDelta) {
        self.fip_verified_fns.extend(d.fip_verified_fns);
        self.arena_verified_fns.extend(d.arena_verified_fns);
        self.checkfree_verified_fns.extend(d.checkfree_verified_fns);
        self.proved_safe_indices.extend(d.proved_safe_indices);
        self.proved_no_overflow.extend(d.proved_no_overflow);
        self.proved_nonzero_divs.extend(d.proved_nonzero_divs);
        self.infallible_casts.extend(d.infallible_casts);
        self.refine_cast_types.extend(d.refine_cast_types);
        self.non_escaping_vars.extend(d.non_escaping_vars);
        self.stack_promotable_vars.extend(d.stack_promotable_vars);
        self.gpu_graphs.extend(d.gpu_graphs);
        self.bf16_shader_items.extend(d.bf16_shader_items);
        self.fn_summaries.extend(d.fn_summaries);
        self.proofs.extend(d.proofs);
        self.diagnostics.extend(d.diagnostics);
    }

    fn same_package(&self, file_a: u32, file_b: u32) -> bool {
        if file_a == 0 || file_b == 0 || file_a == file_b {
            return true;
        }
        let pa = self.file_packages.get(file_a as usize).copied().unwrap_or(0);
        let pb = self.file_packages.get(file_b as usize).copied().unwrap_or(0);
        pa != 0 && pa == pb
    }

    fn lookup_type_def_file_id(&self, name: &str) -> Option<u32> {
        if let Some(r) = self.records.get(name) {
            return Some(r.span.file_id);
        }
        if let Some(e) = self.enums.get(name) {
            return Some(e.span.file_id);
        }
        if let Some(u) = self.unions.get(name) {
            return Some(u.span.file_id);
        }
        if let Some(b) = self.bitfields.get(name) {
            return Some(b.span.file_id);
        }
        if let Some(t) = self.type_aliases.get(name) {
            return Some(t.span.file_id);
        }
        if let Some(i) = self.interfaces.get(name) {
            return Some(i.span.file_id);
        }
        None
    }

    fn is_symbol_visible_quiet(&self, sym_name: &str, def_file_id: u32, use_span: Span) -> bool {
        if self.file_visibility.is_empty() {
            return true;
        }
        let use_file_id = if use_span.file_id != 0 {
            use_span.file_id
        } else {
            self.cur_file_id
        };
        if use_file_id == 0 || def_file_id == 0 {
            return true;
        }
        let Some(vis) = self.file_visibility.get(use_file_id as usize) else {
            return true;
        };
        let def_pkg = self
            .file_packages
            .get(def_file_id as usize)
            .copied()
            .unwrap_or(0);
        if def_pkg == 0 {
            return true;
        }
        // Explicit qualified namespace access (e.g. `types.Positive`, `math.min`):
        // strictly scoped to the qualified namespace's defining package(s)!
        if let Some(qpkgs) = vis.qualified_spans.get(&(use_span.start, use_span.end)) {
            return qpkgs.contains(&def_pkg);
        }
        if self.same_package(use_file_id, def_file_id) {
            return true;
        }
        if vis.glob_pkgs.contains(&def_pkg) {
            return true;
        }
        if vis
            .direct_items
            .get(sym_name)
            .is_some_and(|pkgs| pkgs.contains(&def_pkg))
        {
            return true;
        }
        false
    }

    fn check_symbol_visible(&mut self, sym_name: &str, def_file_id: u32, use_span: Span) -> bool {
        if self.is_symbol_visible_quiet(sym_name, def_file_id, use_span) {
            return true;
        }
        let use_file_id = if use_span.file_id != 0 {
            use_span.file_id
        } else {
            self.cur_file_id
        };
        let def_pkg = self
            .file_packages
            .get(def_file_id as usize)
            .copied()
            .unwrap_or(0);
        let ns_hint = self
            .file_visibility
            .get(use_file_id as usize)
            .and_then(|vis| {
                vis.imported_namespaces
                    .iter()
                    .find(|(_, (pkgs, _))| pkgs.contains(&def_pkg))
                    .map(|(ns, (_, imp_path))| (ns.clone(), imp_path.clone()))
            });
        let (msg, note) = if let Some((ns, imp_path)) = ns_hint {
            (
                format!(
                    "symbol `{}` from `{}` must be qualified as `{}.{}`",
                    sym_name, imp_path, ns, sym_name
                ),
                format!(
                    "use `{}.{}`, or explicitly import it with `import {}.{{{}}}` or `import {}.*`",
                    ns, sym_name, imp_path, sym_name, imp_path
                ),
            )
        } else {
            (
                format!("symbol `{}` is not imported into this file's scope", sym_name),
                format!(
                    "import its module (e.g. `import <pkg>`) and qualify it, or use `import <pkg>.{{{}}}` / `import <pkg>.*`",
                    sym_name
                ),
            )
        };
        self.diagnostics.push(Diagnostic {
            code: "E0108".into(),
            message: msg,
            span: use_span,
            notes: vec![note],
            counterexample: BTreeMap::new(),
        });
        false
    }

    fn validate_attr_list(
        &mut self,
        attrs: &[Attr],
        attr_decls: &BTreeMap<String, AttrDecl>,
        already_reported_spans: &BTreeSet<(u32, usize, usize)>,
    ) {
        let empty_vars = BTreeMap::new();
        for attr in attrs {
            if attr.source_name.is_some() {
                if let Some(decl) = attr_decls.get(&attr.name) {
                    let is_variadic = decl.params.iter().any(|p| p.is_variadic);
                    if is_variadic {
                        continue;
                    }
                    if attr.args.len() != decl.params.len() {
                        self.diagnostics.push(Diagnostic {
                            code: "E0202".into(),
                            message: format!(
                                "attribute `@{}` expects {} argument(s), found {}",
                                attr.display_name(),
                                decl.params.len(),
                                attr.args.len()
                            ),
                            span: attr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    } else {
                        for (p, a) in decl.params.iter().zip(attr.args.iter()) {
                            let aty =
                                self.infer_expr_type_expected(&a.value, Some(&p.ty), &empty_vars);
                            if !self.types_compatible(&p.ty, &aty) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "attribute `@{}` parameter `{}` expects `{}`, found `{}`",
                                        attr.display_name(),
                                        p.name,
                                        p.ty.display_name(),
                                        aty.display_name()
                                    ),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                }
            } else if !taut_syntax::is_builtin_attr_name(&attr.name) {
                let span_key = (attr.span.file_id, attr.span.start, attr.span.end);
                if already_reported_spans.contains(&span_key) {
                    continue;
                }
                let hint = if attr.name.starts_with("gpu.") {
                    "add `import std.nn.gpu` (or `import std.gpu.attr as gpu`) to bring `@gpu.*` into scope".to_string()
                } else if attr.name.starts_with("mem.") {
                    "add `import std.mem` to bring `@mem.no_heap` / `@mem.arena` / `@mem.fip` into scope".to_string()
                } else if attr.name.starts_with("ffi.") {
                    "add `import std.ffi` to bring `@ffi.*` into scope".to_string()
                } else if attr.name.starts_with("verify.") {
                    "add `import std.verify` to bring `@verify.*` into scope".to_string()
                } else if attr.name.starts_with("evolve.") {
                    "add `import std.evolve` to bring `@evolve.*` into scope".to_string()
                } else if attr.name.starts_with("lock.") {
                    "add `import std.lock` to bring `@lock.lattice` / `@lock.acquires` into scope".to_string()
                } else if attr.name.starts_with("sync.") {
                    "add `import std.sync.topology as sync` (or `import std.sync`) to bring `@sync.*` into scope".to_string()
                } else if attr.name.starts_with("web.") {
                    "add `import std.web.app as web` to bring `@web.*` route attributes into scope".to_string()
                } else if attr.name.starts_with("db.") {
                    "add `import std.db.ddl as db` to bring `@db.*` schema attributes into scope".to_string()
                } else {
                    "declare the attribute with `pub attr ...` or `import` the module that exports it".to_string()
                };
                self.diagnostics.push(Diagnostic {
                    code: "E0216".into(),
                    message: format!("unknown or unimported attribute `@{}`", attr.display_name()),
                    span: attr.span,
                    notes: vec![hint],
                    counterexample: BTreeMap::new(),
                });
            }
        }
    }

    fn may_infer_pure_int_ensures(&self, f: &FnDecl) -> bool {
        f.is_pure
            && f.ensures.is_empty()
            && f.type_params.is_empty()
            && f.ret_ty
                .as_ref()
                .is_some_and(|rt| self.is_int_type_name(&rt.display_name()))
    }

    fn check_all(&mut self, program: &Program) {
        self.check_all_with_options(program, false, false);
    }

    fn check_all_with_options(
        &mut self,
        program: &Program,
        force_serial: bool,
        bypass_fn_cache: bool,
    ) {
        let mut attr_decls: BTreeMap<String, AttrDecl> = BTreeMap::new();
        for item in &program.items {
            if let Item::AttrDecl(a) = item {
                attr_decls.insert(a.canonical().to_string(), a.clone());
                attr_decls.insert(a.name.clone(), a.clone());
            }
        }
        let already_reported_spans: BTreeSet<(u32, usize, usize)> = program
            .comptime_diagnostics
            .iter()
            .filter(|d| d.code == "E0216" || d.code == "E0105")
            .map(|d| (d.span.file_id, d.span.start, d.span.end))
            .collect();
        for item in &program.items {
            match item {
                Item::Fn(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::Record(d) => {
                    self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans);
                    for f in &d.fields {
                        self.validate_attr_list(&f.attrs, &attr_decls, &already_reported_spans);
                    }
                }
                Item::Enum(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::Interface(d) => {
                    self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans);
                    for m in &d.methods {
                        self.validate_attr_list(&m.attrs, &attr_decls, &already_reported_spans);
                    }
                }
                Item::Impl(d) => {
                    self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans);
                    for m in &d.methods {
                        self.validate_attr_list(&m.attrs, &attr_decls, &already_reported_spans);
                    }
                }
                Item::TypeAlias(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::ExternFn(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::Bitfield(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::Union(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::Const(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                Item::AttrDecl(d) => self.validate_attr_list(&d.attrs, &attr_decls, &already_reported_spans),
                _ => {}
            }
            match item {
                Item::Record(r) => {
                    let prev_fid = self.cur_file_id;
                    if r.span.file_id != 0 {
                        self.cur_file_id = r.span.file_id;
                    }
                    self.check_gpu_struct_decl(r);
                    let prev_tp = self.cur_type_params.clone();
                    let prev_bounds = self.cur_type_param_bounds.clone();
                    for tp in &r.type_params {
                        self.cur_type_params.insert(tp.clone());
                    }
                    for (k, v) in &r.type_param_bounds {
                        self.cur_type_param_bounds.insert(k.clone(), v.clone());
                    }
                    for (idx, f) in r.fields.iter().enumerate() {
                        self.check_type_bounds(&f.ty, f.span);
                        if idx >= 64
                            && !taut_syntax::has_repr_c(&r.attrs)
                            && !taut_syntax::has_gpu_struct(&r.attrs)
                            && self.type_is_rc_for_mask(&f.ty)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0705".into(),
                                message: format!(
                                    "record `{}` has reference-counted field `{}` at slot {} (exceeds 64-slot inline RC bitmask limit)",
                                    r.name, f.name, idx
                                ),
                                span: f.span,
                                notes: vec!["group fields into nested sub-records so every RC field sits at slot index < 64 for leak-free Perceus reclamation".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    self.cur_type_params = prev_tp;
                    self.cur_type_param_bounds = prev_bounds;
                    self.cur_file_id = prev_fid;
                }
                Item::Enum(e) => {
                    let prev_fid = self.cur_file_id;
                    if e.span.file_id != 0 {
                        self.cur_file_id = e.span.file_id;
                    }
                    let prev_tp = self.cur_type_params.clone();
                    let prev_bounds = self.cur_type_param_bounds.clone();
                    for tp in &e.type_params {
                        self.cur_type_params.insert(tp.clone());
                    }
                    for (k, v) in &e.type_param_bounds {
                        self.cur_type_param_bounds.insert(k.clone(), v.clone());
                    }
                    for v in &e.variants {
                        for (idx, f) in v.fields.iter().enumerate() {
                            self.check_type_bounds(&f.ty, f.span);
                            if idx >= 64 && self.type_is_rc_for_mask(&f.ty) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0705".into(),
                                    message: format!(
                                        "enum variant `{}.{}` has reference-counted payload field `{}` at slot {} (exceeds 64-slot inline RC bitmask limit)",
                                        e.name, v.name, f.name, idx
                                    ),
                                    span: f.span,
                                    notes: vec!["wrap payload fields into nested records so every RC slot index is < 64 for leak-free Perceus reclamation".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    self.cur_type_params = prev_tp;
                    self.cur_type_param_bounds = prev_bounds;
                    self.cur_file_id = prev_fid;
                }
                Item::TypeAlias(ta) => {
                    let prev_fid = self.cur_file_id;
                    if ta.span.file_id != 0 {
                        self.cur_file_id = ta.span.file_id;
                    }
                    let prev_tp = self.cur_type_params.clone();
                    let prev_bounds = self.cur_type_param_bounds.clone();
                    for tp in &ta.type_params {
                        self.cur_type_params.insert(tp.clone());
                    }
                    for (k, v) in &ta.type_param_bounds {
                        self.cur_type_param_bounds.insert(k.clone(), v.clone());
                    }
                    self.check_type_bounds(&ta.base, ta.span);
                    self.cur_type_params = prev_tp;
                    self.cur_type_param_bounds = prev_bounds;
                    self.cur_file_id = prev_fid;
                }
                Item::Bitfield(bf) => self.check_bitfield_decl(bf),
                Item::Const(c) => self.check_const_decl(c),
                // Phase 1: non-generic integer-returning `pure fn`s without explicit `ensures`
                // run sequentially so their interprocedurally inferred return intervals populate
                // `all_fns`/`pure_fns` before Phase-2 callers inspect them.
                Item::Fn(f) if self.may_infer_pure_int_ensures(f) => {
                    self.check_fn(f);
                }
                _ => {}
            }
        }

        // Phase 2: all remaining `Item::Fn` (including non-int/generic/ensures-annotated `pure fn`s)
        // and `Item::Impl` items are 100% read-only on shared symbol tables -> run through
        // per-function early-cutoff cache + multi-core parallel workers!
        let mut phase2_items: Vec<&Item> = Vec::new();
        for item in &program.items {
            match item {
                Item::Fn(f) if !self.may_infer_pure_int_ensures(f) => {
                    phase2_items.push(item);
                }
                Item::Impl(_) => phase2_items.push(item),
                _ => {}
            }
        }
        if phase2_items.is_empty() {
            return;
        }

        let recording = crate::smt::is_proof_recording();
        let use_fn_cache = !recording && !bypass_fn_cache && !crate::db::fn_mem_cache_disabled();
        let env_hash = if use_fn_cache {
            Some(crate::db::compute_fn_env_hash(program, &self.all_fns))
        } else {
            None
        };

        let mut results: Vec<Option<(Option<String>, ItemCheckDelta)>> =
            (0..phase2_items.len()).map(|_| None).collect();
        let mut misses: Vec<(usize, Option<String>, &Item)> = Vec::new();

        for (idx, item) in phase2_items.iter().enumerate() {
            if let Some(ref eh) = env_hash {
                let key = crate::db::compute_fn_item_key(eh, item, program);
                if let Some(hit) = crate::db::load_fn_delta_cached(&key) {
                    results[idx] = Some((None, hit));
                    continue;
                }
                misses.push((idx, Some(key), *item));
            } else {
                misses.push((idx, None, *item));
            }
        }

        #[cfg(target_arch = "wasm32")]
        let _ = force_serial;
        #[cfg(not(target_arch = "wasm32"))]
        let allow_parallel = !recording
            && !force_serial
            && std::env::var_os("TAUT_SERIAL_VERIFY").is_none()
            && misses.len() >= 4;

        #[cfg(not(target_arch = "wasm32"))]
        if allow_parallel {
            // Longest-Processing-Time-first (LPT) scheduling: sort by AST span size descending so
            // heavy verification items start immediately on t=0 (zero straggler tail latency!).
            // Merge order remains 100% deterministic because results are placed at `orig_idx`.
            misses.sort_by(|(_, _, a), (_, _, b)| {
                let sz = |it: &Item| match it {
                    Item::Fn(f) => f.span.end.saturating_sub(f.span.start),
                    Item::Impl(imp) => imp.span.end.saturating_sub(imp.span.start),
                    _ => 0,
                };
                sz(b).cmp(&sz(a))
            });
            let trace_timing = std::env::var_os("TAUT_TRACE_TIMING").is_some();
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
                .min(misses.len());
            if n_threads > 1 {
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let out_slots: Vec<std::sync::Mutex<Option<(Option<String>, ItemCheckDelta)>>> =
                    (0..misses.len()).map(|_| std::sync::Mutex::new(None)).collect();
                let misses_ref = &misses;
                let out_ref = &out_slots;
                let base_ctx: &CheckerCtx = &*self;
                std::thread::scope(|s| {
                    for _ in 0..n_threads {
                        let next_ref = &next_idx;
                        s.spawn(move || {
                            let mut worker = base_ctx.fork_worker();
                            loop {
                                let mi = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if mi >= misses_ref.len() {
                                    break;
                                }
                                let (_, ref key_opt, item) = misses_ref[mi];
                                let t0 = if trace_timing { Some(std::time::Instant::now()) } else { None };
                                match item {
                                    Item::Fn(f) => worker.check_fn(f),
                                    Item::Impl(imp) => worker.check_impl(imp),
                                    _ => {}
                                }
                                if let Some(start) = t0 {
                                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                                    if ms >= 100.0 {
                                        let label = match item {
                                            Item::Fn(f) => f.name.clone(),
                                            Item::Impl(imp) => format!("impl {}", imp.target_ty.display_name()),
                                            _ => "item".into(),
                                        };
                                        eprintln!("[taut-timing] {:<40} {:8.1}ms", label, ms);
                                    }
                                }
                                let delta = worker.take_delta();
                                *out_ref[mi].lock().unwrap() = Some((key_opt.clone(), delta));
                            }
                        });
                    }
                });
                for (mi, (orig_idx, _, _)) in misses.iter().enumerate() {
                    if let Some((key_opt, delta)) = out_slots[mi].lock().unwrap().take() {
                        if let Some(ref k) = key_opt {
                            crate::db::store_fn_delta_cached(k, &delta);
                        }
                        results[*orig_idx] = Some((None, delta));
                    }
                }
                for slot in results {
                    if let Some((_, delta)) = slot {
                        self.apply_delta(delta);
                    }
                }
                return;
            }
        }

        // Sequential fallback (small miss counts, WASM, `--emit-proofs`, or `TAUT_SERIAL_VERIFY=1`)
        if use_fn_cache {
            let mut worker = self.fork_worker();
            for (orig_idx, key_opt, item) in misses {
                match item {
                    Item::Fn(f) => worker.check_fn(f),
                    Item::Impl(imp) => worker.check_impl(imp),
                    _ => {}
                }
                let delta = worker.take_delta();
                if let Some(ref k) = key_opt {
                    crate::db::store_fn_delta_cached(k, &delta);
                }
                results[orig_idx] = Some((None, delta));
            }
            for slot in results {
                if let Some((_, delta)) = slot {
                    self.apply_delta(delta);
                }
            }
        } else {
            for (_, _, item) in misses {
                match item {
                    Item::Fn(f) => self.check_fn(f),
                    Item::Impl(imp) => self.check_impl(imp),
                    _ => {}
                }
            }
        }
    }

    fn type_is_rc_for_mask(&self, ty: &TypeExpr) -> bool {
        let base = self.resolve_base_type(ty);
        match base {
            TypeExpr::Dyn { .. }
            | TypeExpr::Tuple(_, _)
            | TypeExpr::Fn { .. }
            | TypeExpr::Array { .. } => true,
            TypeExpr::Named { name, .. } => {
                self.records.contains_key(&name)
                    || self.enums.contains_key(&name)
                    || taut_syntax::SimdKind::from_name(&name).is_some()
                    || matches!(
                        name.as_str(),
                        "Text"
                            | "List"
                            | "Option"
                            | "Result"
                            | "Range"
                            | "Bytes"
                            | "BytesSlice"
                            | "AtomicInt"
                            | "Mutex"
                            | "Cell"
                            | "Channel"
                            | "Weak"
                            | "Map"
                            | "Set"
                            | "Future"
                            | "GpuBuffer"
                            | "Any"
                    )
            }
        }
    }

    fn find_non_send_in_type(&self, ty: &TypeExpr, depth: usize) -> Option<(&'static str, String)> {
        if depth > 8 {
            return None;
        }
        let base = self.resolve_base_type(ty);
        match base {
            TypeExpr::Named { name, args, .. } => {
                if name == "Cell" {
                    return Some(("Cell", ty.display_name()));
                }
                if matches!(name.as_str(), "Ptr" | "MutPtr" | "CStr") {
                    return Some(("RawPtr", ty.display_name()));
                }
                for a in &args {
                    if let Some(found) = self.find_non_send_in_type(a, depth + 1) {
                        return Some(found);
                    }
                }
                if let Some(rec) = self.records.get(&name) {
                    for f in &rec.fields {
                        if let Some(found) = self.find_non_send_in_type(&f.ty, depth + 1) {
                            return Some(found);
                        }
                    }
                }
                if let Some(en) = self.enums.get(&name) {
                    for v in &en.variants {
                        for f in &v.fields {
                            if let Some(found) = self.find_non_send_in_type(&f.ty, depth + 1) {
                                return Some(found);
                            }
                        }
                    }
                }
                None
            }
            TypeExpr::Tuple(elems, _) => {
                for e in &elems {
                    if let Some(found) = self.find_non_send_in_type(e, depth + 1) {
                        return Some(found);
                    }
                }
                None
            }
            TypeExpr::Array { elem, .. } => self.find_non_send_in_type(&elem, depth + 1),
            _ => None,
        }
    }

    fn check_spawn_closure_send(
        &mut self,
        arg_expr: &Expr,
        spawn_api: &str,
        var_types: &BTreeMap<String, TypeExpr>,
    ) {
        let ExprKind::Lambda { params: lps, body: lbody, .. } = &arg_expr.kind else {
            return;
        };
        let mut bound: BTreeSet<String> = lps.iter().map(|p| p.name.clone()).collect();
        let mut captured = BTreeSet::new();
        collect_captured_idents_expr(lbody, &mut bound, &mut captured);

        let mut mut_bound: BTreeSet<String> = lps.iter().map(|p| p.name.clone()).collect();
        let mut mutated_outer = BTreeSet::new();
        collect_mutated_captured_idents_expr(lbody, &mut mut_bound, &mut mutated_outer);

        for cap in &mutated_outer {
            if var_types.contains_key(cap) {
                self.diagnostics.push(Diagnostic {
                    code: "E0611".into(),
                    message: format!(
                        "cannot mutate outer variable `{}` across concurrent boundary `{}` (implicitly boxed into non-Send `Cell`)",
                        cap, spawn_api
                    ),
                    span: arg_expr.span,
                    notes: vec![
                        "`Cell[T]` uses non-atomic interior mutability and is `!Send`; use `AtomicInt`, `Mutex[T]`, or `Channel[T]` for cross-thread shared state".into(),
                    ],
                    counterexample: BTreeMap::new(),
                });
            }
        }

        for cap in captured {
            if mutated_outer.contains(&cap) {
                continue;
            }
            if let Some(cty) = var_types.get(&cap) {
                if let Some((kind, desc)) = self.find_non_send_in_type(cty, 0) {
                    if kind == "Cell" {
                        self.diagnostics.push(Diagnostic {
                            code: "E0611".into(),
                            message: format!(
                                "cannot capture non-Send `{}` (`{}`) across concurrent boundary `{}`",
                                cap, desc, spawn_api
                            ),
                            span: arg_expr.span,
                            notes: vec![
                                "`Cell[T]` has non-atomic interior mutability and is `!Send`; replace with `AtomicInt`, `Mutex[T]`, or `Channel[T]`".into(),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    } else if kind == "RawPtr" && !self.in_unsafe {
                        self.diagnostics.push(Diagnostic {
                            code: "E0810".into(),
                            message: format!(
                                "cannot capture non-Send raw pointer `{}` (`{}`) across OS thread boundary outside `unsafe`",
                                cap, desc
                            ),
                            span: arg_expr.span,
                            notes: vec![
                                "MVS value types (`Int`/`Float`/`Text`/`Bytes`/`Record`/`List`/`Map`) and `AtomicInt`/`Mutex`/`Channel` are `Send`; raw pointers require `unsafe`".into(),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
            }
        }
    }

    fn is_gpu_pod_type(&self, ty: &TypeExpr, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        let base = self.resolve_base_type(ty);
        match base {
            TypeExpr::Named { name, args, .. } => {
                if let Some(sk) = ScalarKind::from_name(&name) {
                    return sk.is_int() || sk.is_float();
                }
                if name == "SimdVec" {
                    return true;
                }
                if name == "Array" && args.len() == 2 {
                    return self.is_gpu_pod_type(&args[0], depth + 1);
                }
                if let Some(sub) = self.records.get(&name) {
                    return taut_syntax::has_gpu_struct(&sub.attrs)
                        || taut_syntax::has_repr_c(&sub.attrs);
                }
                false
            }
            TypeExpr::Array { elem, .. } => self.is_gpu_pod_type(&elem, depth + 1),
            _ => false,
        }
    }

    fn check_gpu_struct_decl(&mut self, rec: &RecordDecl) {
        let Some(mode) = taut_syntax::gpu_struct_mode(&rec.attrs) else {
            return;
        };
        if !matches!(mode.as_str(), "std140" | "std430" | "metal") {
            self.diagnostics.push(Diagnostic {
                code: "E0830".into(),
                message: format!(
                    "`@gpu.struct` on `{}` has unsupported layout mode `{}` (expected `std140`, `std430`, or `metal`)",
                    rec.name, mode
                ),
                span: rec.span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
            return;
        }
        let mut bad = false;
        for f in &rec.fields {
            if !self.is_gpu_pod_type(&f.ty, 0) {
                bad = true;
                self.diagnostics.push(Diagnostic {
                    code: "E0830".into(),
                    message: format!(
                        "`@gpu.struct` record `{}` field `{}` has non-POD / heap-managed type `{}`",
                        rec.name,
                        f.name,
                        f.ty.display_name()
                    ),
                    span: f.span,
                    notes: vec![
                        "GPU structs must contain only POD scalar, fixed array, SimdVec, or nested `@gpu.struct` fields (zero RC pointers)".into(),
                    ],
                    counterexample: BTreeMap::new(),
                });
            }
        }
        if !bad {
            let mut eng = LayoutEngine::default();
            for (k, r) in self.records.iter() {
                eng.records.insert(k.clone(), r.clone());
            }
            for (k, ta) in self.type_aliases.iter() {
                eng.aliases.insert(k.clone(), ta.base.clone());
            }
            if let Some(lay) = eng.struct_layout(&rec.name) {
                if mode == "std140" && lay.size % 16 != 0 {
                    self.diagnostics.push(Diagnostic {
                        code: "E0830".into(),
                        message: format!(
                            "`@gpu.struct(\"std140\")` record `{}` size {}B is not 16-byte aligned",
                            rec.name, lay.size
                        ),
                        span: rec.span,
                        notes: vec!["add padding fields or switch to `@gpu.struct(\"std430\")`".into()],
                        counterexample: BTreeMap::new(),
                    });
                } else {
                    self.proofs.push(ProofRecord {
                        obligation: format!(
                            "@gpu.struct({}) POD & layout proof for `{}` ({}B, align {}B)",
                            mode, rec.name, lay.size, lay.align
                        ),
                        tier: ProofTier::L0Fast,
                        span: rec.span,
                    });
                }
            }
        }
    }

    fn check_bitfield_decl(&mut self, bf: &BitfieldDecl) {
        let backing = self.resolve_base_type(&bf.backing_ty);
        let sk = match &backing {
            TypeExpr::Named { name, .. } => ScalarKind::from_name(name),
            _ => None,
        };
        let Some(sk) = sk.filter(|k| k.is_unsigned()) else {
            self.diagnostics.push(Diagnostic {
                code: "E0610".into(),
                message: format!(
                    "bitfield `{}` backing type `{}` must be an unsigned integer (UInt8/UInt16/UInt32/UInt64)",
                    bf.name,
                    bf.backing_ty.display_name()
                ),
                span: bf.span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
            return;
        };
        let total_bits: u32 = bf.fields.iter().map(|f| f.bits).sum();
        if total_bits > sk.bit_width() {
            self.diagnostics.push(Diagnostic {
                code: "E0610".into(),
                message: format!(
                    "bitfield `{}` uses {} bits, exceeding backing `{}` ({} bits)",
                    bf.name,
                    total_bits,
                    bf.backing_ty.display_name(),
                    sk.bit_width()
                ),
                span: bf.span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        } else {
            self.proofs.push(ProofRecord {
                obligation: format!(
                    "bitfield `{}` ({} / {} bits) fits in `{}`",
                    bf.name,
                    total_bits,
                    sk.bit_width(),
                    bf.backing_ty.display_name()
                ),
                tier: ProofTier::L0Fast,
                span: bf.span,
            });
        }
    }

    fn check_const_decl(&mut self, c: &ConstDecl) {
        let vt = BTreeMap::new();
        let actual = self.infer_expr_type_expected(&c.value, Some(&c.ty), &vt);
        if !self.types_compatible(&c.ty, &actual) {
            self.diagnostics.push(Diagnostic {
                code: "E0205".into(),
                message: format!(
                    "const `{}` expects `{}`, found `{}`",
                    c.name,
                    c.ty.display_name(),
                    actual.display_name()
                ),
                span: c.span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
    }

    fn type_implements(&self, ty: &TypeExpr, iface_name: &str) -> bool {
        let base = self.resolve_base_type(ty);
        match &base {
            TypeExpr::Dyn { interface, .. } => interface == iface_name,
            TypeExpr::Named { name, .. } => {
                if name == "Any" {
                    return true;
                }
                if self.interface_impls.contains_key(&(iface_name.to_string(), name.clone())) {
                    return true;
                }
                if let TypeExpr::Named { name: orig, .. } = ty {
                    if self.interface_impls.contains_key(&(iface_name.to_string(), orig.clone())) {
                        return true;
                    }
                }
                if let Some(bounds) = self.cur_type_param_bounds.get(name) {
                    if bounds.iter().any(|b| b == iface_name) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn is_object_safe(&self, iface_name: &str) -> Result<(), String> {
        let Some(iface) = self.interfaces.get(iface_name) else {
            return Err(format!("unknown interface `{}`", iface_name));
        };
        for m in &iface.methods {
            if !m.params.first().is_some_and(|p| p.name == "self") {
                return Err(format!(
                    "interface `{}` is not object-safe: method `{}` has no `self` receiver",
                    iface_name, m.name
                ));
            }
            if !m.type_params.is_empty() {
                return Err(format!(
                    "interface `{}` is not object-safe: method `{}` has generic type parameters",
                    iface_name, m.name
                ));
            }
            for p in m.params.iter().skip(1) {
                if p.ty.display_name().contains("Self") {
                    return Err(format!(
                        "interface `{}` is not object-safe: parameter `{}` of `{}` mentions `Self`",
                        iface_name, p.name, m.name
                    ));
                }
            }
            if let Some(rt) = &m.ret_ty {
                if rt.display_name().contains("Self") {
                    return Err(format!(
                        "interface `{}` is not object-safe: return type of `{}` mentions `Self`",
                        iface_name, m.name
                    ));
                }
            }
        }
        Ok(())
    }

    fn check_dyn_type_valid(&mut self, ty: &TypeExpr, span: Span) {
        match ty {
            TypeExpr::Dyn { interface, args, .. } => {
                if !self.interfaces.contains_key(interface) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0500".into(),
                        message: format!("unknown interface `{}` in `dyn {}`", interface, interface),
                        span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                } else if let Err(reason) = self.is_object_safe(interface) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0506".into(),
                        message: reason,
                        span,
                        notes: vec!["use static generic constraint `[T Interface]` instead of `dyn Interface`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for a in args {
                    self.check_dyn_type_valid(a, span);
                }
            }
            TypeExpr::Named { args, .. } => {
                for a in args {
                    self.check_dyn_type_valid(a, span);
                }
            }
            TypeExpr::Tuple(es, _) => {
                for e in es {
                    self.check_dyn_type_valid(e, span);
                }
            }
            TypeExpr::Fn { params, ret, .. } => {
                for p in params {
                    self.check_dyn_type_valid(p, span);
                }
                if let Some(r) = ret {
                    self.check_dyn_type_valid(r, span);
                }
            }
            TypeExpr::Array { elem, .. } => {
                self.check_dyn_type_valid(elem, span);
            }
        }
    }

    fn resolve_method_candidates(&self, recv_ty: &TypeExpr, method_name: &str) -> Vec<FnDecl> {
        let base = self.resolve_base_type(recv_ty);
        match &base {
            TypeExpr::Dyn { interface, .. } => {
                if let Some(idecl) = self.interfaces.get(interface) {
                    if let Some(m) = idecl.methods.iter().find(|m| m.name == method_name) {
                        return vec![iface_method_to_fn_decl(m, recv_ty)];
                    }
                }
                Vec::new()
            }
            TypeExpr::Named { name, args, .. } => {
                // 1. Bounded generic type parameter `T` -> check bound interfaces
                if let Some(bounds) = self.cur_type_param_bounds.get(name) {
                    for b in bounds {
                        if let Some(idecl) = self.interfaces.get(b) {
                            if let Some(m) = idecl.methods.iter().find(|m| m.name == method_name) {
                                return vec![iface_method_to_fn_decl(m, recv_ty)];
                            }
                        }
                    }
                }
                // 2. Inherent method(s) on exact or base type name
                let lookup_names: Vec<String> = match recv_ty {
                    TypeExpr::Named { name: orig, .. } if orig != name => {
                        vec![orig.clone(), name.clone()]
                    }
                    _ => vec![name.clone()],
                };
                for tn in &lookup_names {
                    if let Some(list) = self.inherent_methods.get(&(tn.clone(), method_name.to_string())) {
                        if !list.is_empty() {
                            return list
                                .iter()
                                .map(|m| self.instantiate_container_method(m, tn, args))
                                .collect();
                        }
                    }
                }
                // 3. Interface impl method on concrete type
                for tn in &lookup_names {
                    if let Some(list) = self.impl_methods.get(&(tn.clone(), method_name.to_string())) {
                        if let Some((_, m)) = list.first() {
                            return vec![self.instantiate_container_method(m, tn, args)];
                        }
                    }
                }
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn resolve_method_sig(&self, recv_ty: &TypeExpr, method_name: &str) -> Option<FnDecl> {
        self.resolve_method_candidates(recv_ty, method_name)
            .into_iter()
            .next()
    }

    fn resolve_assoc_method_candidates(&self, type_name: &str, method_name: &str) -> Vec<FnDecl> {
        if let Some(bounds) = self.cur_type_param_bounds.get(type_name) {
            for b in bounds {
                if let Some(idecl) = self.interfaces.get(b) {
                    if let Some(m) = idecl.methods.iter().find(|m| m.name == method_name) {
                        return vec![iface_method_to_fn_decl(m, &named_ty(type_name))];
                    }
                }
            }
        }
        if let Some(list) = self
            .inherent_methods
            .get(&(type_name.to_string(), method_name.to_string()))
        {
            if !list.is_empty() {
                return list.clone();
            }
        }
        if let Some(list) = self
            .impl_methods
            .get(&(type_name.to_string(), method_name.to_string()))
        {
            if let Some((_, m)) = list.first() {
                return vec![m.clone()];
            }
        }
        Vec::new()
    }

    fn match_overload_arg_rank(
        &self,
        param_ty: &TypeExpr,
        arg_expr: &Expr,
        cand_tps: &[String],
        unify_map: &mut BTreeMap<String, TypeExpr>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<u8> {
        let natural_ty = self.infer_expr_type(arg_expr, var_types);
        let natural_base = self.resolve_base_type(&natural_ty);
        // Generic parameter match
        if let TypeExpr::Named { name, args, .. } = param_ty {
            if args.is_empty() && cand_tps.contains(name) {
                if natural_base.display_name() != "Any" {
                    if let Some(prev) = unify_map.get(name) {
                        if !self.types_compatible(prev, &natural_base) {
                            return None;
                        }
                    } else {
                        unify_map.insert(name.clone(), natural_base);
                    }
                }
                return Some(0);
            }
        }
        // Container/compound type containing candidate type parameters (e.g. `List[T]`)
        let uses_cand_tp = !cand_tps.is_empty() && {
            fn contains_tp(ty: &TypeExpr, tps: &[String]) -> bool {
                match ty {
                    TypeExpr::Named { name, args, .. } => {
                        (args.is_empty() && tps.contains(name))
                            || args.iter().any(|a| contains_tp(a, tps))
                    }
                    TypeExpr::Dyn { args, .. } => args.iter().any(|a| contains_tp(a, tps)),
                    TypeExpr::Tuple(es, _) => es.iter().any(|e| contains_tp(e, tps)),
                    TypeExpr::Fn { params, ret, .. } => {
                        params.iter().any(|p| contains_tp(p, tps))
                            || ret.as_deref().is_some_and(|r| contains_tp(r, tps))
                    }
                    TypeExpr::Array { elem, .. } => contains_tp(elem, tps),
                }
            }
            contains_tp(param_ty, cand_tps)
        };
        if uses_cand_tp {
            let mut local_unify = unify_map.clone();
            self.unify_type_pattern(param_ty, &natural_base, cand_tps, &mut local_unify);
            let inst_p = subst_type_expr(param_ty, &local_unify);
            let hinted_ty = self.infer_expr_type_expected(arg_expr, Some(&inst_p), var_types);
            if self.types_compatible(&inst_p, &hinted_ty) {
                *unify_map = local_unify;
                return Some(0);
            }
            return None;
        }
        // Concrete parameter type: compare erased base type keys first for Exact match (rank 2)
        let p_key = erased_type_key(param_ty, &self.type_aliases);
        let a_key = erased_type_key(&natural_base, &self.type_aliases);
        if natural_base.display_name() != "Any" && !a_key.contains("_Any") && p_key == a_key {
            return Some(2);
        }
        // Fallback: expected-type-directed inference (e.g. `[]` -> `List[Int]`, `None` -> `Option[T]`,
        // `42` -> `Int8`, `dyn Interface` coercion, or lambda inference) gives Compatible match (rank 1).
        let hinted_ty = self.infer_expr_type_expected(arg_expr, Some(param_ty), var_types);
        if self.types_compatible(param_ty, &hinted_ty) {
            return Some(1);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn select_overload(
        &self,
        label: &str,
        cands: &[FnDecl],
        has_self: bool,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) -> Result<FnDecl, Diagnostic> {
        if cands.len() == 1 {
            return Ok(cands[0].clone());
        }
        // Score each matching candidate with a rank vector aligned to explicitly passed `args[0..args.len()]`
        let mut matches: Vec<(FnDecl, Vec<u8>)> = Vec::new();
        for cand in cands {
            let cand_has_self = cand.params.first().is_some_and(|p| p.name == "self");
            if has_self && !cand_has_self {
                continue;
            }
            let explicit_params = if has_self {
                &cand.params[1..]
            } else {
                &cand.params[..]
            };
            if !type_args.is_empty() && type_args.len() > cand.type_params.len() {
                continue;
            }
            // Pre-substitute explicit `type_args` if provided
            let mut pre_subst = BTreeMap::new();
            for (tp, ta) in cand.type_params.iter().zip(type_args.iter()) {
                pre_subst.insert(tp.clone(), ta.clone());
            }
            let eff_params: Vec<ParamDecl> = if pre_subst.is_empty() {
                explicit_params.to_vec()
            } else {
                explicit_params
                    .iter()
                    .map(|p| {
                        let mut p2 = p.clone();
                        p2.ty = subst_type_expr(&p.ty, &pre_subst);
                        p2
                    })
                    .collect()
            };
            let rem_tps: Vec<String> = cand
                .type_params
                .iter()
                .filter(|tp| !pre_subst.contains_key(*tp))
                .cloned()
                .collect();

            // Verify arity + named + default binding
            if resolve_call_args(&eff_params, args, span).is_err() {
                continue;
            }

            // Compute call-order rank for each explicitly passed arg
            let has_var = eff_params.last().is_some_and(|p| p.is_variadic);
            let fixed_n = if has_var {
                eff_params.len() - 1
            } else {
                eff_params.len()
            };
            let mut ranks = Vec::with_capacity(args.len() + 1);
            let mut unify_map = BTreeMap::new();
            let mut ok = true;
            let mut next_pos = 0usize;
            for a in args {
                let p_ty_opt: Option<&TypeExpr> = if let Some(ref k) = a.name {
                    eff_params[..fixed_n]
                        .iter()
                        .find(|p| p.name == *k)
                        .map(|p| &p.ty)
                } else if next_pos < fixed_n {
                    let idx = next_pos;
                    next_pos += 1;
                    eff_params.get(idx).map(|p| &p.ty)
                } else if has_var {
                    eff_params.get(fixed_n).map(|p| &p.ty)
                } else {
                    None
                };
                let Some(pty) = p_ty_opt else {
                    ok = false;
                    break;
                };
                if let Some(rank) = self.match_overload_arg_rank(
                    pty,
                    &a.value,
                    &rem_tps,
                    &mut unify_map,
                    var_types,
                ) {
                    ranks.push(rank);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                // Non-variadic exact arity overload strictly preferred over variadic overload!
                ranks.push(if has_var { 0 } else { 1 });
                matches.push((cand.clone(), ranks));
            }
        }

        if matches.is_empty() {
            let arg_ty_str: Vec<String> = args
                .iter()
                .map(|a| {
                    let ty = self.infer_expr_type(&a.value, var_types).display_name();
                    if let Some(ref k) = a.name {
                        format!("{}={}", k, ty)
                    } else {
                        ty
                    }
                })
                .collect();
            let notes: Vec<String> = cands
                .iter()
                .map(|c| format!("candidate: `{}{}`", label, format_overload_param_sig(&c.params)))
                .collect();
            return Err(Diagnostic {
                code: "E0202".into(),
                message: format!(
                    "no matching overload for `{}` with arguments `({})`",
                    label,
                    arg_ty_str.join(", ")
                ),
                span,
                notes,
                counterexample: BTreeMap::new(),
            });
        }

        // Keep only non-dominated maximal candidates
        let mut best: Vec<usize> = Vec::new();
        for i in 0..matches.len() {
            let dominated = (0..matches.len()).any(|j| {
                if i == j {
                    return false;
                }
                let ra = &matches[j].1;
                let rb = &matches[i].1;
                ra.len() == rb.len()
                    && ra.iter().zip(rb.iter()).all(|(a, b)| a >= b)
                    && ra.iter().zip(rb.iter()).any(|(a, b)| a > b)
            });
            if !dominated {
                best.push(i);
            }
        }

        if best.len() == 1 {
            return Ok(matches[best[0]].0.clone());
        }

        let notes: Vec<String> = best
            .iter()
            .map(|&idx| {
                format!(
                    "candidate: `{}{}`",
                    label,
                    format_overload_param_sig(&matches[idx].0.params)
                )
            })
            .collect();
        Err(Diagnostic {
            code: "E0202".into(),
            message: format!("ambiguous overload call to `{}`", label),
            span,
            notes,
            counterexample: BTreeMap::new(),
        })
    }

    fn resolve_fn_overload(
        &self,
        fname: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        callee_span: Span,
        call_span: Span,
    ) -> Option<Result<FnDecl, Diagnostic>> {
        let cands = self.fn_overloads.get(fname)?;
        let visible: Vec<FnDecl> = cands
            .iter()
            .filter(|c| self.is_symbol_visible_quiet(fname, c.span.file_id, callee_span))
            .cloned()
            .collect();
        if visible.is_empty() {
            return None;
        }
        Some(self.select_overload(fname, &visible, false, type_args, args, var_types, call_span))
    }

    fn resolve_fn_overload_best(
        &self,
        fname: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        callee_span: Span,
    ) -> Option<FnDecl> {
        let cands = self.fn_overloads.get(fname)?;
        let visible: Vec<FnDecl> = cands
            .iter()
            .filter(|c| self.is_symbol_visible_quiet(fname, c.span.file_id, callee_span))
            .cloned()
            .collect();
        let pool = if visible.is_empty() { cands } else { &visible };
        self.select_overload(fname, pool, false, type_args, args, var_types, Span::default())
            .ok()
            .or_else(|| pool.first().cloned())
    }

    fn resolve_method_overload(
        &self,
        recv_ty: &TypeExpr,
        method_name: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) -> Option<Result<FnDecl, Diagnostic>> {
        let cands = self.resolve_method_candidates(recv_ty, method_name);
        if cands.is_empty() {
            return None;
        }
        let label = format!("{}.{}", recv_ty.display_name(), method_name);
        Some(self.select_overload(&label, &cands, true, type_args, args, var_types, span))
    }

    fn resolve_method_overload_best(
        &self,
        recv_ty: &TypeExpr,
        method_name: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<FnDecl> {
        let cands = self.resolve_method_candidates(recv_ty, method_name);
        if cands.is_empty() {
            return None;
        }
        let label = format!("{}.{}", recv_ty.display_name(), method_name);
        self.select_overload(&label, &cands, true, type_args, args, var_types, Span::default())
            .ok()
            .or_else(|| cands.into_iter().next())
    }

    fn resolve_assoc_method_overload(
        &self,
        type_name: &str,
        method_name: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) -> Option<Result<FnDecl, Diagnostic>> {
        let cands = self.resolve_assoc_method_candidates(type_name, method_name);
        if cands.is_empty() {
            return None;
        }
        let label = format!("{}.{}", type_name, method_name);
        Some(self.select_overload(&label, &cands, false, type_args, args, var_types, span))
    }

    fn resolve_assoc_method_overload_best(
        &self,
        type_name: &str,
        method_name: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<FnDecl> {
        let cands = self.resolve_assoc_method_candidates(type_name, method_name);
        if cands.is_empty() {
            return None;
        }
        let label = format!("{}.{}", type_name, method_name);
        self.select_overload(&label, &cands, false, type_args, args, var_types, Span::default())
            .ok()
            .or_else(|| cands.into_iter().next())
    }

    fn resolve_iterator_elem_ty(&self, iter_ty: &TypeExpr) -> Option<TypeExpr> {
        let base = self.resolve_base_type(iter_ty);
        match &base {
            TypeExpr::Array { .. } => return None,
            TypeExpr::Named { name, .. }
                if matches!(name.as_str(), "Range" | "List" | "Map" | "Any") =>
            {
                return None;
            }
            _ => {}
        }
        let sig = self.resolve_method_sig(iter_ty, "next")?;
        if sig.params.len() != 1 {
            return None;
        }
        let mut ret = sig.ret_ty?;
        if let Some(item_ty) = self.resolve_assoc_for_type(iter_ty, "Item", 0) {
            let mut sub = BTreeMap::new();
            sub.insert("Self.Item".into(), item_ty);
            ret = subst_type_expr(&ret, &sub);
        }
        match self.resolve_base_type(&ret) {
            TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
                Some(args[0].clone())
            }
            _ => None,
        }
    }

    fn resolve_op_method(&self, recv_ty: &TypeExpr, method: &str) -> Option<FnDecl> {
        let base = self.resolve_base_type(recv_ty);
        match &base {
            TypeExpr::Array { .. } | TypeExpr::Tuple(_, _) | TypeExpr::Fn { .. } => return None,
            TypeExpr::Named { name, .. } => {
                if self.scalar_kind_of_ty(&base).is_some()
                    || self.bitfields.contains_key(name)
                    || matches!(
                        name.as_str(),
                        "Bool" | "Text" | "Bytes" | "List" | "Any" | "Ptr" | "MutPtr" | "CStr"
                    )
                {
                    return None;
                }
            }
            TypeExpr::Dyn { .. } => {}
        }
        let mut sig = self.resolve_method_sig(recv_ty, method)?;
        let mut sub = BTreeMap::new();
        for assoc in ["Key", "Output", "Item"] {
            if let Some(aty) = self.resolve_assoc_for_type(recv_ty, assoc, 0) {
                sub.insert(format!("Self.{assoc}"), aty);
            }
        }
        if !sub.is_empty() {
            for p in &mut sig.params {
                p.ty = subst_type_expr(&p.ty, &sub);
            }
            if let Some(rt) = &sig.ret_ty {
                sig.ret_ty = Some(subst_type_expr(rt, &sub));
            }
        }
        Some(sig)
    }

    fn resolve_assoc_for_type(
        &self,
        concrete_ty: &TypeExpr,
        assoc: &str,
        depth: usize,
    ) -> Option<TypeExpr> {
        if depth > 8 {
            return None;
        }
        let base = self.resolve_base_type(concrete_ty);
        let TypeExpr::Named { name, args, .. } = &base else {
            return None;
        };
        let (impl_tps, raw_aty) = self.type_assoc_types.get(&(name.clone(), assoc.to_string()))?;
        if impl_tps.is_empty() {
            return Some(raw_aty.clone());
        }
        let mut local_subst = BTreeMap::new();
        for (tp, ta) in impl_tps.iter().zip(args.iter()) {
            local_subst.insert(tp.clone(), ta.clone());
        }
        self.expand_assoc_projections_depth(&mut local_subst, depth + 1);
        Some(subst_type_expr(raw_aty, &local_subst))
    }

    fn expand_assoc_projections(&self, subst: &mut BTreeMap<String, TypeExpr>) {
        self.expand_assoc_projections_depth(subst, 0);
    }

    fn expand_assoc_projections_depth(&self, subst: &mut BTreeMap<String, TypeExpr>, depth: usize) {
        if depth > 8 {
            return;
        }
        let base_bindings: Vec<(String, TypeExpr)> = subst
            .iter()
            .filter(|(k, _)| !k.contains('.'))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let assoc_names: Vec<String> = self
            .type_assoc_types
            .keys()
            .map(|(_, a)| a.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for (tp, concrete_ty) in base_bindings {
            for assoc in &assoc_names {
                if let Some(resolved) = self.resolve_assoc_for_type(&concrete_ty, assoc, depth + 1)
                {
                    subst.insert(format!("{tp}.{assoc}"), resolved);
                }
            }
        }
    }

    fn instantiate_container_method(&self, m: &FnDecl, _tn: &str, type_args: &[TypeExpr]) -> FnDecl {
        if type_args.is_empty() || m.type_params.is_empty() {
            return m.clone();
        }
        let mut subst = BTreeMap::new();
        for (tp, ta) in m.type_params.iter().zip(type_args.iter()) {
            subst.insert(tp.clone(), ta.clone());
        }
        self.expand_assoc_projections(&mut subst);
        let mut out = m.clone();
        for p in &mut out.params {
            p.ty = subst_type_expr(&p.ty, &subst);
        }
        if let Some(rt) = &out.ret_ty {
            out.ret_ty = Some(subst_type_expr(rt, &subst));
        }
        // Keep only remaining unbound method-level type parameters (e.g. `U` in `List[T].map[U]`)
        out.type_params = m.type_params.iter().skip(type_args.len()).cloned().collect();
        out
    }

    fn resolve_assoc_method_sig(&self, type_name: &str, method_name: &str) -> Option<FnDecl> {
        self.resolve_assoc_method_candidates(type_name, method_name)
            .into_iter()
            .next()
    }

    fn unify_type_pattern(
        &self,
        pat: &TypeExpr,
        actual: &TypeExpr,
        tps: &[String],
        subst: &mut BTreeMap<String, TypeExpr>,
    ) {
        let act = self.resolve_base_type(actual);
        let pat_res = match pat {
            TypeExpr::Named { name, args, .. } if args.is_empty() && tps.contains(name) => pat.clone(),
            _ => self.resolve_base_type(pat),
        };
        match (&pat_res, &act) {
            (TypeExpr::Named { name, args, .. }, _)
                if args.is_empty() && tps.contains(name) =>
            {
                if act.display_name() != "Any" {
                    subst.entry(name.clone()).or_insert_with(|| act.clone());
                }
            }
            (
                TypeExpr::Named { name: pn, args: pa, .. },
                TypeExpr::Named { name: an, args: aa, .. },
            ) if pn == an && pa.len() == aa.len() => {
                for (x, y) in pa.iter().zip(aa.iter()) {
                    self.unify_type_pattern(x, y, tps, subst);
                }
            }
            (TypeExpr::Tuple(pe, _), TypeExpr::Tuple(ae, _)) if pe.len() == ae.len() => {
                for (x, y) in pe.iter().zip(ae.iter()) {
                    self.unify_type_pattern(x, y, tps, subst);
                }
            }
            (
                TypeExpr::Fn { params: pp, ret: pr, .. },
                TypeExpr::Fn { params: ap, ret: ar, .. },
            ) if pp.len() == ap.len() => {
                for (x, y) in pp.iter().zip(ap.iter()) {
                    self.unify_type_pattern(x, y, tps, subst);
                }
                if let (Some(pr_ty), Some(ar_ty)) = (pr, ar) {
                    self.unify_type_pattern(pr_ty, ar_ty, tps, subst);
                }
            }
            _ => {}
        }
    }

    fn instantiate_method_from_args(
        &self,
        m: &FnDecl,
        has_self: bool,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> FnDecl {
        if m.type_params.is_empty() {
            return m.clone();
        }
        let explicit_params = if has_self && m.params.first().is_some_and(|p| p.name == "self") {
            &m.params[1..]
        } else {
            &m.params[..]
        };
        let mut subst = BTreeMap::new();
        let resolved_slots = resolve_call_args_best_effort(explicit_params, args);
        // Pass 1: unify non-lambda arguments first (e.g. `init U` in `fold(init, |acc, x| ...)`!)
        for (p, opt_ra) in explicit_params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let aty = self.infer_expr_type(&a.value, var_types);
                self.unify_type_pattern(&p.ty, &aty, &m.type_params, &mut subst);
            }
        }
        // Expand associated type projections `T.Assoc` BEFORE lambda unification so unannotated
        // lambdas like `|acc, x| acc + x` receive concrete `I.Item` parameter types!
        self.expand_assoc_projections(&mut subst);
        // Pass 2: unify lambda arguments using expected parameter types after substituting Pass 1!
        for (p, opt_ra) in explicit_params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            if matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let expected_pty = subst_type_expr(&p.ty, &subst);
                let aty = self.infer_expr_type_expected(&a.value, Some(&expected_pty), var_types);
                self.unify_type_pattern(&p.ty, &aty, &m.type_params, &mut subst);
            }
        }
        for tp in &m.type_params {
            subst.entry(tp.clone()).or_insert_with(|| named_ty("Any"));
        }
        self.expand_assoc_projections(&mut subst);
        let mut out = m.clone();
        for p in &mut out.params {
            p.ty = subst_type_expr(&p.ty, &subst);
        }
        if let Some(rt) = &out.ret_ty {
            out.ret_ty = Some(subst_type_expr(rt, &subst));
        }
        out.type_params.clear();
        out
    }

    fn instantiate_assoc_method_from_args(
        &self,
        m: &FnDecl,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> FnDecl {
        self.instantiate_method_from_args(m, false, args, var_types)
    }

    fn is_const_param_kind_name(name: &str) -> bool {
        ScalarKind::from_name(name).is_some()
            || matches!(name, "Bool" | "Text" | "DType" | "Shape")
    }

    fn check_type_bounds(&mut self, ty: &TypeExpr, span: Span) {
        match ty {
            TypeExpr::Named { name, args, span: ty_span, .. } => {
                if !self.cur_type_params.contains(name) {
                    if let Some(def_fid) = self.lookup_type_def_file_id(name) {
                        let eff_span = if ty_span.file_id != 0 || ty_span.start != 0 || ty_span.end != 0 {
                            *ty_span
                        } else {
                            span
                        };
                        self.check_symbol_visible(name, def_fid, eff_span);
                    }
                }
                if let Some(rec) = self.records.get(name).cloned() {
                    for (tp, ta) in rec.type_params.iter().zip(args.iter()) {
                        let ta_name = ta.display_name();
                        if ta_name != "Any"
                            && !self.cur_type_params.contains(&ta_name)
                            && !ta_name
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_ascii_digit() || c == '-')
                        {
                            if let Some(bounds) = rec.type_param_bounds.get(tp) {
                                for b in bounds {
                                    if Self::is_const_param_kind_name(b) {
                                        continue;
                                    }
                                    if !self.type_implements(ta, b) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0505".into(),
                                            message: format!(
                                                "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                                ta_name,
                                                b,
                                                tp,
                                                name
                                            ),
                                            span,
                                            notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta_name)],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(en) = self.enums.get(name).cloned() {
                    for (tp, ta) in en.type_params.iter().zip(args.iter()) {
                        let ta_name = ta.display_name();
                        if ta_name != "Any"
                            && !self.cur_type_params.contains(&ta_name)
                            && !ta_name
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_ascii_digit() || c == '-')
                        {
                            if let Some(bounds) = en.type_param_bounds.get(tp) {
                                for b in bounds {
                                    if Self::is_const_param_kind_name(b) {
                                        continue;
                                    }
                                    if !self.type_implements(ta, b) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0505".into(),
                                            message: format!(
                                                "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                                ta_name,
                                                b,
                                                tp,
                                                name
                                            ),
                                            span,
                                            notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta_name)],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(alias) = self.type_aliases.get(name).cloned() {
                    if !alias.type_params.is_empty() && !alias.type_param_bounds.is_empty() {
                        let (bindings, _) = resolve_type_args(
                            &alias.type_params,
                            &alias.type_param_defaults,
                            alias.variadic_param.as_deref(),
                            args,
                        );
                        for tp in &alias.type_params {
                            if let Some(ta) = bindings.get(tp) {
                                let ta_name = ta.display_name();
                                if ta_name != "Any"
                                    && !self.cur_type_params.contains(&ta_name)
                                    && !ta_name
                                        .chars()
                                        .next()
                                        .is_some_and(|c| c.is_ascii_digit() || c == '-')
                                {
                                    if let Some(bounds) = alias.type_param_bounds.get(tp) {
                                        for b in bounds {
                                            if Self::is_const_param_kind_name(b) {
                                                continue;
                                            }
                                            if !self.type_implements(ta, b) {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0505".into(),
                                                    message: format!(
                                                        "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                                        ta_name,
                                                        b,
                                                        tp,
                                                        name
                                                    ),
                                                    span,
                                                    notes: vec![format!(
                                                        "add `impl {} for {} {{ ... }}`",
                                                        b,
                                                        ta_name
                                                    )],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for a in args {
                    self.check_type_bounds(a, span);
                }
            }
            TypeExpr::Tuple(es, _) => {
                for e in es {
                    self.check_type_bounds(e, span);
                }
            }
            TypeExpr::Fn { params, ret, .. } => {
                for p in params {
                    self.check_type_bounds(p, span);
                }
                if let Some(r) = ret {
                    self.check_type_bounds(r, span);
                }
            }
            TypeExpr::Dyn { interface, args, span: ty_span } => {
                if let Some(def_fid) = self.lookup_type_def_file_id(interface) {
                    let eff_span = if ty_span.file_id != 0 || ty_span.start != 0 || ty_span.end != 0 {
                        *ty_span
                    } else {
                        span
                    };
                    self.check_symbol_visible(interface, def_fid, eff_span);
                }
                for a in args {
                    self.check_type_bounds(a, span);
                }
            }
            TypeExpr::Array { elem, .. } => {
                self.check_type_bounds(elem, span);
            }
        }
    }

    fn is_known_type_name(&self, name: &str) -> bool {
        self.records.contains_key(name)
            || self.enums.contains_key(name)
            || self.bitfields.contains_key(name)
            || self.unions.contains_key(name)
            || self.type_aliases.contains_key(name)
            || self.cur_type_params.contains(name)
            || ScalarKind::from_name(name).is_some()
            || SimdKind::from_name(name).is_some()
            || matches!(
                name,
                "Bool"
                    | "Text"
                    | "Bytes"
                    | "BytesSlice"
                    | "Option"
                    | "Result"
                    | "List"
                    | "Range"
                    | "Array"
                    | "Ptr"
                    | "MutPtr"
                    | "CStr"
                    | "CVoid"
                    | "AtomicInt"
                    | "Mutex"
                    | "Channel"
                    | "Weak"
                    | "Future"
                    | "Simd"
            )
    }

    fn check_impl(&mut self, imp: &ImplDecl) {
        let prev_file_id = self.cur_file_id;
        let prev_ssa_counter = self.ssa_counter;
        self.ssa_counter = 0;
        if imp.span.file_id != 0 {
            self.cur_file_id = imp.span.file_id;
        }
        let tname = type_head_name(&imp.target_ty);
        let prev_tp = self.cur_type_params.clone();
        let prev_bounds = self.cur_type_param_bounds.clone();
        for tp in &imp.type_params {
            self.cur_type_params.insert(tp.clone());
        }
        for (k, v) in &imp.type_param_bounds {
            self.cur_type_param_bounds.insert(k.clone(), v.clone());
        }
        self.check_type_bounds(&imp.target_ty, imp.span);
        if let Some(iface_ty) = &imp.interface {
            self.check_type_bounds(iface_ty, imp.span);
        }

        if let Some(iface_ty) = &imp.interface {
            let iname = type_head_name(iface_ty);
            let Some(idecl) = self.interfaces.get(&iname).cloned() else {
                self.diagnostics.push(Diagnostic {
                    code: "E0500".into(),
                    message: format!("unknown interface `{}` in `impl {} for {}`", iname, iname, tname),
                    span: imp.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
                self.cur_type_params = prev_tp;
                self.cur_type_param_bounds = prev_bounds;
                self.cur_file_id = prev_file_id;
        self.ssa_counter = prev_ssa_counter;
                return;
            };

            let provided_map: BTreeMap<String, FnDecl> = imp
                .methods
                .iter()
                .map(|m| (m.name.clone(), m.clone()))
                .collect();
            let bound_assocs: BTreeSet<&str> = imp
                .assoc_bindings
                .iter()
                .map(|(k, _)| k.as_str())
                .collect();
            for req_assoc in &idecl.assoc_types {
                if !bound_assocs.contains(req_assoc.as_str()) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0501".into(),
                        message: format!(
                            "missing associated type `{}` in `impl {} for {}`",
                            req_assoc, iname, tname
                        ),
                        span: imp.span,
                        notes: vec![format!("add `type {} = ...` in `impl {} for {}`", req_assoc, iname, tname)],
                        counterexample: BTreeMap::new(),
                    });
                }
            }

            // 1. Verify all required interface methods are implemented & conform to signature, effects, and Liskov contracts!
            for im in &idecl.methods {
                let expected =
                    iface_method_to_fn_decl_with_assoc(im, &imp.target_ty, &imp.assoc_bindings);
                let Some(impl_m) = provided_map.get(&im.name) else {
                    if im.default_body.is_none() {
                        self.diagnostics.push(Diagnostic {
                            code: "E0501".into(),
                            message: format!(
                                "missing method `{}` in `impl {} for {}`",
                                im.name, iname, tname
                            ),
                            span: imp.span,
                            notes: vec![format!("interface `{}` requires method `{}`", iname, im.name)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    continue;
                };
                let mut concrete_m =
                    subst_fn_with_assoc(impl_m, &imp.target_ty, &imp.assoc_bindings);

                // Signature compatibility: arity, `inout`, parameter types, return type
                if concrete_m.params.len() != expected.params.len() {
                    self.diagnostics.push(Diagnostic {
                        code: "E0502".into(),
                        message: format!(
                            "method `{}` in `impl {} for {}` expects {} parameter(s), found {}",
                            im.name,
                            iname,
                            tname,
                            expected.params.len(),
                            concrete_m.params.len()
                        ),
                        span: impl_m.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                } else {
                    for (ep, ap) in expected.params.iter().zip(concrete_m.params.iter()) {
                        if ep.is_inout != ap.is_inout {
                            self.diagnostics.push(Diagnostic {
                                code: "E0502".into(),
                                message: format!(
                                    "method `{}` in `impl {} for {}`: parameter `{}` `inout` mismatch with interface `{}`",
                                    im.name, iname, tname, ap.name, iname
                                ),
                                span: ap.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        if !self.types_compatible(&ep.ty, &ap.ty) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0502".into(),
                                message: format!(
                                    "method `{}` in `impl {} for {}`: parameter `{}` expects `{}`, found `{}`",
                                    im.name,
                                    iname,
                                    tname,
                                    ap.name,
                                    ep.ty.display_name(),
                                    ap.ty.display_name()
                                ),
                                span: ap.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
                match (&expected.ret_ty, &concrete_m.ret_ty) {
                    (Some(ert), Some(art)) if !self.types_compatible(ert, art) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0502".into(),
                            message: format!(
                                "method `{}` in `impl {} for {}`: return type expects `{}`, found `{}`",
                                im.name,
                                iname,
                                tname,
                                ert.display_name(),
                                art.display_name()
                            ),
                            span: impl_m.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    (Some(ert), None) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0502".into(),
                            message: format!(
                                "method `{}` in `impl {} for {}` must return `{}`",
                                im.name,
                                iname,
                                tname,
                                ert.display_name()
                            ),
                            span: impl_m.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    _ => {}
                }

                // Effect discipline: interface `pure` / `@mem.no_heap` / `async` MUST be honored!
                if expected.is_pure && !concrete_m.is_pure {
                    self.diagnostics.push(Diagnostic {
                        code: "E0503".into(),
                        message: format!(
                            "effect mismatch in `impl {} for {}`: interface method `{}` requires `pure`",
                            iname, tname, im.name
                        ),
                        span: impl_m.span,
                        notes: vec!["mark the implementation `pure fn`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                let iface_no_heap = expected.attrs.iter().any(|a| a.name == "mem.no_heap");
                let impl_no_heap = concrete_m.attrs.iter().any(|a| a.name == "mem.no_heap");
                if iface_no_heap && !impl_no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0503".into(),
                        message: format!(
                            "effect mismatch in `impl {} for {}`: interface method `{}` requires `@mem.no_heap`",
                            iname, tname, im.name
                        ),
                        span: impl_m.span,
                        notes: vec!["annotate the implementation with `@mem.no_heap`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                if expected.is_async != concrete_m.is_async {
                    self.diagnostics.push(Diagnostic {
                        code: "E0503".into(),
                        message: format!(
                            "effect mismatch in `impl {} for {}`: `async` modifier of `{}` does not match interface `{}`",
                            iname, tname, im.name, iname
                        ),
                        span: impl_m.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }

                // Liskov behavioural subtyping: merge interface `requires` (available to impl)
                // and interface `ensures` (MUST be proved by impl body via L0/L1 Z3!)
                for req in &expected.requires {
                    concrete_m.requires.push(req.clone());
                }
                for ens in &expected.ensures {
                    concrete_m.ensures.push(ens.clone());
                }
                concrete_m.name = format!("{}::{}::{}", tname, iname, im.name);
                let diag_before = self.diagnostics.len();
                self.check_fn(&concrete_m);
                if self.diagnostics.len() == diag_before {
                    self.proofs.push(ProofRecord {
                        obligation: format!("impl `{}` for `{}` satisfies `{}` contract", iname, tname, im.name),
                        tier: ProofTier::L0Fast,
                        span: impl_m.span,
                    });
                }
            }
        } else {
            // Inherent `impl Target { ... }`
            for m in &imp.methods {
                let mut concrete_m = subst_fn_self(m, &imp.target_ty);
                concrete_m.name = format!("{}::{}", tname, m.name);
                self.check_fn(&concrete_m);
            }
        }

        self.cur_type_params = prev_tp;
        self.cur_type_param_bounds = prev_bounds;
        self.cur_file_id = prev_file_id;
        self.ssa_counter = prev_ssa_counter;
    }

    fn resolve_base_type(&self, ty: &TypeExpr) -> TypeExpr {
        if let TypeExpr::Named { name, args, version, span } = ty {
            if args.is_empty() {
                if let Some((head, assoc)) = name.split_once('.') {
                    if let Some((impl_tps, resolved)) =
                        self.type_assoc_types.get(&(head.to_string(), assoc.to_string()))
                    {
                        if impl_tps.is_empty() {
                            return self.resolve_base_type(resolved);
                        }
                    }
                }
            }
            if let Some(alias) = self.type_aliases.get(name) {
                let instantiated = instantiate_alias_base(alias, args);
                return self.resolve_base_type(&instantiated);
            }
            if let Some(rec) = self.records.get(name) {
                if !rec.type_params.is_empty()
                    && (args.len() < rec.type_params.len()
                        || args.iter().any(|a| a.as_named_arg().is_some()))
                {
                    let (bindings, _) = resolve_type_args(
                        &rec.type_params,
                        &rec.type_param_defaults,
                        None,
                        args,
                    );
                    let filled: Vec<TypeExpr> = rec
                        .type_params
                        .iter()
                        .map(|tp| {
                            bindings
                                .get(tp)
                                .map(|t| self.resolve_base_type(t))
                                .unwrap_or_else(|| named_ty("Any"))
                        })
                        .collect();
                    return TypeExpr::Named {
                        name: name.clone(),
                        version: version.clone(),
                        args: filled,
                        span: *span,
                    };
                }
            }
            if let Some(en) = self.enums.get(name) {
                if !en.type_params.is_empty()
                    && (args.len() < en.type_params.len()
                        || args.iter().any(|a| a.as_named_arg().is_some()))
                {
                    let (bindings, _) = resolve_type_args(
                        &en.type_params,
                        &en.type_param_defaults,
                        None,
                        args,
                    );
                    let filled: Vec<TypeExpr> = en
                        .type_params
                        .iter()
                        .map(|tp| {
                            bindings
                                .get(tp)
                                .map(|t| self.resolve_base_type(t))
                                .unwrap_or_else(|| named_ty("Any"))
                        })
                        .collect();
                    return TypeExpr::Named {
                        name: name.clone(),
                        version: version.clone(),
                        args: filled,
                        span: *span,
                    };
                }
            }
        }
        ty.clone()
    }

    // Raw kernels currently share a 32-bit floating-point shader ABI across all exporters.
    fn kernel_type_uses_scalar(&self, ty: &TypeExpr, kind: ScalarKind, records: &mut BTreeSet<String>) -> bool {
        match self.resolve_base_type(ty) {
            TypeExpr::Named { name, args, .. } => {
                if ScalarKind::from_name(&name) == Some(kind) {
                    return true;
                }
                if let Some(record) = self.records.get(&name) {
                    if !records.insert(name.clone()) {
                        return args.iter().any(|arg| self.kernel_type_uses_scalar(arg, kind, records));
                    }
                    let (bindings, _) = resolve_type_args(
                        &record.type_params, &record.type_param_defaults, None, &args,
                    );
                    let contains = record.fields.iter().any(|field| {
                        self.kernel_type_uses_scalar(&instantiate_type_expr(&field.ty, &bindings), kind, records)
                    });
                    records.remove(&name);
                    contains
                } else {
                    args.iter().any(|arg| self.kernel_type_uses_scalar(arg, kind, records))
                }
            }
            TypeExpr::Array { elem, .. } => self.kernel_type_uses_scalar(&elem, kind, records),
            TypeExpr::Tuple(parts, _) | TypeExpr::Dyn { args: parts, .. } =>
                parts.iter().any(|part| self.kernel_type_uses_scalar(part, kind, records)),
            TypeExpr::Fn { params, ret, .. } =>
                params.iter().any(|p| self.kernel_type_uses_scalar(p, kind, records)) ||
                    ret.as_ref().is_some_and(|r| self.kernel_type_uses_scalar(r, kind, records)),
        }
    }

    fn check_kernel_precision(&mut self, kernel: &FnDecl, ty: &TypeExpr, span: Span) {
        if self.kernel_type_uses_scalar(ty, ScalarKind::BF16, &mut BTreeSet::new()) {
            self.bf16_shader_items.insert(kernel.name.clone());
        }
        if self.kernel_type_uses_scalar(ty, ScalarKind::F64, &mut BTreeSet::new()) {
            self.diagnostics.push(Diagnostic {
                code: "E0844".into(),
                message: format!("portable @gpu.kernel cannot preserve Float64 precision in `{}`", ty.display_name()),
                notes: vec!["use Float32 operands for a single-precision kernel, or perform the Float64 operation on the host".into()],
                span,
                counterexample: BTreeMap::new(),
            });
        }
    }

    fn scalar_kind_of_name(&self, name: &str) -> Option<ScalarKind> {
        if let Some(sk) = ScalarKind::from_name(name) {
            return Some(sk);
        }
        if let Some(alias) = self.type_aliases.get(name) {
            if let TypeExpr::Named { name: base, .. } = self.resolve_base_type(&alias.base) {
                return ScalarKind::from_name(&base);
            }
        }
        None
    }

    fn scalar_kind_of_ty(&self, ty: &TypeExpr) -> Option<ScalarKind> {
        match self.resolve_base_type(ty) {
            TypeExpr::Named { ref name, .. } => ScalarKind::from_name(name),
            _ => None,
        }
    }

    fn is_int_type_name(&self, name: &str) -> bool {
        self.scalar_kind_of_name(name).is_some_and(|k| k.is_int())
    }

    fn is_float_type_name(&self, name: &str) -> bool {
        self.scalar_kind_of_name(name).is_some_and(|k| k.is_float())
    }

    fn is_float_ty(&self, ty: &TypeExpr) -> bool {
        matches!(
            self.resolve_base_type(ty),
            TypeExpr::Named { ref name, .. } if self.is_float_type_name(name)
        )
    }

    fn is_int_ty(&self, ty: &TypeExpr) -> bool {
        matches!(
            self.resolve_base_type(ty),
            TypeExpr::Named { ref name, .. } if self.is_int_type_name(name)
        )
    }

    fn is_bool_ty(&self, ty: &TypeExpr) -> bool {
        matches!(
            self.resolve_base_type(ty),
            TypeExpr::Named { ref name, args, .. } if name == "Bool" && args.is_empty()
        )
    }

    fn float_sort_of_ty(&self, ty: &TypeExpr) -> Option<crate::smt::SmtSort> {
        match self.scalar_kind_of_ty(ty) {
            Some(ScalarKind::F32) => Some(crate::smt::SmtSort::Float32),
            Some(k) if k.is_float() => Some(crate::smt::SmtSort::Float64),
            _ => None,
        }
    }

    fn declare_query_vars(&self, q: &mut SmtQuery, smt_int_vars: &BTreeSet<String>) {
        for v in smt_int_vars {
            if v == "_"
                || self.cur_float_sorts.contains_key(v)
                || self.cur_bool_vars.contains(v)
            {
                continue;
            }
            q.declare_int(v.clone());
        }
        for (fv, &sort) in &self.cur_float_sorts {
            if fv == "_" {
                continue;
            }
            match sort {
                crate::smt::SmtSort::Float32 => q.declare_f32(fv.clone()),
                crate::smt::SmtSort::Float64 => q.declare_f64(fv.clone()),
                _ => q.declare_real(fv.clone()),
            }
        }
        for bv in &self.cur_bool_vars {
            if bv == "_" {
                continue;
            }
            q.declare_bool(bv.clone());
        }
    }

    fn make_bind_eq(lhs: String, rhs: Expr, span: Span) -> Expr {
        Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident("__smt_bind_eq".into()),
                    span,
                }),
                args: vec![
                    CallArg {
                        name: None,
                        value: Expr {
                            kind: ExprKind::Ident(lhs),
                            span,
                        },
                    },
                    CallArg {
                        name: None,
                        value: rhs,
                    },
                ],
            },
            span,
        }
    }

    fn collect_bounded_floats_for_expr(
        &self,
        expr: &Expr,
        env: &L0Env,
    ) -> Option<BTreeMap<String, (f64, f64, crate::smt::SmtSort)>> {
        let mut needed = BTreeSet::new();
        collect_expr_float_refs(expr, &mut needed);
        let mut bounds = BTreeMap::new();
        for name in needed {
            let Some(&sort) = self.cur_float_sorts.get(&name) else {
                continue;
            };
            let Some((lo, hi)) = env.floats.get(&name).copied() else {
                return None;
            };
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return None;
            }
            bounds.insert(name, (lo, hi, sort));
        }
        if bounds.is_empty() {
            None
        } else {
            Some(bounds)
        }
    }

    fn expr_smt_encodable(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Ident(_) => true,
            ExprKind::Old(inner) => self.expr_smt_encodable(inner),
            ExprKind::Field { target, .. } => matches!(&target.kind, ExprKind::Ident(_)),
            ExprKind::Index { target, index } => {
                matches!(&target.kind, ExprKind::Ident(_)) && self.expr_smt_encodable(index)
            }
            ExprKind::Quantifier { lo, hi, body, .. } => {
                self.expr_smt_encodable(lo)
                    && self.expr_smt_encodable(hi)
                    && self.expr_smt_encodable(body)
            }
            ExprKind::Unary { expr: inner, .. } => self.expr_smt_encodable(inner),
            ExprKind::Binary { op, left, right } => {
                !matches!(op, BinOp::Concat)
                    && self.expr_smt_encodable(left)
                    && self.expr_smt_encodable(right)
            }
            ExprKind::Call { callee, args } => {
                let ExprKind::Ident(fname) = &callee.kind else {
                    return false;
                };
                if fname == "len" && args.len() == 1 && matches!(&args[0].value.kind, ExprKind::Ident(_)) {
                    return true;
                }
                (self.smt_pure_fns.contains_key(fname) || self.smt_pure_overloads.contains_key(fname))
                    && args.iter().all(|a| self.expr_smt_encodable(&a.value))
            }
            _ => false,
        }
    }

    fn types_compatible(&self, expected: &TypeExpr, actual: &TypeExpr) -> bool {
        let exp = self.resolve_base_type(expected);
        let act = self.resolve_base_type(actual);
        match (&exp, &act) {
            (TypeExpr::Named { name: en, .. }, _) if en == "Any" => true,
            (_, TypeExpr::Named { name: an, .. }) if an == "Any" => true,
            (TypeExpr::Named { name: en, .. }, _) if en == "AnyInt" => self.is_int_ty(&act),
            (TypeExpr::Dyn { interface: ei, .. }, TypeExpr::Dyn { interface: ai, .. }) => ei == ai,
            (TypeExpr::Dyn { interface: ei, .. }, _) => self.type_implements(actual, ei),
            (
                TypeExpr::Array { elem: ee, len: el, .. },
                TypeExpr::Array { elem: ae, len: al, .. },
            ) => el == al && self.types_compatible(ee, ae),
            (
                TypeExpr::Named { name: en, args: ea, .. },
                TypeExpr::Named { name: an, args: aa, .. },
            ) => {
                if self.cur_type_params.contains(en) || self.cur_type_params.contains(an) {
                    return true;
                }
                if let (Some(ek), Some(ak)) = (self.scalar_kind_of_name(en), self.scalar_kind_of_name(an)) {
                    return ek == ak;
                }
                if let (Some(es), Some(as_)) = (SimdKind::from_type_expr(&exp), SimdKind::from_type_expr(&act)) {
                    return es == as_;
                }
                // C pointer interop: `MutPtr[T]` coerces to `Ptr[T]`; `CStr` <-> `Ptr[UInt8]`; `CVoid` ptr wildcard
                if en == "CStr" && (an == "Ptr" || an == "MutPtr") {
                    return true;
                }
                if (en == "Ptr" || en == "MutPtr") && an == "CStr" {
                    return true;
                }
                if en == "Ptr" && an == "MutPtr" {
                    if ea.is_empty() || aa.is_empty() {
                        return true;
                    }
                    if ea[0].display_name() == "CVoid" || aa[0].display_name() == "CVoid" {
                        return true;
                    }
                    return self.types_compatible(&ea[0], &aa[0]);
                }
                if (en == "Ptr" || en == "MutPtr") && en == an {
                    if ea.is_empty() || aa.is_empty() {
                        return true;
                    }
                    if ea[0].display_name() == "CVoid" || aa[0].display_name() == "CVoid" {
                        return true;
                    }
                    return self.types_compatible(&ea[0], &aa[0]);
                }
                if en != an {
                    return false;
                }
                if ea.is_empty() || aa.is_empty() {
                    return true;
                }
                if ea.len() != aa.len() {
                    return false;
                }
                ea.iter()
                    .zip(aa.iter())
                    .all(|(x, y)| self.types_compatible(x, y))
            }
            (TypeExpr::Tuple(es, _), TypeExpr::Tuple(as_, _)) => {
                es.len() == as_.len()
                    && es
                        .iter()
                        .zip(as_.iter())
                        .all(|(x, y)| self.types_compatible(x, y))
            }
            (
                TypeExpr::Fn { params: ep, ret: er, .. },
                TypeExpr::Fn { params: ap, ret: ar, .. },
            ) => {
                ep.len() == ap.len()
                    && ep
                        .iter()
                        .zip(ap.iter())
                        .all(|(x, y)| self.types_compatible(x, y))
                    && match (er, ar) {
                        (None, _) => true,
                        (Some(e), Some(a)) => self.types_compatible(e, a),
                        (Some(e), None) => e.display_name() == "Any",
                    }
            }
            _ => false,
        }
    }

    fn infer_expr_type(
        &self,
        expr: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        self.infer_expr_type_expected(expr, None, var_types)
    }

    fn infer_expr_type_expected(
        &self,
        expr: &Expr,
        expected: Option<&TypeExpr>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => {
                if let Some(exp) = expected {
                    if self.scalar_kind_of_ty(exp).is_some_and(|k| k.is_int()) {
                        return exp.clone();
                    }
                }
                named_ty("Int")
            }
            ExprKind::Float(_) => {
                if let Some(exp) = expected {
                    if self.scalar_kind_of_ty(exp).is_some_and(|k| k.is_float()) {
                        return exp.clone();
                    }
                }
                named_ty("Float")
            }
            ExprKind::Bool(_) | ExprKind::Quantifier { .. } => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return generic_ty("Option", vec![named_ty("Any")]);
                }
                if let Some(ty) = var_types.get(s) {
                    return ty.clone();
                }
                if let Some((c, _, _)) = self.consts.get(s) {
                    return c.ty.clone();
                }
                if let Some(vi) = self.enum_variants.get(s) {
                    if let Some(ed) = self.enums.get(&vi.enum_name) {
                        if !ed.type_params.is_empty() {
                            return generic_ty(
                                &vi.enum_name,
                                vec![named_ty("Any"); ed.type_params.len()],
                            );
                        }
                    }
                    return named_ty(&vi.enum_name);
                }
                named_ty("Any")
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(rec) = self.records.get(name) {
                    if !rec.type_params.is_empty() {
                        let mut subst = BTreeMap::new();
                        if let Some(exp) = expected {
                            if let TypeExpr::Named { name: en, args: ea, .. } = self.resolve_base_type(exp) {
                                if en == *name {
                                    let (eb, _) = resolve_type_args(
                                        &rec.type_params,
                                        &rec.type_param_defaults,
                                        None,
                                        &ea,
                                    );
                                    for (k, v) in eb {
                                        if v.display_name() != "Any" {
                                            subst.insert(k, v);
                                        }
                                    }
                                }
                            }
                        }
                        for (fname, fval) in fields {
                            if let Some(fd) = rec.fields.iter().find(|f| f.name == *fname) {
                                let aty = self.infer_expr_type(fval, var_types);
                                self.unify_type_pattern(&fd.ty, &aty, &rec.type_params, &mut subst);
                            }
                        }
                        let targs: Vec<TypeExpr> = rec
                            .type_params
                            .iter()
                            .map(|tp| {
                                subst
                                    .get(tp)
                                    .cloned()
                                    .or_else(|| rec.type_param_defaults.get(tp).cloned())
                                    .unwrap_or_else(|| named_ty("Any"))
                            })
                            .collect();
                        return generic_ty(name, targs);
                    }
                }
                named_ty(name)
            }
            ExprKind::List(elems) => {
                if let Some(TypeExpr::Array { elem, len, .. }) =
                    expected.map(|t| self.resolve_base_type(t))
                {
                    if elems.len() == len {
                        return TypeExpr::Array {
                            elem,
                            len,
                            span: expr.span,
                        };
                    }
                }
                if let Some(first) = elems.first() {
                    generic_ty("List", vec![self.infer_expr_type(first, var_types)])
                } else {
                    generic_ty("List", vec![named_ty("Any")])
                }
            }
            ExprKind::ArrayRepeat { value, len } => {
                let exp_elem = match expected.map(|t| self.resolve_base_type(t)) {
                    Some(TypeExpr::Array { elem, .. }) => Some(*elem),
                    _ => None,
                };
                let ety = self.infer_expr_type_expected(value, exp_elem.as_ref(), var_types);
                TypeExpr::Array {
                    elem: Box::new(ety),
                    len: *len,
                    span: expr.span,
                }
            }
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::TryCast { ty, .. } => generic_ty("Result", vec![ty.clone(), named_ty("Text")]),
            ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                if let Some(t) = &b.tail {
                    self.infer_expr_type_expected(t, expected, var_types)
                } else {
                    named_ty("Any")
                }
            }
            ExprKind::ComptimeIf { then_block, else_branch, .. } => {
                if let Some(exp) = expected {
                    return exp.clone();
                }
                if let Some(t) = &then_block.tail {
                    let tt = self.infer_expr_type_expected(t, expected, var_types);
                    if tt.display_name() != "Any" {
                        return tt;
                    }
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_expected(eb, expected, var_types);
                }
                named_ty("Any")
            }
            ExprKind::ComptimeFor { .. } | ExprKind::MacroCall { .. } => {
                expected.cloned().unwrap_or_else(|| named_ty("Any"))
            }
            ExprKind::Tuple(elems) => TypeExpr::Tuple(
                elems.iter().map(|e| self.infer_expr_type(e, var_types)).collect(),
                expr.span,
            ),
            ExprKind::TupleIndex { target, index } => {
                let t = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                if let TypeExpr::Tuple(elems, _) = t {
                    if let Some(et) = elems.get(*index) {
                        return et.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Range { .. } => generic_ty("Range", vec![named_ty("Int")]),
            ExprKind::Try(inner) => {
                let inner_ty = self.resolve_base_type(&self.infer_expr_type(inner, var_types));
                if let TypeExpr::Named { name, args, .. } = inner_ty {
                    if (name == "Result" || name == "Option") && !args.is_empty() {
                        return args[0].clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Lambda { params, ret_ty, body } => {
                let (exp_params, exp_ret): (Vec<TypeExpr>, Option<TypeExpr>) = match expected
                    .map(|t| self.resolve_base_type(t))
                {
                    Some(TypeExpr::Fn { params: ep, ret: er, .. }) => {
                        (ep, er.map(|r| *r))
                    }
                    _ => (Vec::new(), None),
                };
                let mut lam_vars = var_types.clone();
                let mut resolved_params = Vec::with_capacity(params.len());
                for (i, p) in params.iter().enumerate() {
                    let pty = p
                        .ty
                        .clone()
                        .or_else(|| exp_params.get(i).cloned())
                        .unwrap_or_else(|| named_ty("Any"));
                    if p.name != "_" {
                        lam_vars.insert(p.name.clone(), pty.clone());
                    }
                    resolved_params.push(pty);
                }
                let inferred_ret = if let Some(rt) = ret_ty {
                    Some(Box::new(rt.clone()))
                } else if matches!(&body.kind, ExprKind::Block(b) if b.tail.is_none()) {
                    None
                } else {
                    Some(Box::new(self.infer_expr_type_expected(
                        body,
                        exp_ret.as_ref(),
                        &lam_vars,
                    )))
                };
                TypeExpr::Fn {
                    params: resolved_params,
                    ret: inferred_ret,
                    span: expr.span,
                }
            }
            ExprKind::Unary { op, expr: inner } => match op {
                UnOp::Neg | UnOp::BitNot => {
                    let it = self.infer_expr_type_expected(inner, expected, var_types);
                    if matches!(op, UnOp::Neg) {
                        if let Some(m) = self.resolve_op_method(&it, "neg") {
                            return m.ret_ty.unwrap_or(it);
                        }
                    }
                    if self.scalar_kind_of_ty(&it).is_some() {
                        it
                    } else if matches!(op, UnOp::Neg) && self.is_float_ty(&it) {
                        named_ty("Float")
                    } else {
                        named_ty("Int")
                    }
                }
                UnOp::Not => named_ty("Bool"),
            },
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Concat => named_ty("Text"),
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::MatMul
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr => {
                    let lt = self.infer_expr_type_expected(left, expected, var_types);
                    let op_method = match op {
                        BinOp::Add => Some("add"),
                        BinOp::Sub => Some("sub"),
                        BinOp::Mul => Some("mul"),
                        BinOp::Div => Some("div"),
                        BinOp::MatMul => Some("matmul"),
                        _ => None,
                    };
                    if let Some(mname) = op_method {
                        if let Some(m) = self.resolve_op_method(&lt, mname) {
                            return m.ret_ty.unwrap_or(lt);
                        }
                    }
                    if matches!(op, BinOp::MatMul) {
                        return named_ty("Any");
                    }
                    let rt = self.infer_expr_type_expected(right, Some(&lt), var_types);
                    if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_))
                        && self.scalar_kind_of_ty(&rt).is_some()
                    {
                        rt
                    } else if self.scalar_kind_of_ty(&lt).is_some() {
                        lt
                    } else if self.scalar_kind_of_ty(&rt).is_some() {
                        rt
                    } else {
                        named_ty("Int")
                    }
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or | BinOp::Implies => named_ty("Bool"),
            },
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some(vi) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                        if let Some(ed) = self.enums.get(&vi.enum_name) {
                            if !ed.type_params.is_empty() {
                                return generic_ty(
                                    &vi.enum_name,
                                    vec![named_ty("Any"); ed.type_params.len()],
                                );
                            }
                        }
                        return named_ty(&vi.enum_name);
                    }
                }
                let t = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                if let TypeExpr::Named { name: rname, args: rargs, .. } = t {
                    if let Some(rec) = self.records.get(&rname) {
                        if let Some(f) = rec.fields.iter().find(|f| f.name == *field) {
                            if !rec.type_params.is_empty() && !rargs.is_empty() {
                                let mut fsubst = BTreeMap::new();
                                for (tp, ra) in rec.type_params.iter().zip(rargs.iter()) {
                                    fsubst.insert(tp.clone(), ra.clone());
                                }
                                return subst_type_expr(&f.ty, &fsubst);
                            }
                            return f.ty.clone();
                        }
                    }
                    if let Some(bf) = self.bitfields.get(&rname) {
                        if bf.fields.iter().any(|f| f.name == *field) {
                            return bf.backing_ty.clone();
                        }
                    }
                    if let Some(u) = self.unions.get(&rname) {
                        if let Some(f) = u.fields.iter().find(|f| f.name == *field) {
                            return f.ty.clone();
                        }
                    }
                }
                named_ty("Any")
            }
            ExprKind::Index { target, .. } => {
                let raw_t = self.infer_expr_type(target, var_types);
                let t = self.resolve_base_type(&raw_t);
                match t {
                    TypeExpr::Array { elem, .. } => *elem,
                    TypeExpr::Named { name, args, .. } if name == "List" && !args.is_empty() => {
                        args[0].clone()
                    }
                    _ => self
                        .resolve_op_method(&raw_t, "index")
                        .and_then(|m| m.ret_ty)
                        .unwrap_or_else(|| named_ty("Any")),
                }
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field }
                    if field == "parse"
                        && matches!(&target.kind, ExprKind::Ident(rname) if self.records.contains_key(rname) && self.resolve_assoc_method_sig(rname, "parse").is_none()) =>
                {
                    if let ExprKind::Ident(rname) = &target.kind {
                        return generic_ty("Result", vec![named_ty(rname), named_ty("Int")]);
                    }
                    named_ty("Any")
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::GenericInst { expr: inner, type_args } = &target.kind {
                        if let ExprKind::Ident(tname) = &inner.kind {
                            if !var_types.contains_key(tname) && self.is_known_type_name(tname) {
                                let cands: Vec<FnDecl> = self
                                    .resolve_assoc_method_candidates(tname, field)
                                    .into_iter()
                                    .map(|m| self.instantiate_container_method(&m, tname, type_args))
                                    .collect();
                                if let Some(m) = (!cands.is_empty()).then(|| {
                                    self.select_overload(&format!("{}.{}", tname, field), &cands, false, &[], args, var_types, Span::default())
                                        .ok()
                                        .unwrap_or_else(|| cands[0].clone())
                                }) {
                                    let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                                    return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                                }
                            }
                        }
                    }
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vi) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                            return self.infer_variant_ctor_type(vi, args, var_types);
                        }
                        if !var_types.contains_key(ename) && self.is_known_type_name(ename) {
                            if field == "from_raw" && self.bitfields.contains_key(ename) {
                                return named_ty(ename);
                            }
                            if let Some(m) = self.resolve_assoc_method_overload_best(ename, field, &[], args, var_types) {
                                let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                                return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    let recv_ty = self.infer_expr_type(target, var_types);
                    if field == "raw" {
                        if let TypeExpr::Named { name: bn, .. } = self.resolve_base_type(&recv_ty) {
                            if let Some(bf) = self.bitfields.get(&bn) {
                                return bf.backing_ty.clone();
                            }
                        }
                    }
                    if let Some(m) = self.resolve_method_overload_best(&recv_ty, field, &[], args, var_types) {
                        let inst = self.instantiate_method_from_args(&m, true, args, var_types);
                        return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                    }
                    // Callable field on a record (e.g. `obj.callback(x)` or callable record field `self.head(x)`)
                    let raw_fty = self.infer_expr_type(callee, var_types);
                    let fty = self.resolve_base_type(&raw_fty);
                    if let TypeExpr::Fn { ret, .. } = fty {
                        return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                    }
                    if let Some(cm) = self.resolve_method_overload_best(&raw_fty, "call", &[], args, var_types) {
                        let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                        return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                    }
                    named_ty("Any")
                }
                ExprKind::GenericInst { expr: inner, type_args } => {
                    if let ExprKind::Ident(fname) = &inner.kind {
                        if fname == "size_of" || fname == "align_of" {
                            return named_ty("USize");
                        }
                        if fname == "null_ptr" {
                            return generic_ty(
                                "MutPtr",
                                vec![type_args.first().cloned().unwrap_or_else(|| named_ty("CVoid"))],
                            );
                        }
                        if fname == "chan_new" || fname == "chan_bounded" {
                            return generic_ty(
                                "Channel",
                                vec![type_args.first().cloned().unwrap_or_else(|| named_ty("Any"))],
                            );
                        }
                        if fname == "refine_cast" && args.len() == 1 {
                            if let Some(cached) = self.refine_cast_types.get(&expr.span.start) {
                                return cached.clone();
                            }
                            let dst_ty = type_args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                            let src_ty = self.infer_expr_type(&args[0].value, var_types);
                            return match self.eval_type_subsumption(&src_ty, &dst_ty) {
                                CastVerdict::Infallible => dst_ty,
                                CastVerdict::Fallible | CastVerdict::Disjoint(_) => {
                                    generic_ty("Result", vec![dst_ty, named_ty("Text")])
                                }
                            };
                        }
                        if let Some(fdecl) = self.resolve_fn_overload_best(fname, type_args, args, var_types, inner.span) {
                            if let Some(rt) = &fdecl.ret_ty {
                                let mut subst = BTreeMap::new();
                                for (tp, ta) in fdecl.type_params.iter().zip(type_args.iter()) {
                                    subst.insert(tp.clone(), ta.clone());
                                }
                                return subst_type_expr(rt, &subst);
                            }
                        } else if !var_types.contains_key(fname) && self.is_known_type_name(fname) {
                            let cands: Vec<FnDecl> = self
                                .resolve_assoc_method_candidates(fname, "new")
                                .into_iter()
                                .map(|m| self.instantiate_container_method(&m, fname, type_args))
                                .collect();
                            if !cands.is_empty() {
                                let m = self
                                    .select_overload(&format!("{}.new", fname), &cands, false, &[], args, var_types, Span::default())
                                    .ok()
                                    .unwrap_or_else(|| cands[0].clone());
                                let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                                return inst.ret_ty.unwrap_or_else(|| generic_ty(fname, type_args.clone()));
                            }
                        }
                    } else if let ExprKind::Field { target, field } = &inner.kind {
                        if let ExprKind::Ident(tname) = &target.kind {
                            if !var_types.contains_key(tname) {
                                if let Some(m) = self.resolve_assoc_method_overload_best(tname, field, type_args, args, var_types) {
                                    let mut subst = BTreeMap::new();
                                    for (tp, ta) in m.type_params.iter().zip(type_args.iter()) {
                                        subst.insert(tp.clone(), ta.clone());
                                    }
                                    let mut pre = m.clone();
                                    for p in &mut pre.params {
                                        p.ty = subst_type_expr(&p.ty, &subst);
                                    }
                                    if let Some(rt) = &pre.ret_ty {
                                        pre.ret_ty = Some(subst_type_expr(rt, &subst));
                                    }
                                    pre.type_params.retain(|tp| !subst.contains_key(tp));
                                    let inst = self.instantiate_assoc_method_from_args(&pre, args, var_types);
                                    return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                                }
                            }
                        }
                        let recv_ty = self.infer_expr_type(target, var_types);
                        if let Some(m) = self.resolve_method_overload_best(&recv_ty, field, type_args, args, var_types) {
                            let mut subst = BTreeMap::new();
                            for (tp, ta) in m.type_params.iter().zip(type_args.iter()) {
                                subst.insert(tp.clone(), ta.clone());
                            }
                            let mut pre = m.clone();
                            for p in &mut pre.params {
                                p.ty = subst_type_expr(&p.ty, &subst);
                            }
                            if let Some(rt) = &pre.ret_ty {
                                pre.ret_ty = Some(subst_type_expr(rt, &subst));
                            }
                            pre.type_params.retain(|tp| !subst.contains_key(tp));
                            let inst = self.instantiate_method_from_args(&pre, true, args, var_types);
                            return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                        }
                    }
                    named_ty("Any")
                }
                ExprKind::Ident(fname) => {
                    if let Some(vty) = var_types.get(fname) {
                        if let TypeExpr::Fn { ret, .. } = self.resolve_base_type(vty) {
                            return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                        }
                        if let Some(cm) = self.resolve_method_overload_best(vty, "call", &[], args, var_types) {
                            let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                            return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                        }
                    }
                    if (fname == "ptr_of" || fname == "mut_ptr_of") && args.len() == 1 {
                        let raw_inner = self.infer_expr_type(&args[0].value, var_types);
                        let inner = match self.resolve_base_type(&raw_inner) {
                            TypeExpr::Array { elem, .. } => *elem,
                            _ => raw_inner,
                        };
                        let pname = if fname == "mut_ptr_of" { "MutPtr" } else { "Ptr" };
                        return generic_ty(pname, vec![inner]);
                    }
                    if matches!(
                        fname.as_str(),
                        "wrapping_add"
                            | "wrapping_sub"
                            | "wrapping_mul"
                            | "saturating_add"
                            | "saturating_sub"
                    ) && !args.is_empty()
                    {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if fname == "ptr_add" && args.len() == 2 {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if (fname == "ptr_read" || fname == "volatile_read") && args.len() == 1 {
                        let pt = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: pa, .. } = pt {
                            if (name == "Ptr" || name == "MutPtr") && !pa.is_empty() {
                                return pa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if fname == "mutex_new" && args.len() == 1 {
                        return generic_ty("Mutex", vec![self.infer_expr_type(&args[0].value, var_types)]);
                    }
                    if fname == "weak_new" && args.len() == 1 {
                        return generic_ty("Weak", vec![self.infer_expr_type(&args[0].value, var_types)]);
                    }
                    if fname == "weak_upgrade" && args.len() == 1 {
                        let wt = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: wa, .. } = wt {
                            if name == "Weak" && !wa.is_empty() {
                                return generic_ty("Option", vec![wa[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if fname == "weak_is_alive" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if fname == "async_task" && args.len() == 1 {
                        return generic_ty("Future", vec![self.infer_expr_type(&args[0].value, var_types)]);
                    }
                    if fname == "future_poll" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if fname == "future_wait_hint" && args.len() == 1 {
                        return named_ty("Int");
                    }
                    if fname == "future_result" && args.len() == 1 {
                        let ft = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: fa, .. } = ft {
                            if name == "Future" && !fa.is_empty() {
                                return fa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if fname == "mutex_get" && args.len() == 1 {
                        let mt = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: ma, .. } = mt {
                            if name == "Mutex" && !ma.is_empty() {
                                return ma[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if (fname == "chan_recv" || fname == "chan_try_recv") && args.len() == 1 {
                        let ct = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: ca, .. } = ct {
                            if name == "Channel" && !ca.is_empty() {
                                return generic_ty("Option", vec![ca[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if let Some(ef) = self.extern_fns.get(fname) {
                        return ef.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                    }
                    if fname == "Ok" && args.len() == 1 && !self.all_fns.contains_key(fname) {
                        return generic_ty(
                            "Result",
                            vec![self.infer_expr_type(&args[0].value, var_types), named_ty("Any")],
                        );
                    }
                    if fname == "Err" && args.len() == 1 && !self.all_fns.contains_key(fname) {
                        return generic_ty(
                            "Result",
                            vec![named_ty("Any"), self.infer_expr_type(&args[0].value, var_types)],
                        );
                    }
                    if fname == "Some" && args.len() == 1 && !self.all_fns.contains_key(fname) {
                        return generic_ty(
                            "Option",
                            vec![self.infer_expr_type(&args[0].value, var_types)],
                        );
                    }
                    if fname == "push" && args.len() == 2 {
                        let lt = self.infer_expr_type(&args[0].value, var_types);
                        if matches!(&lt, TypeExpr::Named { name, args: la, .. } if name == "List" && la.first().is_some_and(|x| x.display_name() != "Any")) {
                            return lt;
                        }
                        return generic_ty("List", vec![self.infer_expr_type(&args[1].value, var_types)]);
                    }
                    if fname == "list_filled" && args.len() == 2 {
                        return generic_ty("List", vec![self.infer_expr_type(&args[1].value, var_types)]);
                    }
                    if fname == "list_pop_shrink" && args.len() == 1 {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if fname == "block_on" && args.len() == 1 {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if let Some(fdecl) = self.resolve_fn_overload_best(fname, &[], args, var_types, callee.span) {
                        let inst = self.instantiate_method_from_args(&fdecl, false, args, var_types);
                        return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                    }
                    if let Some(vi) = self.enum_variants.get(fname) {
                        return self.infer_variant_ctor_type(vi, args, var_types);
                    }
                    if let Some(b) = lookup_builtin(fname) {
                        return if b.ret_type == "List[Any]" {
                            generic_ty("List", vec![named_ty("Any")])
                        } else if b.ret_type == "List[Int]" {
                            generic_ty("List", vec![named_ty("Int")])
                        } else if b.ret_type == "List[Text]" {
                            generic_ty("List", vec![named_ty("Text")])
                        } else if b.ret_type == "List[Float32]" {
                            generic_ty("List", vec![named_ty("Float32")])
                        } else if b.ret_type == "Option[Any]" {
                            generic_ty("Option", vec![named_ty("Any")])
                        } else if b.ret_type == "Result[Any, Any]" {
                            generic_ty("Result", vec![named_ty("Any"), named_ty("Any")])
                        } else if b.ret_type == "Ptr[CVoid]" {
                            generic_ty("Ptr", vec![named_ty("CVoid")])
                        } else if b.ret_type == "Ptr[UInt8]" {
                            generic_ty("Ptr", vec![named_ty("UInt8")])
                        } else if b.ret_type == "MutPtr[UInt8]" {
                            generic_ty("MutPtr", vec![named_ty("UInt8")])
                        } else if b.ret_type == "Ptr[Any]" {
                            generic_ty("Ptr", vec![named_ty("Any")])
                        } else if b.ret_type == "MutPtr[Any]" {
                            generic_ty("MutPtr", vec![named_ty("Any")])
                        } else if b.ret_type == "Mutex[Any]" {
                            generic_ty("Mutex", vec![named_ty("Any")])
                        } else if b.ret_type == "Channel[Any]" {
                            generic_ty("Channel", vec![named_ty("Any")])
                        } else if b.ret_type == "Weak[Any]" {
                            generic_ty("Weak", vec![named_ty("Any")])
                        } else {
                            named_ty(b.ret_type)
                        };
                    }
                    if !var_types.contains_key(fname) && self.is_known_type_name(fname) {
                        if let Some(m) = self.resolve_assoc_method_overload_best(fname, "new", &[], args, var_types) {
                            let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                            return inst.ret_ty.unwrap_or_else(|| named_ty(fname));
                        }
                    }
                    named_ty("Any")
                }
                _ => {
                    let raw_cty = self.infer_expr_type(callee, var_types);
                    let cty = self.resolve_base_type(&raw_cty);
                    if let TypeExpr::Fn { ret, .. } = cty {
                        ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"))
                    } else if let Some(cm) = self.resolve_method_sig(&raw_cty, "call") {
                        let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                        inst.ret_ty.unwrap_or_else(|| named_ty("Any"))
                    } else {
                        named_ty("Any")
                    }
                }
            },
            ExprKind::If { then_block, else_branch, .. } => {
                if let Some(t) = &then_block.tail {
                    let ty = self.infer_expr_type_expected(t, expected, var_types);
                    if ty.display_name() != "Any" {
                        return ty;
                    }
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_expected(eb, expected, var_types);
                }
                named_ty("Any")
            }
            ExprKind::Match { scrutinee, arms } => {
                let st = self.infer_expr_type(scrutinee, var_types);
                for arm in arms {
                    let mut arm_vars = var_types.clone();
                    self.bind_match_arm_types(&st, arm, &mut arm_vars);
                    let aty = self.infer_expr_type_expected(&arm.body, expected, &arm_vars);
                    if aty.display_name() != "Any" {
                        return aty;
                    }
                }
                named_ty("Any")
            }
            ExprKind::Block(b) => {
                if let Some(t) = &b.tail {
                    self.infer_expr_type_expected(t, expected, var_types)
                } else {
                    named_ty("Any")
                }
            }
            ExprKind::Await(inner) => self.infer_expr_type(inner, var_types),
            _ => named_ty("Any"),
        }
    }

    fn infer_variant_ctor_type(
        &self,
        vi: &VariantInfo,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        if let Some(ed) = self.enums.get(&vi.enum_name) {
            if !ed.type_params.is_empty() {
                let mut subst = BTreeMap::new();
                for (pty, a) in vi.payload_tys.iter().zip(args.iter()) {
                    let aty = self.infer_expr_type(&a.value, var_types);
                    self.unify_type_pattern(pty, &aty, &ed.type_params, &mut subst);
                }
                let targs: Vec<TypeExpr> = ed
                    .type_params
                    .iter()
                    .map(|tp| subst.get(tp).cloned().unwrap_or_else(|| named_ty("Any")))
                    .collect();
                return generic_ty(&vi.enum_name, targs);
            }
        }
        named_ty(&vi.enum_name)
    }

    fn resolve_variant_payload_tys(&self, scrutinee_base: &TypeExpr, variant_name: &str) -> Vec<TypeExpr> {
        let short = variant_name.rsplit('.').next().unwrap_or(variant_name);
        if short == "Some" {
            if let TypeExpr::Named { name: tn, args, .. } = scrutinee_base {
                if tn == "Option" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if short == "Ok" {
            if let TypeExpr::Named { name: tn, args, .. } = scrutinee_base {
                if tn == "Result" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if short == "Err" {
            if let TypeExpr::Named { name: tn, args, .. } = scrutinee_base {
                if tn == "Result" && args.len() >= 2 {
                    return vec![args[1].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if let Some(vi) = self.enum_variants.get(variant_name).or_else(|| self.enum_variants.get(short)) {
            if let Some(ed) = self.enums.get(&vi.enum_name) {
                if !ed.type_params.is_empty() {
                    if let TypeExpr::Named { args, .. } = scrutinee_base {
                        if !args.is_empty() {
                            let mut subst = BTreeMap::new();
                            for (tp, ta) in ed.type_params.iter().zip(args.iter()) {
                                subst.insert(tp.clone(), ta.clone());
                            }
                            return vi
                                .payload_tys
                                .iter()
                                .map(|pty| subst_type_expr(pty, &subst))
                                .collect();
                        }
                    }
                }
            }
            return vi.payload_tys.clone();
        }
        Vec::new()
    }

    fn bind_pattern_types(
        &self,
        scrutinee_ty: &TypeExpr,
        pat: &Pattern,
        arm_vars: &mut BTreeMap<String, TypeExpr>,
    ) {
        let base = self.resolve_base_type(scrutinee_ty);
        match pat {
            Pattern::Ident(name, _) => {
                if name != "_" {
                    arm_vars.insert(name.clone(), scrutinee_ty.clone());
                }
            }
            Pattern::Tuple(pats, _) => {
                if let TypeExpr::Tuple(elems, _) = &base {
                    for (i, sp) in pats.iter().enumerate() {
                        let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                        self.bind_pattern_types(&ety, sp, arm_vars);
                    }
                } else {
                    for sp in pats {
                        self.bind_pattern_types(&named_ty("Any"), sp, arm_vars);
                    }
                }
            }
            Pattern::Variant { name, binding: Some(bname), .. } => {
                if bname != "_" {
                    let ptys = self.resolve_variant_payload_tys(&base, name);
                    let ty = ptys.into_iter().next().unwrap_or_else(|| named_ty("Any"));
                    arm_vars.insert(bname.clone(), ty);
                }
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (i, sp) in patterns.iter().enumerate() {
                    let pty = ptys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types(&pty, sp, arm_vars);
                }
            }
            _ => {}
        }
    }

    fn bind_match_arm_types(
        &self,
        scrutinee_ty: &TypeExpr,
        arm: &MatchArm,
        arm_vars: &mut BTreeMap<String, TypeExpr>,
    ) {
        for p in &arm.patterns {
            self.bind_pattern_types(scrutinee_ty, p, arm_vars);
        }
    }

    fn fresh_internal_name(&mut self, stem: &str) -> String {
        loop {
            let cand = format!("{}_{}", stem, self.ssa_counter);
            self.ssa_counter += 1;
            if self.cur_used_idents.insert(cand.clone()) {
                return cand;
            }
        }
    }

    fn alloc_val_symbol(&mut self) -> String {
        if self.cur_used_idents.contains("__val") {
            self.fresh_internal_name("__val")
        } else {
            "__val".to_string()
        }
    }

    fn alpha_rename_body_with_init(
        &mut self,
        body: &Block,
        initial_scope: &BTreeSet<String>,
        init_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
    ) -> Block {
        let mut used_names = initial_scope.clone();
        self.alpha_rename_block(body, init_map, old_map, &mut used_names)
    }

    fn alpha_rename_expr_with_init(
        &mut self,
        expr: &Expr,
        initial_scope: &BTreeSet<String>,
        init_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
    ) -> Expr {
        let mut used_names = initial_scope.clone();
        self.alpha_rename_expr(expr, init_map, old_map, &mut used_names)
    }

    fn alpha_bind_name(
        &mut self,
        orig: &str,
        local_map: &mut BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> String {
        if orig == "_" {
            return "_".to_string();
        }
        if used_names.contains(orig) || is_reserved_verifier_local(orig) {
            let safe_stem = orig.replace("__", "_");
            let fresh = self.fresh_internal_name(&format!("__sh_{}", safe_stem));
            used_names.insert(fresh.clone());
            local_map.insert(orig.to_string(), fresh.clone());
            fresh
        } else {
            used_names.insert(orig.to_string());
            self.cur_used_idents.insert(orig.to_string());
            local_map.remove(orig);
            orig.to_string()
        }
    }

    fn alpha_rename_pattern(
        &mut self,
        pat: &Pattern,
        arm_map: &mut BTreeMap<String, String>,
        arm_bound: &mut BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> Pattern {
        match pat {
            Pattern::Wildcard(sp) => Pattern::Wildcard(*sp),
            Pattern::Int(n, sp) => Pattern::Int(*n, *sp),
            Pattern::Bool(b, sp) => Pattern::Bool(*b, *sp),
            Pattern::Str(s, sp) => Pattern::Str(s.clone(), *sp),
            Pattern::Ident(s, sp) => {
                if s == "_" || s == "None" || self.enum_variants.contains_key(s) {
                    Pattern::Ident(s.clone(), *sp)
                } else {
                    let mapped = if let Some(existing) = arm_bound.get(s) {
                        existing.clone()
                    } else {
                        let m = self.alpha_bind_name(s, arm_map, used_names);
                        arm_bound.insert(s.clone(), m.clone());
                        m
                    };
                    Pattern::Ident(mapped, *sp)
                }
            }
            Pattern::Variant { name, binding, span } => {
                let new_binding = binding.as_ref().map(|b| {
                    if b == "_" {
                        "_".to_string()
                    } else if let Some(existing) = arm_bound.get(b) {
                        existing.clone()
                    } else {
                        let m = self.alpha_bind_name(b, arm_map, used_names);
                        arm_bound.insert(b.clone(), m.clone());
                        m
                    }
                });
                Pattern::Variant {
                    name: name.clone(),
                    binding: new_binding,
                    span: *span,
                }
            }
            Pattern::VariantMulti { name, patterns, span } => Pattern::VariantMulti {
                name: name.clone(),
                patterns: patterns
                    .iter()
                    .map(|p| self.alpha_rename_pattern(p, arm_map, arm_bound, used_names))
                    .collect(),
                span: *span,
            },
            Pattern::Tuple(patterns, span) => Pattern::Tuple(
                patterns
                    .iter()
                    .map(|p| self.alpha_rename_pattern(p, arm_map, arm_bound, used_names))
                    .collect(),
                *span,
            ),
        }
    }

    fn alpha_rename_block(
        &mut self,
        blk: &Block,
        env_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> Block {
        let mut local_map = env_map.clone();
        let mut new_stmts = Vec::with_capacity(blk.stmts.len());
        for stmt in &blk.stmts {
            let ns = match stmt {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    // Rewrite RHS in OUTER lexical scope BEFORE binding `name`!
                    let new_val = self.alpha_rename_expr(value, &local_map, old_map, used_names);
                    let new_name = self.alpha_bind_name(name, &mut local_map, used_names);
                    Stmt::Let {
                        name: new_name,
                        ty: ty.clone(),
                        value: new_val,
                        is_mut: *is_mut,
                        span: *span,
                    }
                }
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    let new_val = self.alpha_rename_expr(value, &local_map, old_map, used_names);
                    let new_names = names
                        .iter()
                        .map(|n| self.alpha_bind_name(n, &mut local_map, used_names))
                        .collect();
                    Stmt::LetTuple {
                        names: new_names,
                        ty: ty.clone(),
                        value: new_val,
                        is_mut: *is_mut,
                        span: *span,
                    }
                }
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => Stmt::Assign {
                    target: self.alpha_rename_expr(target, &local_map, old_map, used_names),
                    op: *op,
                    value: self.alpha_rename_expr(value, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Return { value, span } => Stmt::Return {
                    value: value
                        .as_ref()
                        .map(|e| self.alpha_rename_expr(e, &local_map, old_map, used_names)),
                    span: *span,
                },
                Stmt::Assert { cond, span } => Stmt::Assert {
                    cond: self.alpha_rename_expr(cond, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Mutate { target, body, span } => {
                    let new_target = local_map
                        .get(target)
                        .cloned()
                        .unwrap_or_else(|| target.clone());
                    Stmt::Mutate {
                        target: new_target,
                        body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                        span: *span,
                    }
                }
                Stmt::While {
                    cond,
                    invariants,
                    decreases,
                    body,
                    span,
                } => Stmt::While {
                    cond: self.alpha_rename_expr(cond, &local_map, old_map, used_names),
                    invariants: invariants
                        .iter()
                        .map(|e| self.alpha_rename_expr(e, &local_map, old_map, used_names))
                        .collect(),
                    decreases: decreases
                        .as_ref()
                        .map(|e| self.alpha_rename_expr(e, &local_map, old_map, used_names)),
                    body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::For {
                    binding,
                    iter,
                    body,
                    span,
                } => {
                    let new_iter = self.alpha_rename_expr(iter, &local_map, old_map, used_names);
                    let mut body_map = local_map.clone();
                    let new_binding = match binding {
                        ForBinding::Ident(v) => {
                            ForBinding::Ident(self.alpha_bind_name(v, &mut body_map, used_names))
                        }
                        ForBinding::Tuple(vs) => ForBinding::Tuple(
                            vs.iter()
                                .map(|v| self.alpha_bind_name(v, &mut body_map, used_names))
                                .collect(),
                        ),
                    };
                    Stmt::For {
                        binding: new_binding,
                        iter: new_iter,
                        body: self.alpha_rename_block(body, &body_map, old_map, used_names),
                        span: *span,
                    }
                }
                Stmt::Break { span } => Stmt::Break { span: *span },
                Stmt::Continue { span } => Stmt::Continue { span: *span },
                Stmt::Defer { body, span } => Stmt::Defer {
                    body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Ghost { body, span } => Stmt::Ghost {
                    body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Expr { expr, is_discard, span } => Stmt::Expr {
                    expr: self.alpha_rename_expr(expr, &local_map, old_map, used_names),
                    is_discard: *is_discard,
                    span: *span,
                },
            };
            new_stmts.push(ns);
        }
        let new_tail = blk
            .tail
            .as_deref()
            .map(|e| Box::new(self.alpha_rename_expr(e, &local_map, old_map, used_names)));
        Block {
            stmts: new_stmts,
            tail: new_tail,
            span: blk.span,
        }
    }

    fn alpha_rename_expr(
        &mut self,
        expr: &Expr,
        env_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> Expr {
        let kind = match &expr.kind {
            ExprKind::Int(n) => ExprKind::Int(*n),
            ExprKind::Float(x) => ExprKind::Float(*x),
            ExprKind::Bool(b) => ExprKind::Bool(*b),
            ExprKind::Str(s) => ExprKind::Str(s.clone()),
            ExprKind::UnitValue { value, unit } => ExprKind::UnitValue {
                value: *value,
                unit: unit.clone(),
            },
            ExprKind::Ident(s) => {
                if let Some(mapped) = env_map.get(s) {
                    ExprKind::Ident(mapped.clone())
                } else {
                    ExprKind::Ident(s.clone())
                }
            }
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(self.alpha_rename_expr(left, env_map, old_map, used_names)),
                right: Box::new(self.alpha_rename_expr(right, env_map, old_map, used_names)),
            },
            ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
                op: *op,
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
            },
            ExprKind::Call { callee, args } => ExprKind::Call {
                callee: Box::new(self.alpha_rename_expr(callee, env_map, old_map, used_names)),
                args: args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: self.alpha_rename_expr(&a.value, env_map, old_map, used_names),
                    })
                    .collect(),
            },
            ExprKind::GenericInst { expr: inner, type_args } => ExprKind::GenericInst {
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
                type_args: type_args.clone(),
            },
            ExprKind::Field { target, field } => ExprKind::Field {
                target: Box::new(self.alpha_rename_expr(target, env_map, old_map, used_names)),
                field: field.clone(),
            },
            ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
                target: Box::new(self.alpha_rename_expr(target, env_map, old_map, used_names)),
                index: *index,
            },
            ExprKind::Index { target, index } => ExprKind::Index {
                target: Box::new(self.alpha_rename_expr(target, env_map, old_map, used_names)),
                index: Box::new(self.alpha_rename_expr(index, env_map, old_map, used_names)),
            },
            ExprKind::Try(inner) => {
                ExprKind::Try(Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)))
            }
            ExprKind::Range { start, end } => ExprKind::Range {
                start: Box::new(self.alpha_rename_expr(start, env_map, old_map, used_names)),
                end: Box::new(self.alpha_rename_expr(end, env_map, old_map, used_names)),
            },
            ExprKind::Lambda {
                params,
                ret_ty,
                body,
            } => {
                let mut lam_map = env_map.clone();
                let new_params = params
                    .iter()
                    .map(|p| LambdaParam {
                        name: self.alpha_bind_name(&p.name, &mut lam_map, used_names),
                        ty: p.ty.clone(),
                        span: p.span,
                    })
                    .collect();
                ExprKind::Lambda {
                    params: new_params,
                    ret_ty: ret_ty.clone(),
                    body: Box::new(self.alpha_rename_expr(body, &lam_map, old_map, used_names)),
                }
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => ExprKind::RecordLit {
                name: name.clone(),
                version: version.clone(),
                fields: fields
                    .iter()
                    .map(|(fnm, fexpr)| {
                        (
                            fnm.clone(),
                            self.alpha_rename_expr(fexpr, env_map, old_map, used_names),
                        )
                    })
                    .collect(),
            },
            ExprKind::Tuple(elems) => ExprKind::Tuple(
                elems
                    .iter()
                    .map(|e| self.alpha_rename_expr(e, env_map, old_map, used_names))
                    .collect(),
            ),
            ExprKind::List(elems) => ExprKind::List(
                elems
                    .iter()
                    .map(|e| self.alpha_rename_expr(e, env_map, old_map, used_names))
                    .collect(),
            ),
            ExprKind::ArrayRepeat { value, len } => ExprKind::ArrayRepeat {
                value: Box::new(self.alpha_rename_expr(value, env_map, old_map, used_names)),
                len: *len,
            },
            ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
                ty: ty.clone(),
            },
            ExprKind::TryCast { expr: inner, ty } => ExprKind::TryCast {
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
                ty: ty.clone(),
            },
            ExprKind::Unsafe(b) => {
                ExprKind::Unsafe(self.alpha_rename_block(b, env_map, old_map, used_names))
            }
            ExprKind::Comptime(b) => {
                ExprKind::Comptime(self.alpha_rename_block(b, env_map, old_map, used_names))
            }
            ExprKind::ComptimeIf {
                cond,
                then_block,
                else_branch,
            } => ExprKind::ComptimeIf {
                cond: Box::new(self.alpha_rename_expr(cond, env_map, old_map, used_names)),
                then_block: self.alpha_rename_block(then_block, env_map, old_map, used_names),
                else_branch: else_branch
                    .as_deref()
                    .map(|e| Box::new(self.alpha_rename_expr(e, env_map, old_map, used_names))),
            },
            ExprKind::ComptimeFor {
                binding,
                iter,
                body,
            } => {
                let new_iter = Box::new(self.alpha_rename_expr(iter, env_map, old_map, used_names));
                let mut body_map = env_map.clone();
                let new_binding = self.alpha_bind_name(binding, &mut body_map, used_names);
                ExprKind::ComptimeFor {
                    binding: new_binding,
                    iter: new_iter,
                    body: self.alpha_rename_block(body, &body_map, old_map, used_names),
                }
            }
            ExprKind::MacroCall { name, args } => ExprKind::MacroCall {
                name: name.clone(),
                args: args
                    .iter()
                    .map(|e| self.alpha_rename_expr(e, env_map, old_map, used_names))
                    .collect(),
            },
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => ExprKind::If {
                cond: Box::new(self.alpha_rename_expr(cond, env_map, old_map, used_names)),
                then_block: self.alpha_rename_block(then_block, env_map, old_map, used_names),
                else_branch: else_branch
                    .as_deref()
                    .map(|e| Box::new(self.alpha_rename_expr(e, env_map, old_map, used_names))),
            },
            ExprKind::Match { scrutinee, arms } => ExprKind::Match {
                scrutinee: Box::new(self.alpha_rename_expr(scrutinee, env_map, old_map, used_names)),
                arms: arms
                    .iter()
                    .map(|arm| {
                        let mut arm_map = env_map.clone();
                        let mut arm_bound = BTreeMap::new();
                        let new_pats = arm
                            .patterns
                            .iter()
                            .map(|p| {
                                self.alpha_rename_pattern(
                                    p,
                                    &mut arm_map,
                                    &mut arm_bound,
                                    used_names,
                                )
                            })
                            .collect();
                        MatchArm {
                            patterns: new_pats,
                            guard: arm
                                .guard
                                .as_ref()
                                .map(|g| self.alpha_rename_expr(g, &arm_map, old_map, used_names)),
                            body: self.alpha_rename_expr(&arm.body, &arm_map, old_map, used_names),
                            span: arm.span,
                        }
                    })
                    .collect(),
            },
            ExprKind::Block(b) => {
                ExprKind::Block(self.alpha_rename_block(b, env_map, old_map, used_names))
            }
            ExprKind::Await(inner) => {
                ExprKind::Await(Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)))
            }
            // `old(...)` always refers to function entry parameters (using entry `old_map`,
            // NEVER inner shadowed local bindings in `env_map`)!
            ExprKind::Old(inner) => {
                if old_map.is_empty() {
                    ExprKind::Old(inner.clone())
                } else {
                    ExprKind::Old(Box::new(
                        self.alpha_rename_expr(inner, old_map, old_map, used_names),
                    ))
                }
            }
            ExprKind::Quantifier {
                is_forall,
                var,
                lo,
                hi,
                body,
            } => {
                let new_lo = Box::new(self.alpha_rename_expr(lo, env_map, old_map, used_names));
                let new_hi = Box::new(self.alpha_rename_expr(hi, env_map, old_map, used_names));
                let mut q_map = env_map.clone();
                let new_var = self.alpha_bind_name(var, &mut q_map, used_names);
                ExprKind::Quantifier {
                    is_forall: *is_forall,
                    var: new_var,
                    lo: new_lo,
                    hi: new_hi,
                    body: Box::new(self.alpha_rename_expr(body, &q_map, old_map, used_names)),
                }
            }
            ExprKind::QuoteExpr(_) | ExprKind::QuoteItems(_) => expr.kind.clone(),
        };
        Expr {
            kind,
            span: expr.span,
        }
    }

    fn check_fn(&mut self, f: &FnDecl) {
        let named = graph_calls::named_graph_calls(f, |op| self.all_fns.get(op)
            .is_some_and(|d|d.is_pure && d.params.iter().all(|p|!p.is_inout)));
        if f.is_evolution_lens_fn() {
            return;
        }
        let f = named.as_ref().unwrap_or(f);
        let prev_tp = self.cur_type_params.clone();
        let prev_bounds = self.cur_type_param_bounds.clone();
        let prev_unsafe = self.in_unsafe;
        let prev_ghost = self.in_ghost;
        let prev_floats = std::mem::take(&mut self.cur_float_sorts);
        let prev_bools = std::mem::take(&mut self.cur_bool_vars);
        let prev_shadowed_consts = std::mem::take(&mut self.cur_shadowed_consts);
        let prev_used_idents = std::mem::take(&mut self.cur_used_idents);
        let prev_call_ret_syms = std::mem::take(&mut self.cur_call_ret_syms);
        let prev_resolved_calls = std::mem::take(&mut self.cur_resolved_calls);
        let prev_outer_mutable_vars = std::mem::take(&mut self.cur_outer_mutable_vars);
        let prev_closure_mutated_vars = std::mem::take(&mut self.cur_closure_mutated_vars);
        let prev_file_id = self.cur_file_id;
        let prev_ssa_counter = self.ssa_counter;
        self.ssa_counter = 0;
        self.in_unsafe = f.is_unsafe;
        self.in_ghost = f.is_ghost;
        if f.span.file_id != 0 {
            self.cur_file_id = f.span.file_id;
        }
        for tp in &f.type_params {
            self.cur_type_params.insert(tp.clone());
        }
        for (k, v) in &f.type_param_bounds {
            self.cur_type_param_bounds.insert(k.clone(), v.clone());
        }
        for p in &f.params {
            self.check_type_bounds(&p.ty, p.span);
        }
        if let Some(rt) = &f.ret_ty {
            self.check_type_bounds(rt, f.span);
        }

        // Pre-populate `cur_used_idents` BEFORE creating ANY verifier-synthesized symbols
        // (`old__*`, `__len__*`, `__arr__*`, `__up_*`, `__uc_*`, `__sh_*`, `__ssa_*`, `__call_ret_*`)!
        for p in &f.params {
            self.cur_used_idents.insert(p.name.clone());
            if let Some(pred) = &p.predicate {
                collect_all_idents_expr(pred, &mut self.cur_used_idents);
            }
        }
        for cname in self.consts.keys() {
            self.cur_used_idents.insert(cname.clone());
        }
        for req in &f.requires {
            collect_all_idents_expr(req, &mut self.cur_used_idents);
        }
        for ens in &f.ensures {
            collect_all_idents_expr(ens, &mut self.cur_used_idents);
        }
        collect_all_idents_block(&f.body, &mut self.cur_used_idents);

        let mut env = L0Env {
            pure_fns: self.pure_fns.clone(),
            pure_fn_overloads: self.pure_fn_overloads.clone(),
            type_aliases: self.type_aliases.clone(),
            ..Default::default()
        };
        let mut smt_premises: Vec<(Expr, BTreeMap<String, String>)> = Vec::new();
        let mut smt_int_vars: BTreeSet<String> = BTreeSet::new();
        let mut var_types: BTreeMap<String, TypeExpr> = BTreeMap::new();
        let mut mutable_vars: BTreeSet<String> = BTreeSet::new();
        let raw_param_names: BTreeSet<String> = f.params.iter().map(|p| p.name.clone()).collect();

        // Canonicalize user parameters and constants whose names collide with verifier-reserved
        // namespaces (`result` or any name containing `__`, e.g. `old__x`, `__len__xs`, `p__f`,
        // `__sh_x_0`). Keep receiver `"self"` intact so method `self` resolution is preserved.
        let mut canon_map: BTreeMap<String, String> = BTreeMap::new();
        for p in &f.params {
            if p.name != "self" && (p.name == "result" || p.name.contains("__")) {
                let fresh = self.fresh_internal_name("__up");
                canon_map.insert(p.name.clone(), fresh);
            }
        }
        let const_entries: Vec<(String, ConstDecl, Option<i64>, Option<f64>)> = self
            .consts
            .iter()
            .map(|(k, (c, iv, fv))| (k.clone(), c.clone(), *iv, *fv))
            .collect();
        for (cname, cdecl, iv, fv) in const_entries {
            let def_pkg = self
                .file_packages
                .get(cdecl.span.file_id as usize)
                .copied()
                .unwrap_or(0);
            let reachable = self.is_symbol_visible_quiet(&cname, cdecl.span.file_id, Span::default())
                || self
                    .file_visibility
                    .get(self.cur_file_id as usize)
                    .is_some_and(|vis| vis.qualified_spans.values().any(|pkgs| pkgs.contains(&def_pkg)));
            if !reachable {
                continue;
            }
            if raw_param_names.contains(&cname) {
                self.cur_shadowed_consts.insert(cname);
                continue;
            }
            let eff_cname = if cname == "result" || cname.contains("__") {
                self.cur_shadowed_consts.insert(cname.clone());
                let fresh = self.fresh_internal_name("__uc");
                canon_map.insert(cname, fresh.clone());
                fresh
            } else {
                cname
            };
            let was_canonicalized = eff_cname.starts_with("__uc_");
            var_types.insert(eff_cname.clone(), cdecl.ty.clone());
            if let Some(n) = iv {
                env.set_int(&eff_cname, AbsInt::exact(n as i128));
                smt_int_vars.insert(eff_cname.clone());
                if was_canonicalized {
                    smt_premises.push((
                        Self::make_bind_eq(
                            eff_cname.clone(),
                            Expr { kind: ExprKind::Int(n), span: cdecl.span },
                            cdecl.span,
                        ),
                        BTreeMap::new(),
                    ));
                }
            }
            if let Some(x) = fv {
                env.set_float(&eff_cname, x, x);
                if let Some(sk) = self.float_scalar_of_ty(&cdecl.ty) {
                    env.float_precisions.insert(eff_cname.clone(), sk);
                }
                let fsort = self
                    .float_sort_of_ty(&cdecl.ty)
                    .unwrap_or(crate::smt::SmtSort::Float64);
                self.cur_float_sorts.insert(eff_cname.clone(), fsort);
                if was_canonicalized {
                    smt_premises.push((
                        Self::make_bind_eq(
                            eff_cname.clone(),
                            Expr { kind: ExprKind::Float(x), span: cdecl.span },
                            cdecl.span,
                        ),
                        BTreeMap::new(),
                    ));
                }
            }
            if self.is_bool_ty(&cdecl.ty) {
                self.cur_bool_vars.insert(eff_cname.clone());
                if was_canonicalized {
                    if let ExprKind::Bool(b) = cdecl.value.kind {
                        env.bools.insert(eff_cname.clone(), b);
                        smt_premises.push((
                            Self::make_bind_eq(
                                eff_cname.clone(),
                                Expr { kind: ExprKind::Bool(b), span: cdecl.span },
                                cdecl.span,
                            ),
                            BTreeMap::new(),
                        ));
                    }
                }
            }
        }

        let mut f_canon = f.clone();
        if !canon_map.is_empty() {
            let empty_scope = BTreeSet::new();
            let mut pred_canon = canon_map.clone();
            pred_canon.remove("self");
            for p in &mut f_canon.params {
                if let Some(new_name) = canon_map.get(&p.name) {
                    p.name = new_name.clone();
                }
                if let Some(pred) = &mut p.predicate {
                    *pred = self.alpha_rename_expr_with_init(
                        pred,
                        &empty_scope,
                        &pred_canon,
                        &pred_canon,
                    );
                }
            }
            for req in &mut f_canon.requires {
                *req = self.alpha_rename_expr_with_init(
                    req,
                    &empty_scope,
                    &canon_map,
                    &canon_map,
                );
            }
            // In `ensures`, `result` ALWAYS denotes the function's return value, NEVER a parameter/const!
            let mut ens_canon = canon_map.clone();
            ens_canon.remove("result");
            if !ens_canon.is_empty() {
                for ens in &mut f_canon.ensures {
                    *ens = self.alpha_rename_expr_with_init(
                        ens,
                        &empty_scope,
                        &ens_canon,
                        &ens_canon,
                    );
                }
            }
        }
        let param_names: BTreeSet<String> = f_canon.params.iter().map(|p| p.name.clone()).collect();
        collect_lambda_mutated_vars_block(&f_canon.body, &mut self.cur_closure_mutated_vars);

        // 0b. Validate parameter default expressions in isolated const-only scope (no param/local capture)
        for p in &f_canon.params {
            if let Some(def) = &p.default {
                if p.is_inout {
                    self.diagnostics.push(Diagnostic {
                        code: "E0202".into(),
                        message: format!(
                            "`inout` parameter `{}` of `{}` cannot have a default value",
                            p.name, f.name
                        ),
                        span: def.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                } else {
                    let mut def_env = env.clone();
                    let mut def_smt_vars = smt_int_vars.clone();
                    let mut def_smt_premises = smt_premises.clone();
                    let def_var_types = var_types.clone();
                    let def_mut = BTreeSet::new();
                    let mut def_ret = false;
                    self.check_expr(
                        def,
                        &f_canon,
                        &mut def_env,
                        &mut def_smt_vars,
                        &mut def_smt_premises,
                        &def_var_types,
                        &def_mut,
                        &None,
                        &mut def_ret,
                    );
                    let def_ty = self.infer_expr_type_expected(def, Some(&p.ty), &def_var_types);
                    if !self.types_compatible(&p.ty, &def_ty) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0205".into(),
                            message: format!(
                                "default value for parameter `{}` of `{}`: expected `{}`, found `{}`",
                                p.name,
                                f.name,
                                p.ty.display_name(),
                                def_ty.display_name()
                            ),
                            span: def.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    self.check_expr_satisfies_type(
                        def,
                        &p.ty,
                        &def_env,
                        &def_smt_vars,
                        &def_smt_premises,
                        &format!("default value for parameter `{}` of `{}`", p.name, f.name),
                        def.span,
                    );
                }
            }
        }

        // 1. Register parameters, mutability, dyn object-safety, refinements, `old(...)` snapshots & record invariants
        for p in &f_canon.params {
            let eff_ty = p.effective_type();
            self.check_dyn_type_valid(&eff_ty, p.span);
            var_types.insert(p.name.clone(), eff_ty.clone());
            if p.is_inout {
                mutable_vars.insert(p.name.clone());
            }
            self.assume_type_facts(
                &p.name,
                &eff_ty,
                &mut env,
                &mut smt_int_vars,
                &mut smt_premises,
            );
            if let Some(pred) = &p.predicate {
                env.assume_expr(pred, Some(&p.name));
                if self.is_float_ty(&p.ty) {
                    env.assume_float_expr(pred, Some(&p.name));
                }
                let mut subst = BTreeMap::new();
                subst.insert("self".into(), p.name.clone());
                smt_premises.push((pred.clone(), subst));
            }
            // Snapshot entry state `old__p` (and `old__p__field`) for `inout` parameters so `ensures` can prove `old(...)`!
            if p.is_inout {
                let old_k = format!("old__{}", p.name);
                self.cur_used_idents.insert(old_k.clone());
                if self.is_int_type_name(&p.ty.display_name()) {
                    let cur_abs = env.get_int(&p.name);
                    env.set_int(old_k.clone(), cur_abs);
                    env.diffs.insert((p.name.clone(), old_k.clone()), 0);
                    env.diffs.insert((old_k.clone(), p.name.clone()), 0);
                    smt_int_vars.insert(old_k.clone());
                    smt_premises.push((
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Eq,
                                left: Box::new(Expr { kind: ExprKind::Ident(old_k), span: p.span }),
                                right: Box::new(Expr { kind: ExprKind::Ident(p.name.clone()), span: p.span }),
                            },
                            span: p.span,
                        },
                        BTreeMap::new(),
                    ));
                } else if let Some(fsort) = self.float_sort_of_ty(&p.ty) {
                    if let Some((lo, hi)) = env.floats.get(&p.name).copied() {
                        env.set_float(old_k.clone(), lo, hi);
                    }
                    self.cur_float_sorts.insert(old_k.clone(), fsort);
                    smt_premises.push((
                        Self::make_bind_eq(
                            old_k,
                            Expr { kind: ExprKind::Ident(p.name.clone()), span: p.span },
                            p.span,
                        ),
                        BTreeMap::new(),
                    ));
                } else if self.is_bool_ty(&p.ty) {
                    self.cur_bool_vars.insert(old_k.clone());
                    smt_premises.push((
                        Self::make_bind_eq(
                            old_k,
                            Expr { kind: ExprKind::Ident(p.name.clone()), span: p.span },
                            p.span,
                        ),
                        BTreeMap::new(),
                    ));
                } else if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(&p.ty) {
                    if let Some(rec) = self.records.get(&rname).cloned() {
                        for fld in &rec.fields {
                            let fk = format!("{}.{}", p.name, fld.name);
                            let ok = format!("old__{}__{}", p.name, fld.name);
                            self.cur_used_idents.insert(ok.clone());
                            if self.is_int_type_name(&fld.ty.display_name()) {
                                let cur_abs = env.get_int(&fk);
                                env.set_int(ok.clone(), cur_abs);
                                smt_int_vars.insert(ok.clone());
                                smt_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr { kind: ExprKind::Ident(ok), span: p.span }),
                                            right: Box::new(Expr { kind: ExprKind::Ident(fk), span: p.span }),
                                        },
                                        span: p.span,
                                    },
                                    BTreeMap::new(),
                                ));
                            }
                        }
                    }
                }
            }
        }
        if let Some(rt) = &f_canon.ret_ty {
            self.check_dyn_type_valid(rt, f_canon.span);
        }

        // 2. Assume function `requires`
        for req in &f_canon.requires {
            env.assume_expr(req, None);
            env.assume_float_expr(req, None);
            smt_premises.push((req.clone(), BTreeMap::new()));
        }

        // 3. Static Effect, Purity & Memory Contract Checks (`async`, `pure`, `@mem.no_heap`, `@mem.fip`, `@mem.arena`, Tier-2 Escape & Stack Promotion)
        let no_heap = f.attrs.iter().any(|a| a.name == "mem.no_heap");
        let is_fip = f.attrs.iter().any(|a| a.name == "mem.fip");
        let is_arena = f.attrs.iter().any(|a| a.name == "mem.arena");
        let non_esc = if f.is_ghost {
            BTreeSet::new()
        } else {
            analyze_function_escapes(f)
        };
        if !non_esc.is_empty() {
            self.non_escaping_vars.insert(f.name.clone(), non_esc.clone());
        }
        let scalar_only_records: BTreeSet<String> = self
            .records
            .iter()
            .filter(|(_, r)| {
                !r.attrs.iter().any(|a| a.name == "ffi.repr" || a.name == "ffi.packed")
                    && r.fields.iter().all(|fl| {
                        let base = self.resolve_base_type(&fl.ty);
                        matches!(
                            base,
                            TypeExpr::Named { name, .. }
                            if matches!(
                                name.as_str(),
                                "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                                | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                                | "CInt" | "CUInt" | "CSize" | "Float" | "Float32" | "Float64" | "Bool"
                            )
                        )
                    })
            })
            .map(|(k, _)| k.clone())
            .collect();
        let stack_promo = if f.is_ghost {
            BTreeSet::new()
        } else {
            compute_stack_promotable_vars(f, &non_esc, &scalar_only_records)
        };
        if !stack_promo.is_empty() {
            self.stack_promotable_vars
                .insert(f.name.clone(), stack_promo.clone());
        }
        let is_checkfree = f.attrs.iter().any(|a| a.name == "verify.checkfree");
        self.fn_summaries.insert(
            f.name.clone(),
            MirFnSummary {
                name: f.name.clone(),
                is_pure: f.is_pure,
                is_ghost: f.is_ghost,
                is_fip,
                is_arena,
                is_no_heap_alloc: no_heap,
                is_checkfree,
                param_count: f.params.len(),
                non_escaping_locals: non_esc.into_iter().collect(),
                stack_promotable_locals: stack_promo.into_iter().collect(),
                inferred_ret_interval: None,
            },
        );
        if !f.is_ghost {
            self.check_block_effects(&f.body, f.is_async, f.is_pure, no_heap, &f.name, false);
            if is_fip {
                let non_alloc_builtins: BTreeSet<&str> = BUILTIN_SIGS
                    .iter()
                    .filter(|b| !b.allocates)
                    .map(|b| b.name)
                    .collect();
                let fip_diags = verify_fip_function(f, &self.fip_fns, &self.no_heap_fns, &non_alloc_builtins);
                if fip_diags.is_empty() {
                    self.fip_verified_fns.insert(f.name.clone());
                    self.proofs.push(ProofRecord {
                        obligation: format!("@mem.fip zero-net-alloc proof for `{}`", f.name),
                        tier: ProofTier::L0Fast,
                        span: f.span,
                    });
                } else {
                    self.diagnostics.extend(fip_diags);
                }
            }
            if is_arena {
                let is_rc_ty = |t: &TypeExpr| -> bool {
                    let base = self.resolve_base_type(t);
                    !matches!(
                        base,
                        TypeExpr::Named { name, .. }
                            if matches!(
                                name.as_str(),
                                "Unit" | "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                                | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                                | "CInt" | "CUInt" | "CSize" | "Float" | "Float32" | "Float64" | "Bool"
                            )
                    )
                };
                let arena_diags = verify_arena_function(f, &is_rc_ty);
                if arena_diags.is_empty() {
                    self.arena_verified_fns.insert(f.name.clone());
                    self.proofs.push(ProofRecord {
                        obligation: format!("@mem.arena Tier-2 slab scope safety proof for `{}`", f.name),
                        tier: ProofTier::L0Fast,
                        span: f.span,
                    });
                } else {
                    self.diagnostics.extend(arena_diags);
                }
            }
        }

        // 4. Walk statements & tail expression checking types, exhaustiveness, requires, div-by-zero, mutate & early returns.
        // Alpha-rename any shadowed local/pattern/for bindings in a cloned body (preserving ALL spans
        // and keeping function parameters untouched!) so:
        //   - `ensures` contracts ALWAYS refer to the original function parameters (not shadowed locals),
        //   - self-shadowing (`let x = x + 1`, `let p = R { v = p.v + 1 }`, `let a = list_filled(len(a)+1, 0)`,
        //     `let x = f(x)`) NEVER generates contradictory SMT equations,
        //   - cross-type shadowing (`x Float` -> `let x = i Int`) NEVER collides in SMT variable sorts, and
        //   - shadowed global `const` names NEVER inherit global constant values!
        let mut initial_scope = param_names.clone();
        for k in raw_param_names {
            initial_scope.insert(k);
        }
        for cname in self.consts.keys() {
            initial_scope.insert(cname.clone());
        }
        for v in canon_map.values() {
            initial_scope.insert(v.clone());
        }
        // Reserve contract/verifier special symbols so local bindings like `let result = 1`
        // or `let __val = 1` are alpha-renamed and never collide with `ensures result` or `__val`!
        for reserved in ["result", "__val", "self", "__elem__"] {
            initial_scope.insert(reserved.to_string());
        }
        let alpha_body =
            self.alpha_rename_body_with_init(&f.body, &initial_scope, &canon_map, &canon_map);
        let mut active_mutate: Option<String> = None;
        let mut saw_return = false;
        let tail_expr = self.check_block(
            &alpha_body,
            &f_canon,
            &mut env,
            &mut smt_int_vars,
            &mut smt_premises,
            &mut var_types,
            &mut mutable_vars,
            &mut active_mutate,
            &mut saw_return,
        );

        // 5. Verify return type & refinement on final tail expression (early `Stmt::Return` paths were already checked!)
        if let Some(ret_expr) = &tail_expr {
            let is_unit_fn = match &f_canon.ret_ty {
                None => true,
                Some(rt) => matches!(
                    self.resolve_base_type(rt),
                    TypeExpr::Named { name, .. } if name == "Unit"
                ),
            };
            if is_unit_fn {
                // Default implicit discard in `Unit`-returning functions: non-`@must_use` tail values
                // are silently discarded; `@must_use` (including `Result`) must be handled or `discard`ed!
                self.check_unused_must_use_expr(ret_expr, &f_canon.name, &var_types, ret_expr.span);
            } else if let Some(ret_ty) = &f_canon.ret_ty {
                let actual_ty = self.infer_expr_type_expected(ret_expr, Some(ret_ty), &var_types);
                if !self.types_compatible(ret_ty, &actual_ty) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "return type mismatch in `{}`: expected `{}`, found `{}`",
                            f_canon.name,
                            ret_ty.display_name(),
                            actual_ty.display_name()
                        ),
                        span: ret_expr.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_satisfies_type(
                    ret_expr,
                    ret_ty,
                    &env,
                    &smt_int_vars,
                    &smt_premises,
                    &format!("return value of `{}`", f_canon.name),
                    ret_expr.span,
                );
            }
            for ens in &f_canon.ensures {
                self.check_ensures(&f_canon, ens, Some(ret_expr), &env, &smt_int_vars, &smt_premises, &var_types);
            }
            // I4: Interprocedural Pure Return Summary Inference — automatically infer `[lo, hi]`
            // return bounds for pure integer functions without explicit `ensures` so callers benefit!
            if !saw_return && self.may_infer_pure_int_ensures(f) {
                {
                    {
                        let abs = eval_abs_int_branch_sensitive(&env, ret_expr);
                        let has_lo = abs.interval.min > (i64::MIN as i128) / 2
                            && abs.interval.min <= i64::MAX as i128;
                        let has_hi = abs.interval.max < (i64::MAX as i128) / 2
                            && abs.interval.max >= i64::MIN as i128;
                        if has_lo || has_hi {
                            let res_id = Expr {
                                kind: ExprKind::Ident("result".into()),
                                span: f.span,
                            };
                            let mut inferred_ens = Vec::new();
                            if has_lo {
                                inferred_ens.push(Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Ge,
                                        left: Box::new(res_id.clone()),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(abs.interval.min as i64),
                                            span: f.span,
                                        }),
                                    },
                                    span: f.span,
                                });
                            }
                            if has_hi {
                                inferred_ens.push(Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Le,
                                        left: Box::new(res_id),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(abs.interval.max as i64),
                                            span: f.span,
                                        }),
                                    },
                                    span: f.span,
                                });
                            }
                            if let Some(af) = Arc::make_mut(&mut self.all_fns).get_mut(&f.name) {
                                if af.span == f.span {
                                    af.ensures.extend(inferred_ens.clone());
                                }
                            }
                            if let Some(ov) = Arc::make_mut(&mut self.fn_overloads).get_mut(&f.name) {
                                for cand in ov.iter_mut() {
                                    if cand.span == f.span {
                                        cand.ensures.extend(inferred_ens.clone());
                                    }
                                }
                            }
                            // Drop `env` first so `Arc::strong_count == 1` and `Arc::make_mut` mutates in-place (zero clone!).
                            drop(env);
                            if let Some(pf) = Arc::make_mut(&mut self.pure_fns).get_mut(&f.name) {
                                if pf.span == f.span {
                                    pf.ensures.extend(inferred_ens.clone());
                                }
                            }
                            if let Some(pov) = Arc::make_mut(&mut self.pure_fn_overloads).get_mut(&f.name) {
                                for cand in pov.iter_mut() {
                                    if cand.span == f.span {
                                        cand.ensures.extend(inferred_ens.clone());
                                    }
                                }
                            }
                            if has_lo && has_hi {
                                if let Some(sum) = self.fn_summaries.get_mut(&f.name) {
                                    sum.inferred_ret_interval =
                                        Some((abs.interval.min as i64, abs.interval.max as i64));
                                }
                            }
                        }
                    }
                }
            }
        } else if !saw_return {
            for ens in &f_canon.ensures {
                self.check_ensures(&f_canon, ens, None, &env, &smt_int_vars, &smt_premises, &var_types);
            }
        }
        // 6. Post-checking contracts: `@verify.checkfree` (E0622) and `@linear`/`@must_use` resource tokens (E0821)
        if !f.is_ghost {
            if is_checkfree {
                let is_flt_expr = |e: &Expr| -> bool {
                    let t = self.infer_expr_type(e, &var_types);
                    matches!(
                        self.resolve_base_type(&t),
                        TypeExpr::Named { name, .. } if matches!(name.as_str(), "Float" | "Float32" | "Float64")
                    )
                };
                let cf_diags = verify_checkfree_function(
                    f,
                    &self.proved_safe_indices,
                    &self.proved_no_overflow,
                    &self.proved_nonzero_divs,
                    &self.infallible_casts,
                    &is_flt_expr,
                );
                if cf_diags.is_empty() {
                    self.checkfree_verified_fns.insert(f.name.clone());
                    self.proofs.push(ProofRecord {
                        obligation: format!("@verify.checkfree zero-runtime-checks proof for `{}`", f.name),
                        tier: ProofTier::L0Fast,
                        span: f.span,
                    });
                } else {
                    self.diagnostics.extend(cf_diags);
                }
            }
            if !self.linear_records.is_empty() {
                let infer_linear_ty = |e: &Expr, lmap: &BTreeMap<String, String>| -> Option<String> {
                    match &e.kind {
                        ExprKind::RecordLit { name, .. } => Some(name.clone()),
                        ExprKind::Ident(v) => lmap.get(v).cloned().or_else(|| {
                            var_types
                                .get(v)
                                .and_then(|t| type_expr_to_linear_name(t, &self.linear_records))
                        }),
                        ExprKind::Try(inner) => {
                            let base = match &inner.kind {
                                ExprKind::Ident(v) => lmap.get(v).cloned(),
                                _ => {
                                    let t = self.infer_expr_type(inner, &var_types);
                                    type_expr_to_linear_name(&t, &self.linear_records)
                                }
                            }?;
                            base.strip_prefix("Result[")
                                .or_else(|| base.strip_prefix("Option["))
                                .and_then(|s| s.strip_suffix(']'))
                                .map(|s| s.to_string())
                        }
                        ExprKind::Call { callee, args } => {
                            match &callee.kind {
                                ExprKind::Ident(fnm) => {
                                    if (fnm == "Ok" || fnm == "Some") && args.len() == 1 {
                                        let arg_t = self.infer_expr_type(&args[0].value, &var_types);
                                        if let Some(an) = type_expr_to_linear_name(&arg_t, &self.linear_records) {
                                            if self.linear_records.contains(&an) {
                                                let wrap = if fnm == "Ok" { "Result" } else { "Option" };
                                                return Some(format!("{}[{}]", wrap, an));
                                            }
                                        }
                                    }
                                    self.all_fns.get(fnm).and_then(|fd| {
                                        fd.ret_ty
                                            .as_ref()
                                            .and_then(|rt| type_expr_to_linear_name(rt, &self.linear_records))
                                    })
                                }
                                ExprKind::Field { target, field } => {
                                    // Enum variant ctor `Result.Ok(tok)` / `Option.Some(tok)`
                                    if (field == "Ok" || field == "Some") && args.len() == 1 {
                                        let arg_t = self.infer_expr_type(&args[0].value, &var_types);
                                        if let Some(an) = type_expr_to_linear_name(&arg_t, &self.linear_records) {
                                            if self.linear_records.contains(&an) {
                                                let wrap = if field == "Ok" { "Result" } else { "Option" };
                                                return Some(format!("{}[{}]", wrap, an));
                                            }
                                        }
                                    }
                                    // Inherent method call `recv.method(...)` or assoc `Type.new(...)`
                                    let recv_name = match &target.kind {
                                        ExprKind::Ident(s) => lmap
                                            .get(s)
                                            .cloned()
                                            .or_else(|| {
                                                var_types.get(s).and_then(|t| {
                                                    type_expr_to_linear_name(t, &self.linear_records)
                                                })
                                            })
                                            .or_else(|| Some(s.clone())),
                                        _ => {
                                            let rt = self.infer_expr_type(target, &var_types);
                                            type_expr_to_linear_name(&rt, &self.linear_records)
                                        }
                                    };
                                    recv_name.and_then(|rty| {
                                        self.resolve_method_sig(&named_ty(&rty), field)
                                            .or_else(|| self.resolve_assoc_method_sig(&rty, field))
                                            .or_else(|| self.all_fns.get(&format!("{}::{}", rty, field)).cloned())
                                            .or_else(|| self.all_fns.get(&format!("{}.{}", rty, field)).cloned())
                                            .and_then(|fd| {
                                                fd.ret_ty.as_ref().and_then(|rt| {
                                                    type_expr_to_linear_name(rt, &self.linear_records)
                                                })
                                            })
                                    })
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                };
                let is_param_borrowing =
                    |call_expr: &Expr, param_idx: usize, lmap: &BTreeMap<String, String>| -> bool {
                        let ExprKind::Call { callee, .. } = &call_expr.kind else {
                            return false;
                        };
                        let fd_opt: Option<FnDecl> = match &callee.kind {
                            ExprKind::Ident(fnm) => self.all_fns.get(fnm).cloned(),
                            ExprKind::Field { target, field } => {
                                let rty = match &target.kind {
                                    ExprKind::Ident(s) => lmap
                                        .get(s)
                                        .cloned()
                                        .or_else(|| {
                                            var_types.get(s).and_then(|t| {
                                                type_expr_to_linear_name(t, &self.linear_records)
                                            })
                                        })
                                        .or_else(|| Some(s.clone())),
                                    _ => {
                                        let rt = self.infer_expr_type(target, &var_types);
                                        type_expr_to_linear_name(&rt, &self.linear_records)
                                    }
                                };
                                rty.and_then(|r| {
                                    self.resolve_method_sig(&named_ty(&r), field)
                                        .or_else(|| self.resolve_assoc_method_sig(&r, field))
                                        .or_else(|| self.all_fns.get(&format!("{}::{}", r, field)).cloned())
                                        .or_else(|| self.all_fns.get(&format!("{}.{}", r, field)).cloned())
                                })
                            }
                            _ => None,
                        };
                        let Some(fd) = fd_opt else {
                            return false;
                        };
                        if fd.attrs.iter().any(|a| a.name == "borrow") {
                            return true;
                        }
                        fd.params.get(param_idx).is_some_and(|p| p.is_inout)
                    };
                let lin_diags = verify_linear_tokens(
                    f,
                    &self.linear_records,
                    &infer_linear_ty,
                    &is_param_borrowing,
                );
                self.diagnostics.extend(lin_diags);
            }
            if crate::gpu_graph::has_kernel_attr(&f.attrs) {
                for p in &f.params { self.check_kernel_precision(f, &p.ty, p.span); }
                if let Some(ret) = &f.ret_ty { self.check_kernel_precision(f, ret, f.span); }
                let (k_diags, k_proofs) = crate::gpu_graph::verify_gpu_kernel_safety(f);
                self.diagnostics.extend(k_diags);
                self.proofs.extend(k_proofs);
            }
            if crate::gpu_graph::has_gpu_graph_attr(&f.attrs) {
                let (plan, g_diags, g_proofs) =
                    crate::gpu_graph::analyze_gpu_graph_fn(f, &self.all_fns);
                self.diagnostics.extend(g_diags);
                self.proofs.extend(g_proofs);
                self.gpu_graphs.push(plan);
            }
        }
        self.cur_type_params = prev_tp;
        self.cur_type_param_bounds = prev_bounds;
        self.in_unsafe = prev_unsafe;
        self.in_ghost = prev_ghost;
        self.cur_float_sorts = prev_floats;
        self.cur_bool_vars = prev_bools;
        self.cur_shadowed_consts = prev_shadowed_consts;
        self.cur_used_idents = prev_used_idents;
        self.cur_call_ret_syms = prev_call_ret_syms;
        self.cur_resolved_calls = prev_resolved_calls;
        self.cur_outer_mutable_vars = prev_outer_mutable_vars;
        self.cur_closure_mutated_vars = prev_closure_mutated_vars;
        self.cur_file_id = prev_file_id;
        self.ssa_counter = prev_ssa_counter;
    }

    fn check_block_effects(
        &mut self,
        blk: &Block,
        in_async: bool,
        in_pure: bool,
        no_heap: bool,
        fn_name: &str,
        inside_block_on: bool,
    ) {
        let saved_crit = self.in_critical_section;
        let mut lock_depth = 0usize;
        for s in &blk.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                    self.check_expr_effects(value, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Assign { value, .. } => {
                    self.check_expr_effects(value, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Return { value: Some(e), .. } => {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Expr { expr: e, .. } => {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    if is_lock_acquire_expr(e) {
                        lock_depth += 1;
                        if self.in_critical_section.is_none() {
                            self.in_critical_section = Some("mutex lock");
                        }
                    } else if is_lock_release_expr(e) {
                        lock_depth = lock_depth.saturating_sub(1);
                        if lock_depth == 0 {
                            self.in_critical_section = saved_crit;
                        }
                    }
                }
                Stmt::Assert { cond, .. } => {
                    self.check_expr_effects(cond, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Mutate { body, .. } => {
                    let prev = self.in_critical_section;
                    self.in_critical_section = Some("mutate");
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.in_critical_section = prev;
                }
                Stmt::Defer { body, .. } => {
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Ghost { .. } => {
                    // Ghost blocks are erased before codegen -> zero runtime effect or heap allocation!
                }
                Stmt::While { cond, body, .. } => {
                    self.check_expr_effects(cond, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::For { iter, body, .. } => {
                    self.check_expr_effects(iter, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                _ => {}
            }
        }
        if let Some(t) = &blk.tail {
            self.check_expr_effects(t, in_async, in_pure, no_heap, fn_name, inside_block_on);
        }
        self.in_critical_section = saved_crit;
    }

    fn check_expr_effects(
        &mut self,
        expr: &Expr,
        in_async: bool,
        in_pure: bool,
        no_heap: bool,
        fn_name: &str,
        inside_block_on: bool,
    ) {
        match &expr.kind {
            ExprKind::Await(inner) => {
                if let Some(crit) = self.in_critical_section {
                    self.diagnostics.push(Diagnostic {
                        code: "E0603".into(),
                        message: format!(
                            "cannot suspend with `await` inside `{}` critical section in `{}`",
                            crit, fn_name
                        ),
                        span: expr.span,
                        notes: vec![
                            "release locks or complete `mutate` before awaiting to prevent deadlocks and broken invariants".into(),
                        ],
                        counterexample: BTreeMap::new(),
                    });
                }
                if in_pure {
                    self.diagnostics.push(Diagnostic {
                        code: "E0602".into(),
                        message: format!("pure function `{}` cannot use `await`", fn_name),
                        span: expr.span,
                        notes: vec!["remove `pure` or move suspension to an `async fn`".into()],
                        counterexample: BTreeMap::new(),
                    });
                } else if !in_async {
                    self.diagnostics.push(Diagnostic {
                        code: "E0601".into(),
                        message: format!(
                            "async effect violation: `await` used inside synchronous function `{}`",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec![
                            "mark the enclosing function `async fn` or drive futures via `block_on(...)`".into(),
                        ],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_effects(inner, in_async, in_pure, no_heap, fn_name, true);
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: record allocation `{}`",
                            fn_name, name
                        ),
                        span: expr.span,
                        notes: vec!["functions annotated `@mem.no_heap` must stay strictly stack/register-only".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for (_, v) in fields {
                    self.check_expr_effects(v, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::List(elems) => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: heap list allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid dynamic `List` literals inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for e in elems {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::Str(_) => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: heap Text allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid dynamic `Text` allocations inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
            ExprKind::Call { callee, args } => {
                let is_block_on = matches!(&callee.kind, ExprKind::Ident(s) if s == "block_on" || s == "async_task");
                if let ExprKind::Ident(fname) = &callee.kind {
                    let is_overloaded_user_fn = self.fn_overloads.get(fname).is_some_and(|v| v.len() > 1);
                    if !is_overloaded_user_fn {
                        if self.async_fns.contains(fname) && !in_async && !inside_block_on {
                            self.diagnostics.push(Diagnostic {
                                code: "E0601".into(),
                                message: format!(
                                    "async effect violation: `{}` is `async` and cannot be called directly from sync fn `{}`",
                                    fname, fn_name
                                ),
                                span: expr.span,
                                notes: vec![format!("use `await {}(...)` inside an `async fn` or `block_on({}(...))`", fname, fname)],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        // Purity enforcement: `pure fn` cannot call impure user functions or impure OS syscalls!
                        if in_pure {
                            if let Some(target_fn) = self.all_fns.get(fname) {
                                let eff_params = target_fn.effect_params();
                                let decl_effs = target_fn.declared_effects();
                                let is_effect_poly_pure = !eff_params.is_empty()
                                    && decl_effs
                                        .iter()
                                        .all(|e| e == "pure" || eff_params.contains(e));
                                let has_impure_decl = decl_effs
                                    .iter()
                                    .any(|e| matches!(e.as_str(), "io" | "net" | "db" | "async"));
                                if has_impure_decl || (!target_fn.is_pure && !is_effect_poly_pure) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0610".into(),
                                        message: format!(
                                            "purity violation: `pure fn {}` cannot call non-pure function `{}`",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("mark `{}` as `pure fn`, make it effect-polymorphic `[effect E] / E`, or remove `pure` from `{}`", fname, fn_name)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            } else if let Some(b) = lookup_builtin(fname) {
                                if !b.is_pure {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0610".into(),
                                        message: format!(
                                            "purity violation: `pure fn {}` cannot call impure builtin/syscall `{}`",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec!["remove `pure` or move I/O effects out of pure functions".into()],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                        // `@mem.no_heap` enforcement on calls!
                        if no_heap {
                            if self.all_fns.contains_key(fname) {
                                if !self.no_heap_fns.contains(fname) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0701".into(),
                                        message: format!(
                                            "`@mem.no_heap` contract violated in `{}`: callee `{}` is not annotated `@mem.no_heap`",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("annotate `{}` with `@mem.no_heap` to call it from a no-alloc hot path", fname)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            } else if let Some(b) = lookup_builtin(fname) {
                                if b.allocates {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0701".into(),
                                        message: format!(
                                            "`@mem.no_heap` contract violated in `{}`: `{}(...)` allocates on the heap",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            } else if self.enum_variants.contains_key(fname) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0701".into(),
                                    message: format!(
                                        "`@mem.no_heap` contract violated in `{}`: enum allocation `{}(...)`",
                                        fn_name, fname
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                }
                if let ExprKind::Field { field, .. } = &callee.kind {
                    if no_heap && field == "parse" {
                        self.diagnostics.push(Diagnostic {
                            code: "E0701".into(),
                            message: format!(
                                "`@mem.no_heap` contract violated in `{}`: `.parse(...)` allocates a Result/Record",
                                fn_name
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                for a in args {
                    self.check_expr_effects(
                        &a.value,
                        in_async,
                        in_pure,
                        no_heap,
                        fn_name,
                        inside_block_on || is_block_on,
                    );
                }
            }
            ExprKind::Binary { op, left, right } => {
                if no_heap && matches!(op, BinOp::Concat) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: string concatenation `++` allocates on the heap",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_effects(left, in_async, in_pure, no_heap, fn_name, inside_block_on);
                self.check_expr_effects(right, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Unary { expr: inner, .. } => {
                self.check_expr_effects(inner, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.check_expr_effects(cond, in_async, in_pure, no_heap, fn_name, inside_block_on);
                self.check_block_effects(then_block, in_async, in_pure, no_heap, fn_name, inside_block_on);
                if let Some(eb) = else_branch {
                    self.check_expr_effects(eb, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_expr_effects(scrutinee, in_async, in_pure, no_heap, fn_name, inside_block_on);
                for a in arms {
                    self.check_expr_effects(&a.body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::Block(b) => {
                self.check_block_effects(b, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Tuple(elems) => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: heap tuple allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid tuple allocations inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for e in elems {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::TupleIndex { target, .. } | ExprKind::Try(target) => {
                self.check_expr_effects(target, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Range { start, end } => {
                self.check_expr_effects(start, in_async, in_pure, no_heap, fn_name, inside_block_on);
                self.check_expr_effects(end, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Lambda { body, .. } => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: closure allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid closures inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_effects(body, false, in_pure, no_heap, fn_name, false);
            }
            _ => {}
        }
    }

    fn push_elem_bounds_quantifier(
        var_name: &str,
        eabs: AbsInt,
        span: Span,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        if var_name.contains('.') {
            return;
        }
        let has_lo = eabs.interval.min > i64::MIN as i128 && eabs.interval.min <= i64::MAX as i128;
        let has_hi = eabs.interval.max < i64::MAX as i128 && eabs.interval.max >= i64::MIN as i128;
        if !has_lo && !has_hi {
            return;
        }
        let idx_expr = Expr {
            kind: ExprKind::Index {
                target: Box::new(Expr {
                    kind: ExprKind::Ident(var_name.to_string()),
                    span,
                }),
                index: Box::new(Expr {
                    kind: ExprKind::Ident("__q_elem_i".into()),
                    span,
                }),
            },
            span,
        };
        let lo_cond = if has_lo {
            Some(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(Expr {
                        kind: ExprKind::Int(eabs.interval.min as i64),
                        span,
                    }),
                    right: Box::new(idx_expr.clone()),
                },
                span,
            })
        } else {
            None
        };
        let hi_cond = if has_hi {
            Some(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(idx_expr),
                    right: Box::new(Expr {
                        kind: ExprKind::Int(eabs.interval.max as i64),
                        span,
                    }),
                },
                span,
            })
        } else {
            None
        };
        let body = match (lo_cond, hi_cond) {
            (Some(a), Some(b)) => Expr {
                kind: ExprKind::Binary {
                    op: BinOp::And,
                    left: Box::new(a),
                    right: Box::new(b),
                },
                span,
            },
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return,
        };
        let q = Expr {
            kind: ExprKind::Quantifier {
                is_forall: true,
                var: "__q_elem_i".into(),
                lo: Box::new(Expr { kind: ExprKind::Int(0), span }),
                hi: Box::new(Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(Expr { kind: ExprKind::Ident("len".into()), span }),
                        args: vec![CallArg {
                            name: None,
                            value: Expr {
                                kind: ExprKind::Ident(var_name.to_string()),
                                span,
                            },
                        }],
                    },
                    span,
                }),
                body: Box::new(body),
            },
            span,
        };
        smt_premises.push((q, BTreeMap::new()));
    }

    fn new_smt_query(&self) -> SmtQuery {
        SmtQuery::new(Arc::clone(&self.smt_pure_fns))
            .with_type_aliases(Arc::clone(&self.type_aliases))
            .with_pure_fn_overloads(Arc::clone(&self.smt_pure_overloads))
            .with_precomputed_sorts(
                Arc::clone(&self.smt_float_fns),
                Arc::clone(&self.smt_fn_param_sorts),
            )
    }

    fn float_scalar_of_ty(&self, ty: &TypeExpr) -> Option<ScalarKind> {
        let base = self.resolve_base_type(ty);
        if let TypeExpr::Named { name, .. } = base {
            if let Some(sk) = ScalarKind::from_name(&name) {
                if sk.is_float() {
                    return Some(sk);
                }
            }
        }
        None
    }

    fn assume_type_facts(
        &mut self,
        var_name: &str,
        ty: &TypeExpr,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        if let TypeExpr::Fn { ret: Some(r), .. } = ty {
            env.fn_var_ret_tys.insert(var_name.to_string(), (**r).clone());
            return;
        }
        if let TypeExpr::Array { elem, len, span } = ty {
            if var_name != "_" {
                let lk = format!("__len__{}", var_name.replace('.', "__"));
                let n = *len as i64;
                env.set_int(lk.clone(), AbsInt::exact(n as i128));
                smt_int_vars.insert(lk.clone());
                smt_premises.push((
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Eq,
                            left: Box::new(Expr { kind: ExprKind::Ident(lk), span: *span }),
                            right: Box::new(Expr { kind: ExprKind::Int(n), span: *span }),
                        },
                        span: *span,
                    },
                    BTreeMap::new(),
                ));
            }
            if let Some(eabs) = self.compute_elem_abs_int(elem, env) {
                env.elem_ints.insert(var_name.to_string(), eabs);
                Self::push_elem_bounds_quantifier(var_name, eabs, *span, smt_premises);
            }
            return;
        }
        if let TypeExpr::Named { name, args, span, .. } = ty {
            if name == "Bool" && args.is_empty() {
                if var_name != "_" {
                    self.cur_bool_vars.insert(var_name.to_string());
                }
                return;
            }
            if name == "List" && args.len() == 1 {
                if let Some(eabs) = self.compute_elem_abs_int(&args[0], env) {
                    env.elem_ints.insert(var_name.to_string(), eabs);
                    Self::push_elem_bounds_quantifier(var_name, eabs, *span, smt_premises);
                }
                return;
            }
            if let Some(sk) = ScalarKind::from_name(name) {
                if sk.is_int() {
                    if var_name != "_" {
                        smt_int_vars.insert(var_name.to_string());
                    }
                    if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                        if sk != ScalarKind::I64 {
                            env.set_int(
                                var_name,
                                AbsInt::top().refine_interval(Interval { min: lo, max: hi }),
                            );
                        }
                    }
                } else if sk.is_float() {
                    if var_name != "_" {
                        env.float_precisions.insert(var_name.to_string(), sk);
                        let fsort = if sk == ScalarKind::F32 {
                            crate::smt::SmtSort::Float32
                        } else {
                            crate::smt::SmtSort::Float64
                        };
                        self.cur_float_sorts.insert(var_name.to_string(), fsort);
                    }
                }
            } else if let Some(alias) = self.type_aliases.get(name).cloned() {
                self.assume_type_facts(var_name, &alias.base, env, smt_int_vars, smt_premises);
                let ty_args: &[TypeExpr] = match ty {
                    TypeExpr::Named { args, .. } => args.as_slice(),
                    _ => &[],
                };
                if let Some(pred) = instantiate_alias_predicate(&alias, ty_args) {
                    env.assume_expr(&pred, Some(var_name));
                    if self.is_float_ty(&alias.base) {
                        env.assume_float_expr(&pred, Some(var_name));
                    }
                    let mut subst = BTreeMap::new();
                    subst.insert("self".into(), var_name.to_string());
                    smt_premises.push((pred, subst));
                }
            } else if let Some(rec) = self.records.get(name).cloned() {
                let mut field_subst = BTreeMap::new();
                field_subst.insert("self".into(), var_name.to_string());
                for field in &rec.fields {
                    let fvar = format!("{}.{}", var_name, field.name);
                    field_subst.insert(field.name.clone(), fvar.clone());
                    self.assume_type_facts(&fvar, &field.ty, env, smt_int_vars, smt_premises);
                    if let Some(fpred) = &field.predicate {
                        let rewritten = substitute_field_idents(fpred, &rec.fields, var_name);
                        env.assume_expr(&rewritten, Some(&fvar));
                        let mut s = field_subst.clone();
                        s.insert("self".into(), fvar.clone());
                        smt_premises.push((fpred.clone(), s));
                    }
                }
                for wc in &rec.where_clauses {
                    let rewritten = substitute_field_idents(wc, &rec.fields, var_name);
                    env.assume_expr(&rewritten, Some(var_name));
                    smt_premises.push((wc.clone(), field_subst.clone()));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_block(
        &mut self,
        blk: &Block,
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &mut BTreeMap<String, TypeExpr>,
        mutable_vars: &mut BTreeSet<String>,
        active_mutate: &mut Option<String>,
        saw_return: &mut bool,
    ) -> Option<Expr> {
        let saved_outer_mut = self.cur_outer_mutable_vars.clone();
        self.cur_outer_mutable_vars = mutable_vars.clone();
        for stmt in &blk.stmts {
            self.cur_outer_mutable_vars = mutable_vars.clone();
            if !self.cur_closure_mutated_vars.is_empty() {
                let cmv = self.cur_closure_mutated_vars.clone();
                self.widen_mutated_targets(&cmv, env, smt_int_vars, smt_premises, var_types);
            }
            match stmt {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    let errors_before_value = self.diagnostics.len();
                    let call_ret_sym = if let ExprKind::Lambda { params, ret_ty, body } = &value.kind {
                        self.check_lambda(
                            params,
                            ret_ty.as_ref(),
                            body,
                            ty.as_ref(),
                            var_types,
                            value.span,
                        );
                        None
                    } else {
                        self.check_expr(
                            value,
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        self.cur_call_ret_syms
                            .get(&(value.span.start, value.span.end))
                            .cloned()
                    };
                    let inferred = self.infer_expr_type_expected(value, ty.as_ref(), var_types);
                    let effective_ty = if let Some(t) = ty {
                        self.check_dyn_type_valid(t, *span);
                        self.check_type_bounds(t, *span);
                        if let TypeExpr::Dyn { interface, .. } = t {
                            if !self.type_implements(&inferred, interface) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0505".into(),
                                    message: format!(
                                        "type `{}` does not implement interface `{}` required by `{}`",
                                        inferred.display_name(),
                                        interface,
                                        t.display_name()
                                    ),
                                    span: *span,
                                    notes: vec![format!("add `impl {} for {} {{ ... }}`", interface, inferred.display_name())],
                                    counterexample: BTreeMap::new(),
                                });
                            } else if !matches!(inferred, TypeExpr::Dyn { .. })
                                && cur_fn.attrs.iter().any(|a| a.name == "mem.no_heap")
                            {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0701".into(),
                                    message: format!(
                                        "`@mem.no_heap` contract violated in `{}`: boxing `{}` into `dyn {}` allocates",
                                        cur_fn.name,
                                        inferred.display_name(),
                                        interface
                                    ),
                                    span: *span,
                                    notes: vec!["use static generic parameter `[T Interface]` on `@mem.no_heap` paths".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else if !self.types_compatible(t, &inferred) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch in binding `{}`: expected `{}`, found `{}`",
                                    name,
                                    t.display_name(),
                                    inferred.display_name()
                                ),
                                span: *span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        self.check_expr_satisfies_type(
                            value,
                            t,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("binding `{}`", name),
                            *span,
                        );
                        t.clone()
                    } else {
                        inferred
                    };

                    if self.diagnostics.len() == errors_before_value && crate::gpu_graph::has_kernel_attr(&cur_fn.attrs) {
                        self.check_kernel_precision(cur_fn, &effective_ty, *span);
                    }

                    if call_ret_sym.is_some() {
                        self.cur_call_ret_syms
                            .remove(&(value.span.start, value.span.end));
                    }

                    // Discard binding `let _ = expr`: never declare `_` (reserved SMT-LIB2 keyword!).
                    // Call postconditions were already instantiated ONCE with a fresh isolated
                    // `__call_ret_*` symbol inside `check_expr(value)` -> `apply_call_postconditions`.
                    if name == "_" {
                        let _ = call_ret_sym;
                        continue;
                    }

                    let was_shadowed = var_types.contains_key(name);
                    let old_var_ty = var_types.get(name).cloned();
                    let target_fscalar = self.float_scalar_of_ty(&effective_ty);
                    // Evaluate RHS abstract facts BEFORE clearing shadowed outer `name` / `name.*`!
                    let pre_abs = env.eval_abs_int(value, None);
                    let pre_float_iv = env.eval_abs_float_with_prec(value, None, target_fscalar);
                    let pre_is_finite = env.eval_is_finite_with_prec(value, None, target_fscalar);
                    let mut val_refs = BTreeSet::new();
                    collect_expr_var_refs(value, &BTreeMap::new(), &mut val_refs);
                    let value_mentions_name = val_refs.contains(name);

                    // Snapshot record-literal / copied-record field facts BEFORE clearing shadowed `name.*`.
                    let pre_reclit_fields: Option<Vec<(String, TypeExpr, AbsInt, Option<(f64, f64)>, bool, Option<ScalarKind>, Option<(String, AbsInt, Vec<(String, String)>)>, Expr)>> =
                        if let ExprKind::RecordLit { name: rname, fields, .. } = &value.kind {
                            let rec_decl = self.records.get(rname).cloned();
                            let mut snap = Vec::with_capacity(fields.len());
                            for (fname, fexpr) in fields {
                                let fty = rec_decl
                                    .as_ref()
                                    .and_then(|r| r.fields.iter().find(|f| f.name == *fname))
                                    .map(|f| f.ty.clone())
                                    .unwrap_or_else(|| self.infer_expr_type(fexpr, var_types));
                                let fsk = self.float_scalar_of_ty(&fty);
                                let fabs = env.eval_abs_int(fexpr, None);
                                let fiv = env.eval_abs_float_with_prec(fexpr, None, fsk);
                                let ffin = env.eval_is_finite_with_prec(fexpr, None, fsk);
                                let fp_info = expr_simple_path(fexpr).map(|fp| {
                                    let src_lk = format!("__len__{}", fp.replace('.', "__"));
                                    let labs = env.get_int(&src_lk);
                                    let prods = env.product_lbs.get(&src_lk).cloned().unwrap_or_default();
                                    (fp, labs, prods)
                                });
                                snap.push((fname.clone(), fty, fabs, fiv, ffin, fsk, fp_info, fexpr.clone()));
                            }
                            Some(snap)
                        } else {
                            None
                        };
                    let pre_ident_rec_fields: Option<(String, Vec<(String, TypeExpr, AbsInt, Option<(f64, f64)>, bool, Option<ScalarKind>)>)> =
                        if let ExprKind::Ident(src) = &value.kind {
                            if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(&effective_ty) {
                                self.records.get(&rname).map(|rec| {
                                    let fs = rec
                                        .fields
                                        .iter()
                                        .map(|f| {
                                            let src_k = format!("{}.{}", src, f.name);
                                            let fabs = env.get_int(&src_k);
                                            let fiv = env.floats.get(&src_k).copied();
                                            let ffin = env.finite_floats.contains(&src_k);
                                            let fsk = self.float_scalar_of_ty(&f.ty);
                                            (f.name.clone(), f.ty.clone(), fabs, fiv, ffin, fsk)
                                        })
                                        .collect();
                                    (src.clone(), fs)
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let pre_list_filled_n: Option<AbsInt> = match &value.kind {
                        ExprKind::Call { callee, args }
                            if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "list_filled" || fnm == "bytes_filled")
                                && args.len() == 2 =>
                        {
                            Some(env.eval_abs_int(&args[0].value, None))
                        }
                        _ => None,
                    };

                    // When `let name = ...` shadows an existing binding in scope, wipe ALL old
                    // L0 facts (including dotted record fields `name.*`!) and stale SMT premises!
                    let mut rhs_for_smt = value.clone();
                    let mut allow_smt_bind_eq = true;
                    if was_shadowed {
                        env.remove_var_and_fields(name);
                        self.cur_float_sorts.remove(name);
                        self.cur_bool_vars.remove(name);
                        smt_int_vars.remove(name);
                        let dot_pfx = format!("{}.", name);
                        self.cur_float_sorts.retain(|k, _| !k.starts_with(&dot_pfx));
                        self.cur_bool_vars.retain(|k| !k.starts_with(&dot_pfx));
                        smt_int_vars.retain(|k| !k.starts_with(&dot_pfx));
                        let is_scalar_self_shadow = value_mentions_name
                            && self.expr_smt_encodable(value)
                            && old_var_ty.as_ref().is_some_and(|t| {
                                self.is_int_ty(t) || self.is_float_ty(t) || self.is_bool_ty(t)
                            });
                        if is_scalar_self_shadow {
                            let prev_name = self.fresh_internal_name(&format!("__ssa_{}", name));
                            if let Some(ot) = &old_var_ty {
                                if let Some(fsort) = self.float_sort_of_ty(ot) {
                                    self.cur_float_sorts.insert(prev_name.clone(), fsort);
                                } else if self.is_bool_ty(ot) {
                                    self.cur_bool_vars.insert(prev_name.clone());
                                } else {
                                    smt_int_vars.insert(prev_name.clone());
                                }
                            }
                            rename_ident_in_expr(&mut rhs_for_smt, name, &prev_name);
                            rename_ident_in_premises(smt_premises, name, &prev_name);
                        } else {
                            smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, name));
                            if value_mentions_name {
                                allow_smt_bind_eq = false;
                            }
                        }
                    }

                    var_types.insert(name.clone(), effective_ty.clone());
                    if *is_mut {
                        mutable_vars.insert(name.clone());
                    } else {
                        mutable_vars.remove(name);
                    }
                    self.assume_type_facts(name, &effective_ty, env, smt_int_vars, smt_premises);

                    // Propagate concrete RecordLit fields or copied Ident record fields into `env` & `smt_premises`!
                    if let Some(fields_snap) = pre_reclit_fields {
                        for (fname, fty, fabs, fiv, ffin, fsk, fp_info, fexpr) in fields_snap {
                            let fkey = format!("{}.{}", name, fname);
                            env.set_int(fkey.clone(), fabs);
                            if let Some(fsort) = self.float_sort_of_ty(&fty) {
                                self.cur_float_sorts.insert(fkey.clone(), fsort);
                                if let Some(sk) = fsk {
                                    env.float_precisions.insert(fkey.clone(), sk);
                                }
                                if let Some((lo, hi)) = fiv {
                                    env.set_float(fkey.clone(), lo, hi);
                                }
                                if ffin {
                                    env.finite_floats.insert(fkey.clone());
                                }
                            } else if self.is_bool_ty(&fty) {
                                self.cur_bool_vars.insert(fkey.clone());
                            } else if self.is_int_ty(&fty) {
                                smt_int_vars.insert(fkey.clone());
                            }
                            if let Some((fp, labs, prods)) = fp_info {
                                if !was_shadowed || !fp.starts_with(&format!("{}.", name)) && fp != *name {
                                    env.diffs.insert((fkey.clone(), fp.clone()), 0);
                                    env.diffs.insert((fp.clone(), fkey.clone()), 0);
                                    let dst_lk = format!("__len__{}__{}", name, fname);
                                    let src_lk = format!("__len__{}", fp.replace('.', "__"));
                                    env.set_int(dst_lk.clone(), labs);
                                    env.diffs.insert((dst_lk.clone(), src_lk.clone()), 0);
                                    env.diffs.insert((src_lk.clone(), dst_lk.clone()), 0);
                                    for (a, b) in prods {
                                        env.record_product_lb(dst_lk.clone(), a, b);
                                    }
                                    smt_int_vars.insert(dst_lk.clone());
                                    smt_premises.push((
                                        Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Eq,
                                                left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: fexpr.span }),
                                                right: Box::new(Expr { kind: ExprKind::Ident(src_lk), span: fexpr.span }),
                                            },
                                            span: fexpr.span,
                                        },
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if let ExprKind::List(elems) = &fexpr.kind {
                                let dst_lk = format!("__len__{}__{}", name, fname);
                                let n = elems.len() as i64;
                                env.set_int(dst_lk.clone(), AbsInt::exact(n as i128));
                                smt_int_vars.insert(dst_lk.clone());
                                smt_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: fexpr.span }),
                                            right: Box::new(Expr { kind: ExprKind::Int(n), span: fexpr.span }),
                                        },
                                        span: fexpr.span,
                                    },
                                    BTreeMap::new(),
                                ));
                            }
                            if allow_smt_bind_eq
                                && (self.is_int_ty(&fty) || self.is_float_ty(&fty) || self.is_bool_ty(&fty))
                                && self.expr_smt_encodable(&fexpr)
                            {
                                smt_premises.push((
                                    Self::make_bind_eq(fkey, fexpr.clone(), fexpr.span),
                                    BTreeMap::new(),
                                ));
                            }
                        }
                    } else if let Some((src, fields_snap)) = pre_ident_rec_fields {
                        for (fname, fty, fabs, fiv, ffin, fsk) in fields_snap {
                            let src_k = format!("{}.{}", src, fname);
                            let dst_k = format!("{}.{}", name, fname);
                            env.set_int(dst_k.clone(), fabs);
                            if let Some(fsort) = self.float_sort_of_ty(&fty) {
                                self.cur_float_sorts.insert(dst_k.clone(), fsort);
                                if let Some(sk) = fsk {
                                    env.float_precisions.insert(dst_k.clone(), sk);
                                }
                                if let Some((lo, hi)) = fiv {
                                    env.set_float(dst_k.clone(), lo, hi);
                                }
                                if ffin {
                                    env.finite_floats.insert(dst_k.clone());
                                }
                                if src != *name {
                                    smt_premises.push((
                                        Self::make_bind_eq(
                                            dst_k,
                                            Expr { kind: ExprKind::Ident(src_k), span: *span },
                                            *span,
                                        ),
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if self.is_bool_ty(&fty) {
                                self.cur_bool_vars.insert(dst_k.clone());
                                if src != *name {
                                    smt_premises.push((
                                        Self::make_bind_eq(
                                            dst_k,
                                            Expr { kind: ExprKind::Ident(src_k), span: *span },
                                            *span,
                                        ),
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if self.is_int_ty(&fty) {
                                smt_int_vars.insert(dst_k.clone());
                                if src != *name {
                                    smt_premises.push((
                                        Self::make_bind_eq(
                                            dst_k,
                                            Expr { kind: ExprKind::Ident(src_k), span: *span },
                                            *span,
                                        ),
                                        BTreeMap::new(),
                                    ));
                                }
                            }
                        }
                    }

                    // Preserve newly assumed refined type facts when `pre_abs` returns Top!
                    let existing = env.get_int(name);
                    let refined = AbsInt {
                        interval: existing.interval.intersect(pre_abs.interval),
                        cong: existing.cong.meet(pre_abs.cong),
                        non_zero: existing.non_zero || pre_abs.non_zero,
                    };
                    env.set_int(name.clone(), refined);
                    if let Some(fsort) = self.float_sort_of_ty(&effective_ty) {
                        self.cur_float_sorts.insert(name.clone(), fsort);
                        if let Some(sk) = target_fscalar {
                            env.float_precisions.insert(name.clone(), sk);
                        }
                        if let Some((lo, hi)) = pre_float_iv {
                            env.set_float(name.clone(), lo, hi);
                        }
                        if pre_is_finite {
                            env.finite_floats.insert(name.clone());
                        }
                        if allow_smt_bind_eq && self.expr_smt_encodable(&rhs_for_smt) {
                            smt_premises.push((
                                Self::make_bind_eq(name.clone(), rhs_for_smt.clone(), *span),
                                BTreeMap::new(),
                            ));
                        }
                    } else if self.is_bool_ty(&effective_ty) {
                        self.cur_bool_vars.insert(name.clone());
                        if allow_smt_bind_eq && self.expr_smt_encodable(&rhs_for_smt) {
                            smt_premises.push((
                                Self::make_bind_eq(name.clone(), rhs_for_smt.clone(), *span),
                                BTreeMap::new(),
                            ));
                        }
                    }
                    // Track symbolic List / Bytes lengths `__len__<name>` for bounds-check elimination!
                    self.track_let_list_length(
                        name,
                        value,
                        &effective_ty,
                        pre_list_filled_n,
                        *span,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                    );
                    // Transfer unified call postcondition return symbol (`__call_ret_*` -> `name`)
                    // instantiated ONCE during `check_expr(value)` -> `apply_call_postconditions`.
                    if let Some(crs) = call_ret_sym {
                        self.transfer_call_ret_sym(&crs, name, env, smt_int_vars, smt_premises);
                    }
                    if self.is_int_type_name(&effective_ty.display_name()) {
                        smt_int_vars.insert(name.clone());
                        if allow_smt_bind_eq && self.expr_smt_encodable(&rhs_for_smt) {
                            let eq = Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr {
                                        kind: ExprKind::Ident(name.clone()),
                                        span: *span,
                                    }),
                                    right: Box::new(rhs_for_smt.clone()),
                                },
                                span: *span,
                            };
                            smt_premises.push((eq, BTreeMap::new()));
                        } else {
                            // Bridge sound L0 domain bounds (e.g. `len(x) >= 0`, `byte_at in [-1, 255]`,
                            // callee `ensures` bounds) into L1 SMT premises.
                            if refined.interval.min > i64::MIN as i128
                                && refined.interval.min <= i64::MAX as i128
                            {
                                let ge = Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Ge,
                                        left: Box::new(Expr {
                                            kind: ExprKind::Ident(name.clone()),
                                            span: *span,
                                        }),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(refined.interval.min as i64),
                                            span: *span,
                                        }),
                                    },
                                    span: *span,
                                };
                                smt_premises.push((ge, BTreeMap::new()));
                            }
                            if refined.interval.max < i64::MAX as i128
                                && refined.interval.max >= i64::MIN as i128
                            {
                                let le = Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Le,
                                        left: Box::new(Expr {
                                            kind: ExprKind::Ident(name.clone()),
                                            span: *span,
                                        }),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(refined.interval.max as i64),
                                            span: *span,
                                        }),
                                    },
                                    span: *span,
                                };
                                smt_premises.push((le, BTreeMap::new()));
                            }
                        }
                        self.record_bitand_mask_bounds(
                            name,
                            &rhs_for_smt,
                            *span,
                            env,
                            smt_premises,
                        );
                    }
                }
                Stmt::Assert { cond, span } => {
                    self.check_expr(
                        cond,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    if self.in_ghost || cur_fn.is_ghost {
                        self.check_predicate_obligation(
                            cond,
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("ghost assertion in `{}`", cur_fn.name),
                            "E0434",
                            "E0434",
                            *span,
                        );
                    }
                    env.assume_expr(cond, None);
                    env.assume_float_expr(cond, None);
                    smt_premises.push((cond.clone(), BTreeMap::new()));
                }
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => {
                    self.check_expr(
                        value,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let assign_call_ret_sym = if matches!(op, AssignOp::Set) {
                        self.cur_call_ret_syms
                            .get(&(value.span.start, value.span.end))
                            .cloned()
                    } else {
                        None
                    };
                    match &target.kind {
                        ExprKind::Ident(vname) => {
                            if !mutable_vars.contains(vname) && var_types.contains_key(vname) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0203".into(),
                                    message: format!(
                                        "cannot assign to immutable binding `{}`",
                                        vname
                                    ),
                                    span: *span,
                                    notes: vec![format!("declare `{}` with `var` (or `inout` parameter) to mutate it", vname)],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            if let Some(expected_ty) = var_types.get(vname).cloned() {
                                let rhs_ty = self.infer_expr_type_expected(
                                    value,
                                    Some(&expected_ty),
                                    var_types,
                                );
                                if !self.types_compatible(&expected_ty, &rhs_ty) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0205".into(),
                                        message: format!(
                                            "type mismatch assigning to `{}`: expected `{}`, found `{}`",
                                            vname,
                                            expected_ty.display_name(),
                                            rhs_ty.display_name()
                                        ),
                                        span: *span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            let new_expr = match assign_op_to_binop(*op) {
                                None => value.clone(),
                                Some(bop) => {
                                    if matches!(bop, BinOp::Div) {
                                        let lhs_is_float = var_types
                                            .get(vname)
                                            .is_some_and(|t| self.is_float_ty(t));
                                        if !lhs_is_float {
                                            let denom = env.eval_abs_int(value, None);
                                            if !denom.non_zero {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0430".into(),
                                                    message: "potential division by zero in `/=`: denominator is not proved NonZero".into(),
                                                    span: *span,
                                                    notes: vec!["guard denominator with `if denom != 0`".into()],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                        }
                                    }
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: bop,
                                            left: Box::new(target.clone()),
                                            right: Box::new(value.clone()),
                                        },
                                        span: *span,
                                    }
                                }
                            };
                            if self.in_ghost && !cur_fn.is_ghost && var_types.contains_key(vname) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0702".into(),
                                    message: format!(
                                        "ghost block cannot mutate runtime variable `{}`",
                                        vname
                                    ),
                                    span: *span,
                                    notes: vec!["ghost blocks are erased at compile time and may only assert/prove facts or bind ghost locals".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            let expected_ty_opt = var_types.get(vname).cloned();
                            if let Some(expected_ty) = expected_ty_opt.as_ref() {
                                self.check_expr_satisfies_type(
                                    &new_expr,
                                    expected_ty,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    &format!("assignment to `{}`", vname),
                                    *span,
                                );
                            }
                            let v_fsk = expected_ty_opt
                                .as_ref()
                                .and_then(|t| self.float_scalar_of_ty(t));
                            let new_abs = env.eval_abs_int(&new_expr, None);
                            let new_float_iv = env.eval_abs_float_with_prec(&new_expr, None, v_fsk);
                            let new_is_finite = env.eval_is_finite_with_prec(&new_expr, None, v_fsk);
                            let old_list_len = env.get_int(&format!("__len__{}", vname));
                            // Snapshot new record-field facts if assigning `p = other` or `p = R { ... }`
                            let assign_rec_fields: Option<Vec<(String, TypeExpr, AbsInt, Option<(f64, f64)>, bool, Option<ScalarKind>, Option<Expr>)>> =
                                expected_ty_opt.as_ref().and_then(|ety| {
                                    let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(ety) else {
                                        return None;
                                    };
                                    let rec = self.records.get(&rname)?;
                                    match &new_expr.kind {
                                        ExprKind::Ident(src) => Some(
                                            rec.fields
                                                .iter()
                                                .map(|f| {
                                                    let src_k = format!("{}.{}", src, f.name);
                                                    let fsk = self.float_scalar_of_ty(&f.ty);
                                                    let fabs = env.get_int(&src_k);
                                                    let fiv = env.floats.get(&src_k).copied();
                                                    let ffin = env.finite_floats.contains(&src_k);
                                                    let rhs = if src != vname {
                                                        Some(Expr { kind: ExprKind::Ident(src_k), span: *span })
                                                    } else {
                                                        None
                                                    };
                                                    (f.name.clone(), f.ty.clone(), fabs, fiv, ffin, fsk, rhs)
                                                })
                                                .collect(),
                                        ),
                                        ExprKind::RecordLit { fields, .. } => Some(
                                            fields
                                                .iter()
                                                .map(|(fname, fexpr)| {
                                                    let fty = rec
                                                        .fields
                                                        .iter()
                                                        .find(|f| f.name == *fname)
                                                        .map(|f| f.ty.clone())
                                                        .unwrap_or_else(|| self.infer_expr_type(fexpr, var_types));
                                                    let fsk = self.float_scalar_of_ty(&fty);
                                                    let fabs = env.eval_abs_int(fexpr, None);
                                                    let fiv = env.eval_abs_float_with_prec(fexpr, None, fsk);
                                                    let ffin = env.eval_is_finite_with_prec(fexpr, None, fsk);
                                                    let mut frefs = BTreeSet::new();
                                                    collect_expr_var_refs(fexpr, &BTreeMap::new(), &mut frefs);
                                                    let rhs = if !frefs.contains(vname) && self.expr_smt_encodable(fexpr) {
                                                        Some(fexpr.clone())
                                                    } else {
                                                        None
                                                    };
                                                    (fname.clone(), fty, fabs, fiv, ffin, fsk, rhs)
                                                })
                                                .collect(),
                                        ),
                                        _ => None,
                                    }
                                });

                            // Wipe stale L0 facts for `vname` (and `vname.*`) BEFORE writing post-assignment facts!
                            // Without this, `var x = 1.0; x = y` leaves `x` in `finite_floats` and `floats`!
                            env.remove_var_and_fields(vname);
                            if let Some(sk) = v_fsk {
                                env.float_precisions.insert(vname.clone(), sk);
                            }
                            env.set_int(vname.clone(), new_abs);
                            if new_is_finite {
                                env.finite_floats.insert(vname.clone());
                            }
                            if let Some((lo, hi)) = new_float_iv {
                                env.set_float(vname.clone(), lo, hi);
                            }

                            // Update tracked `__len__<vname>` AND `__arr__<vname>` on `xs = push(xs, v)`!
                            if let ExprKind::Call { callee, args } = &new_expr.kind
                                && matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "push")
                                && args.len() == 2
                                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == vname)
                            {
                                let lk = format!("__len__{}", vname);
                                env.set_int(
                                    lk.clone(),
                                    AbsInt::top().refine_interval(old_list_len.interval.add(Interval::exact(1))),
                                );
                                let prev_l = self.fresh_internal_name(&format!("__ssa_{}", lk));
                                smt_int_vars.insert(lk.clone());
                                smt_int_vars.insert(prev_l.clone());
                                rename_ident_in_premises(smt_premises, &lk, &prev_l);
                                smt_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr { kind: ExprKind::Ident(lk.clone()), span: *span }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Binary {
                                                    op: BinOp::Add,
                                                    left: Box::new(Expr { kind: ExprKind::Ident(prev_l.clone()), span: *span }),
                                                    right: Box::new(Expr { kind: ExprKind::Int(1), span: *span }),
                                                },
                                                span: *span,
                                            }),
                                        },
                                        span: *span,
                                    },
                                    BTreeMap::new(),
                                ));
                                // Soundly advance `__arr__<vname>` via SSA store at index `prev_l`
                                // (or detach it from the old array when element is non-Int / non-SMT)
                                // so `xs = push(xs, v)` NEVER leaves a stale constant array at `xs[prev_l]`!
                                let ak = format!("__arr__{}", vname);
                                let prev_ak = self.fresh_internal_name(&format!("__arr__ssa_{}", vname));
                                rename_ident_in_premises(smt_premises, &ak, &prev_ak);
                                let push_val_ty = self.infer_expr_type(&args[1].value, var_types);
                                if self.is_int_ty(&push_val_ty) && self.expr_smt_encodable(&args[1].value) {
                                    let mut val_ren = args[1].value.clone();
                                    rename_ident_in_expr(&mut val_ren, &lk, &prev_l);
                                    rename_ident_in_expr(&mut val_ren, &ak, &prev_ak);
                                    smt_premises.push((
                                        Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Eq,
                                                left: Box::new(Expr { kind: ExprKind::Ident(ak), span: *span }),
                                                right: Box::new(Expr {
                                                    kind: ExprKind::Call {
                                                        callee: Box::new(Expr { kind: ExprKind::Ident("__smt_store".into()), span: *span }),
                                                        args: vec![
                                                            CallArg { name: None, value: Expr { kind: ExprKind::Ident(prev_ak), span: *span } },
                                                            CallArg { name: None, value: Expr { kind: ExprKind::Ident(prev_l), span: *span } },
                                                            CallArg { name: None, value: val_ren },
                                                        ],
                                                    },
                                                    span: *span,
                                                }),
                                            },
                                            span: *span,
                                        },
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if expected_ty_opt
                                .as_ref()
                                .is_some_and(|t| self.is_int_type_name(&t.display_name()) || self.is_float_ty(t) || self.is_bool_ty(t))
                                && self.expr_smt_encodable(&new_expr)
                            {
                                // Sound SSA renaming in `smt_premises`: preserves `old(x)` & loop inductive relations!
                                let prev_name = self.fresh_internal_name(&format!("__ssa_{}", vname));
                                if let Some(fsort) = expected_ty_opt.as_ref().and_then(|t| self.float_sort_of_ty(t)) {
                                    self.cur_float_sorts.insert(prev_name.clone(), fsort);
                                } else if expected_ty_opt.as_ref().is_some_and(|t| self.is_bool_ty(t)) {
                                    self.cur_bool_vars.insert(prev_name.clone());
                                    self.cur_bool_vars.insert(vname.clone());
                                } else {
                                    smt_int_vars.insert(prev_name.clone());
                                    smt_int_vars.insert(vname.clone());
                                }
                                let mut rhs_renamed = new_expr.clone();
                                rename_ident_in_expr(&mut rhs_renamed, vname, &prev_name);
                                rename_ident_in_premises(smt_premises, vname, &prev_name);
                                smt_premises.push((
                                    Self::make_bind_eq(vname.clone(), rhs_renamed.clone(), *span),
                                    BTreeMap::new(),
                                ));
                                self.record_bitand_mask_bounds(
                                    vname,
                                    &rhs_renamed,
                                    *span,
                                    env,
                                    smt_premises,
                                );
                                if let Some(crs) = assign_call_ret_sym {
                                    self.transfer_call_ret_sym(
                                        &crs,
                                        vname,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                    );
                                }
                            } else if let Some(crs) = assign_call_ret_sym {
                                let is_scalar_target = expected_ty_opt.as_ref().is_some_and(|t| {
                                    self.is_int_type_name(&t.display_name())
                                        || self.is_float_ty(t)
                                        || self.is_bool_ty(t)
                                });
                                if is_scalar_target {
                                    let prev_name =
                                        self.fresh_internal_name(&format!("__ssa_{}", vname));
                                    if let Some(fsort) = expected_ty_opt
                                        .as_ref()
                                        .and_then(|t| self.float_sort_of_ty(t))
                                    {
                                        self.cur_float_sorts.insert(prev_name.clone(), fsort);
                                    } else if expected_ty_opt
                                        .as_ref()
                                        .is_some_and(|t| self.is_bool_ty(t))
                                    {
                                        self.cur_bool_vars.insert(prev_name.clone());
                                        self.cur_bool_vars.insert(vname.clone());
                                    } else {
                                        smt_int_vars.insert(prev_name.clone());
                                        smt_int_vars.insert(vname.clone());
                                    }
                                    rename_ident_in_premises(smt_premises, vname, &prev_name);
                                } else {
                                    smt_premises
                                        .retain(|(p, s)| !premise_mentions_target(p, s, vname));
                                }
                                self.transfer_call_ret_sym(
                                    &crs,
                                    vname,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                );
                            } else {
                                // Fallback (including record/list assignment): drop ALL stale premises
                                // mentioning `vname`, `vname.*`, `__len__<vname>*`, `__arr__<vname>*`,
                                // then re-populate any new record fields!
                                smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, vname));
                                if let Some(rec_fields) = assign_rec_fields {
                                    for (fname, fty, fabs, fiv, ffin, fsk, rhs_opt) in rec_fields {
                                        let dst_k = format!("{}.{}", vname, fname);
                                        env.set_int(dst_k.clone(), fabs);
                                        if let Some(sk) = fsk {
                                            env.float_precisions.insert(dst_k.clone(), sk);
                                        }
                                        if ffin {
                                            env.finite_floats.insert(dst_k.clone());
                                        }
                                        if let Some((lo, hi)) = fiv {
                                            env.set_float(dst_k.clone(), lo, hi);
                                        }
                                        if let Some(rhs_e) = rhs_opt {
                                            if self.is_int_ty(&fty) || self.is_float_ty(&fty) || self.is_bool_ty(&fty) {
                                                smt_premises.push((
                                                    Self::make_bind_eq(dst_k, rhs_e, *span),
                                                    BTreeMap::new(),
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ExprKind::Field {
                            target: obj,
                            field,
                        } => {
                            if let ExprKind::Ident(var) = &obj.kind {
                                if !mutable_vars.contains(var) && var_types.contains_key(var) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0203".into(),
                                        message: format!(
                                            "cannot mutate field `{}.{}` on immutable binding `{}`",
                                            var, field, var
                                        ),
                                        span: *span,
                                        notes: vec![format!("declare `{}` with `var` or `inout`", var)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                                let is_inside_mutate = active_mutate.as_deref() == Some(var.as_str());
                                if let Some(ty) = var_types.get(var).cloned() {
                                    let rec_name = type_head_name(&self.resolve_base_type(&ty));
                                    if let Some(rec) = self.records.get(&rec_name).cloned() {
                                        let has_cross_inv = !rec.where_clauses.is_empty()
                                            || rec.fields.iter().any(|f| {
                                                f.predicate.is_some()
                                                    || self
                                                        .type_aliases
                                                        .get(&f.ty.display_name())
                                                        .is_some_and(|a| a.predicate.is_some())
                                            });
                                        if has_cross_inv && !is_inside_mutate {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0420".into(),
                                                message: format!(
                                                    "direct field mutation `{}.{}` on invariant record `{}` must be wrapped in `mutate {} {{ ... }}`",
                                                    var, field, rec_name, var
                                                ),
                                                span: *span,
                                                notes: vec![
                                                    "mutating one field directly could expose an intermediate invalid invariant state".into(),
                                                ],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                        let fkey = format!("{}.{}", var, field);
                                        let new_val_expr = match assign_op_to_binop(*op) {
                                            None => value.clone(),
                                            Some(bop) => Expr {
                                                kind: ExprKind::Binary {
                                                    op: bop,
                                                    left: Box::new(target.clone()),
                                                    right: Box::new(value.clone()),
                                                },
                                                span: *span,
                                            },
                                        };
                                        let field_decl = rec.fields.iter().find(|f| f.name == *field);
                                        let f_sk = field_decl.and_then(|f| self.float_scalar_of_ty(&f.ty));
                                        let new_abs = env.eval_abs_int(&new_val_expr, None);
                                        let new_float_iv = env.eval_abs_float_with_prec(&new_val_expr, None, f_sk);
                                        let new_is_finite = env.eval_is_finite_with_prec(&new_val_expr, None, f_sk);
                                        let new_list_lit_len: Option<i64> = match &new_val_expr.kind {
                                            ExprKind::List(elems) => Some(elems.len() as i64),
                                            _ => None,
                                        };
                                        // Wipe stale L0 facts for `fkey` (`p.v`, `__len__p__v`, `__arr__p__v`) BEFORE storing post-assignment facts!
                                        env.remove_var_and_fields(&fkey);
                                        if let Some(sk) = f_sk {
                                            env.float_precisions.insert(fkey.clone(), sk);
                                        }
                                        env.set_int(fkey.clone(), new_abs);
                                        if new_is_finite {
                                            env.finite_floats.insert(fkey.clone());
                                        }
                                        if let Some((lo, hi)) = new_float_iv {
                                            env.set_float(fkey.clone(), lo, hi);
                                        }
                                        let is_scalar_field = field_decl.is_some_and(|f| {
                                            self.is_int_ty(&f.ty) || self.is_float_ty(&f.ty) || self.is_bool_ty(&f.ty)
                                        });
                                        if is_scalar_field && self.expr_smt_encodable(&new_val_expr) {
                                            let prev_fkey = self.fresh_internal_name(&format!("__ssa_{}_{}", var, field));
                                            if let Some(fsort) = field_decl.and_then(|f| self.float_sort_of_ty(&f.ty)) {
                                                self.cur_float_sorts.insert(prev_fkey.clone(), fsort);
                                                self.cur_float_sorts.insert(fkey.clone(), fsort);
                                            } else if field_decl.is_some_and(|f| self.is_bool_ty(&f.ty)) {
                                                self.cur_bool_vars.insert(prev_fkey.clone());
                                                self.cur_bool_vars.insert(fkey.clone());
                                            } else {
                                                smt_int_vars.insert(prev_fkey.clone());
                                                smt_int_vars.insert(fkey.clone());
                                            }
                                            let mut rhs_renamed = new_val_expr.clone();
                                            rename_ident_in_expr(&mut rhs_renamed, &fkey, &prev_fkey);
                                            rename_ident_in_premises(smt_premises, &fkey, &prev_fkey);
                                            smt_premises.push((
                                                Self::make_bind_eq(fkey, rhs_renamed, *span),
                                                BTreeMap::new(),
                                            ));
                                        } else {
                                            smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, &fkey));
                                            if let Some(n) = new_list_lit_len {
                                                let dst_lk = format!("__len__{}__{}", var, field);
                                                env.set_int(dst_lk.clone(), AbsInt::exact(n as i128));
                                                smt_int_vars.insert(dst_lk.clone());
                                                smt_premises.push((
                                                    Expr {
                                                        kind: ExprKind::Binary {
                                                            op: BinOp::Eq,
                                                            left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: *span }),
                                                            right: Box::new(Expr { kind: ExprKind::Int(n), span: *span }),
                                                        },
                                                        span: *span,
                                                    },
                                                    BTreeMap::new(),
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ExprKind::Index {
                            target: list_expr,
                            index,
                        } => {
                            self.check_expr(
                                index,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                saw_return,
                            );
                            let root_var = match &list_expr.kind {
                                ExprKind::Ident(v) => Some(v.as_str()),
                                ExprKind::Field { target: obj, .. } => match &obj.kind {
                                    ExprKind::Ident(v) => Some(v.as_str()),
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some(v) = root_var {
                                if !mutable_vars.contains(v) && var_types.contains_key(v) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0203".into(),
                                        message: format!(
                                            "cannot assign to index of immutable binding `{}`",
                                            v
                                        ),
                                        span: *span,
                                        notes: vec![format!("declare `{}` with `var` or `inout`", v)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            let list_ty = self.resolve_base_type(&self.infer_expr_type(list_expr, var_types));
                            if let TypeExpr::Named { name: ln, args: la, .. } = list_ty {
                                if (ln == "List" || ln == "Bytes")
                                    && expr_simple_path(list_expr).is_some()
                                {
                                    let lpath = expr_simple_path(list_expr).unwrap();
                                    let idx_proved_in_bounds = if let Some(tier) = self
                                        .try_prove_list_index_in_bounds(
                                            list_expr,
                                            index,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                        )
                                    {
                                        self.proved_safe_indices.insert(target.span.start);
                                        self.proofs.push(ProofRecord {
                                            obligation: format!(
                                                "in-bounds index write `{}[...]`",
                                                lpath
                                            ),
                                            tier,
                                            span: target.span,
                                        });
                                        true
                                    } else {
                                        false
                                    };
                                    // Always advance/invalidate `__arr__<lpath_flat>` on ANY index write
                                    // (`xs[i] = v`, `xs[i] += v`, `p.xs[i] = v`, or non-SMT values) so
                                    // stale pre-write constant arrays can NEVER survive!
                                    let lpath_flat = lpath.replace('.', "__");
                                    let ak = format!("__arr__{}", lpath_flat);
                                    let lk = format!("__len__{}", lpath_flat);
                                    let prev_ak = self.fresh_internal_name(&format!("__arr__ssa_{}", lpath_flat));
                                    rename_ident_in_premises(smt_premises, &ak, &prev_ak);
                                    let store_val_ty = self.infer_expr_type(value, var_types);
                                    if matches!(op, AssignOp::DivSet) && self.is_int_ty(&store_val_ty) {
                                        let denom = env.eval_abs_int(value, None);
                                        if !denom.non_zero {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0430".into(),
                                                message: "potential division by zero in `/=`: denominator is not proved NonZero".into(),
                                                span: *span,
                                                notes: vec!["guard denominator with `if denom != 0`".into()],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    }
                                    let eff_val = match assign_op_to_binop(*op) {
                                        None => value.clone(),
                                        Some(bop) => Expr {
                                            kind: ExprKind::Binary {
                                                op: bop,
                                                left: Box::new(target.clone()),
                                                right: Box::new(value.clone()),
                                            },
                                            span: *span,
                                        },
                                    };
                                    if ln == "List"
                                        && self.is_int_ty(&store_val_ty)
                                        && self.expr_smt_encodable(index)
                                        && self.expr_smt_encodable(&eff_val)
                                    {
                                        let mut idx_ren = index.clone();
                                        let mut val_ren = eff_val;
                                        let idx_ok = rename_ident_in_expr_checked(&mut idx_ren, &ak, &prev_ak);
                                        let val_ok = rename_ident_in_expr_checked(&mut val_ren, &ak, &prev_ak);
                                        if idx_ok && val_ok {
                                            let store_expr = Expr {
                                                kind: ExprKind::Call {
                                                    callee: Box::new(Expr { kind: ExprKind::Ident("__smt_store".into()), span: *span }),
                                                    args: vec![
                                                        CallArg { name: None, value: Expr { kind: ExprKind::Ident(prev_ak.clone()), span: *span } },
                                                        CallArg { name: None, value: (*idx_ren).clone() },
                                                        CallArg { name: None, value: val_ren },
                                                    ],
                                                },
                                                span: *span,
                                            };
                                            // Only emit unconditional `(store prev_ak idx val)` when bounds
                                            // are statically proved; otherwise model runtime OOB no-op
                                            // `(ite (and (>= idx 0) (< idx __len__xs)) (store ...) prev_ak)`.
                                            let next_arr_expr = if idx_proved_in_bounds {
                                                store_expr
                                            } else {
                                                let in_bounds_cond = Expr {
                                                    kind: ExprKind::Binary {
                                                        op: BinOp::And,
                                                        left: Box::new(Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Ge,
                                                                left: Box::new((*idx_ren).clone()),
                                                                right: Box::new(Expr { kind: ExprKind::Int(0), span: *span }),
                                                            },
                                                            span: *span,
                                                        }),
                                                        right: Box::new(Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Lt,
                                                                left: Box::new(*idx_ren),
                                                                right: Box::new(Expr { kind: ExprKind::Ident(lk), span: *span }),
                                                            },
                                                            span: *span,
                                                        }),
                                                    },
                                                    span: *span,
                                                };
                                                Expr {
                                                    kind: ExprKind::If {
                                                        cond: Box::new(in_bounds_cond),
                                                        then_block: Block {
                                                            stmts: Vec::new(),
                                                            tail: Some(Box::new(store_expr)),
                                                            span: *span,
                                                        },
                                                        else_branch: Some(Box::new(Expr {
                                                            kind: ExprKind::Ident(prev_ak),
                                                            span: *span,
                                                        })),
                                                    },
                                                    span: *span,
                                                }
                                            };
                                            smt_premises.push((
                                                Expr {
                                                    kind: ExprKind::Binary {
                                                        op: BinOp::Eq,
                                                        left: Box::new(Expr { kind: ExprKind::Ident(ak), span: *span }),
                                                        right: Box::new(next_arr_expr),
                                                    },
                                                    span: *span,
                                                },
                                                BTreeMap::new(),
                                            ));
                                        }
                                    }
                                }
                                if ln == "List" && la.len() == 1 {
                                    let rhs_ty = self.infer_expr_type(value, var_types);
                                    if let TypeExpr::Dyn { interface, .. } = &la[0] {
                                        if !self.type_implements(&rhs_ty, interface) {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0505".into(),
                                                message: format!(
                                                    "cannot assign `{}` into `List[dyn {}]`: `{}` does not implement `{}`",
                                                    rhs_ty.display_name(),
                                                    interface,
                                                    rhs_ty.display_name(),
                                                    interface
                                                ),
                                                span: *span,
                                                notes: vec![],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    } else if !self.types_compatible(&la[0], &rhs_ty) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0205".into(),
                                            message: format!(
                                                "type mismatch assigning to list element: expected `{}`, found `{}`",
                                                la[0].display_name(),
                                                rhs_ty.display_name()
                                            ),
                                            span: *span,
                                            notes: vec![],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Stmt::Mutate { target, body, span } => {
                    let pre_mutate_premises = smt_premises.clone();
                    let prev = active_mutate.replace(target.clone());
                    let _ = self.check_block(
                        body,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    *active_mutate = prev;

                    if let Some(ty) = var_types.get(target).cloned() {
                        let rec_name = type_head_name(&self.resolve_base_type(&ty));
                        if let Some(rec) = self.records.get(&rec_name).cloned() {
                            self.verify_record_invariants_after_mutate(
                                target,
                                &rec,
                                body,
                                env,
                                smt_int_vars,
                                &pre_mutate_premises,
                                *span,
                            );
                        }
                    }
                }
                Stmt::While {
                    cond,
                    invariants,
                    decreases,
                    body,
                    ..
                } => {
                    // 1. Base Case: BEFORE widening loop-mutated variables, prove every `invariant` holds on loop entry!
                    for inv in invariants {
                        self.check_predicate_obligation(
                            inv,
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("while invariant (base case) in `{}`", cur_fn.name),
                            "E0431",
                            "E0431",
                            inv.span,
                        );
                    }

                    // 1b. Sound Canonical Counting Loop Auto-Invariant Synthesis (`0 <= i && i <= bound`):
                    // Automatically infers sound invariants for canonical loops like `var i = 0; while i < n { ...; i += 1 }`
                    // BEFORE widening mutated variables, so `@verify.checkfree` and bounds-check elision work effortlessly!
                    let mut cond_muts = BTreeSet::new();
                    self.collect_mutated_targets_in_expr(cond, var_types, &mut cond_muts);
                    let mut mutated = cond_muts.clone();
                    self.collect_mutated_targets_in_block(body, var_types, &mut mutated);
                    let auto_invariants = if cond_muts.is_empty() {
                        self.synthesize_canonical_loop_invariants(cond, body, &mutated, env)
                    } else {
                        Vec::new()
                    };

                    // 2. Soundly widen variables mutated inside cond & body BEFORE checking cond & body!
                    // Check `cond` in a cloned environment so any side effect in `cond` cannot
                    // re-establish a stale constant in post-loop `env` when `body` also mutates it!
                    self.widen_mutated_targets(&mutated, env, smt_int_vars, smt_premises, var_types);
                    let mut body_env = env.clone();
                    let mut body_vars = smt_int_vars.clone();
                    let mut body_premises = smt_premises.clone();
                    let mut body_types = var_types.clone();
                    let mut body_mut = mutable_vars.clone();
                    self.check_expr(
                        cond,
                        cur_fn,
                        &mut body_env,
                        &mut body_vars,
                        &mut body_premises,
                        &body_types,
                        &body_mut,
                        active_mutate,
                        saw_return,
                    );

                    // 3. Inductive Hypothesis: inside body, assume `invariants`, sound `auto_invariants`, AND `cond`.
                    body_env.assume_expr(cond, None);
                    if self.expr_smt_encodable(cond) {
                        body_premises.push((cond.clone(), BTreeMap::new()));
                    }
                    for inv in invariants.iter().chain(auto_invariants.iter()) {
                        body_env.assume_expr(inv, None);
                        body_env.assume_float_expr(inv, None);
                        body_premises.push((inv.clone(), BTreeMap::new()));
                    }

                    // 4. Termination (`decreases`): prove `measure >= 0` at body entry and snapshot `__dec_entry`.
                    let dec_entry_name = if let Some(dec) = decreases {
                        let ge0 = Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Ge,
                                left: Box::new(dec.clone()),
                                right: Box::new(Expr { kind: ExprKind::Int(0), span: dec.span }),
                            },
                            span: dec.span,
                        };
                        self.check_predicate_obligation(
                            &ge0,
                            None,
                            &body_env,
                            &body_vars,
                            &body_premises,
                            &format!("while `decreases` measure >= 0 in `{}`", cur_fn.name),
                            "E0433",
                            "E0433",
                            dec.span,
                        );
                        let dname = self.fresh_internal_name("__dec_entry");
                        body_vars.insert(dname.clone());
                        body_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr { kind: ExprKind::Ident(dname.clone()), span: dec.span }),
                                    right: Box::new(dec.clone()),
                                },
                                span: dec.span,
                            },
                            BTreeMap::new(),
                        ));
                        Some(dname)
                    } else {
                        None
                    };

                    let mut body_saw_return = false;
                    if let Some(btail) = self.check_block(
                        body,
                        cur_fn,
                        &mut body_env,
                        &mut body_vars,
                        &mut body_premises,
                        &mut body_types,
                        &mut body_mut,
                        active_mutate,
                        &mut body_saw_return,
                    ) {
                        self.check_unused_must_use_expr(&btail, &cur_fn.name, &body_types, btail.span);
                    }

                    // 5. Inductive Step & Termination Decrease at end of loop body!
                    if !block_always_diverges(body) {
                        for inv in invariants {
                            self.check_predicate_obligation(
                                inv,
                                None,
                                &body_env,
                                &body_vars,
                                &body_premises,
                                &format!("while invariant (inductive step) in `{}`", cur_fn.name),
                                "E0432",
                                "E0432",
                                inv.span,
                            );
                        }
                        if let (Some(dec), Some(dname)) = (decreases, dec_entry_name) {
                            let strictly_dec = Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::And,
                                    left: Box::new(Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Ge,
                                            left: Box::new(dec.clone()),
                                            right: Box::new(Expr { kind: ExprKind::Int(0), span: dec.span }),
                                        },
                                        span: dec.span,
                                    }),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Lt,
                                            left: Box::new(dec.clone()),
                                            right: Box::new(Expr { kind: ExprKind::Ident(dname), span: dec.span }),
                                        },
                                        span: dec.span,
                                    }),
                                },
                                span: dec.span,
                            };
                            self.check_predicate_obligation(
                                &strictly_dec,
                                None,
                                &body_env,
                                &body_vars,
                                &body_premises,
                                &format!("while `decreases` strictly decreases in `{}`", cur_fn.name),
                                "E0433",
                                "E0433",
                                dec.span,
                            );
                        }
                    }

                    // 6. Post-Loop Exit Propagation: assume all proved `invariants` & `auto_invariants`, plus `!cond` if no `break`!
                    for inv in invariants.iter().chain(auto_invariants.iter()) {
                        env.assume_expr(inv, None);
                        env.assume_float_expr(inv, None);
                        smt_premises.push((inv.clone(), BTreeMap::new()));
                    }
                    if (!invariants.is_empty() || !auto_invariants.is_empty()) && !block_contains_break(body) {
                        let neg_cond = Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: Box::new(cond.clone()),
                            },
                            span: cond.span,
                        };
                        env.assume_expr(&neg_cond, None);
                        smt_premises.push((neg_cond, BTreeMap::new()));
                    }
                }
                Stmt::Expr { expr, is_discard, span } => {
                    self.check_expr(
                        expr,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    if !*is_discard {
                        self.check_unused_must_use_expr(expr, &cur_fn.name, var_types, *span);
                    }
                    // Flow-sensitive continuation narrowing: if `if cond { ... return/break/continue }`
                    // has no `else`, then execution reaching the next statement guarantees `!cond`!
                    if let ExprKind::If {
                        cond,
                        then_block,
                        else_branch: None,
                    } = &expr.kind
                    {
                        if block_always_diverges(then_block) {
                            let neg = Expr {
                                kind: ExprKind::Unary {
                                    op: UnOp::Not,
                                    expr: cond.clone(),
                                },
                                span: cond.span,
                            };
                            env.assume_expr(&neg, None);
                            smt_premises.push((neg, BTreeMap::new()));
                        }
                    }
                }
                Stmt::Return { value, span } => {
                    *saw_return = true;
                    if let Some(e) = value {
                        if let ExprKind::Lambda { params, ret_ty, body } = &e.kind {
                            self.check_lambda(
                                params,
                                ret_ty.as_ref(),
                                body,
                                cur_fn.ret_ty.as_ref(),
                                var_types,
                                e.span,
                            );
                        } else {
                            self.check_expr(
                                e,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                saw_return,
                            );
                        }
                        if let Some(ret_ty) = &cur_fn.ret_ty {
                            let actual_ty = self.infer_expr_type_expected(e, Some(ret_ty), var_types);
                            if !self.types_compatible(ret_ty, &actual_ty) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "return type mismatch in `{}`: expected `{}`, found `{}`",
                                        cur_fn.name,
                                        ret_ty.display_name(),
                                        actual_ty.display_name()
                                    ),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            self.check_expr_satisfies_type(
                                e,
                                ret_ty,
                                env,
                                smt_int_vars,
                                smt_premises,
                                &format!("return value of `{}`", cur_fn.name),
                                e.span,
                            );
                        }
                        for ens in &cur_fn.ensures {
                            self.check_ensures(cur_fn, ens, Some(e), env, smt_int_vars, smt_premises, var_types);
                        }
                    }
                }
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    self.check_expr(
                        value,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let inferred = self.infer_expr_type(value, var_types);
                    let effective_ty = if let Some(t) = ty {
                        self.check_dyn_type_valid(t, *span);
                        self.check_type_bounds(t, *span);
                        if !self.types_compatible(t, &inferred) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch in tuple binding: expected `{}`, found `{}`",
                                    t.display_name(),
                                    inferred.display_name()
                                ),
                                span: *span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        t.clone()
                    } else {
                        inferred
                    };
                    let base = self.resolve_base_type(&effective_ty);
                    match base {
                        TypeExpr::Tuple(elems, _) => {
                            if elems.len() != names.len() {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "tuple destructuring arity mismatch: expected {} element(s), found {}",
                                        elems.len(),
                                        names.len()
                                    ),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            for (i, n) in names.iter().enumerate() {
                                if n == "_" {
                                    continue;
                                }
                                let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                var_types.insert(n.clone(), ety.clone());
                                if *is_mut {
                                    mutable_vars.insert(n.clone());
                                } else {
                                    mutable_vars.remove(n);
                                }
                                self.assume_type_facts(n, &ety, env, smt_int_vars, smt_premises);
                            }
                        }
                        TypeExpr::Named { ref name, .. } if name == "Any" => {
                            for n in names {
                                if n != "_" {
                                    var_types.insert(n.clone(), named_ty("Any"));
                                    if *is_mut {
                                        mutable_vars.insert(n.clone());
                                    } else {
                                        mutable_vars.remove(n);
                                    }
                                }
                            }
                        }
                        other => {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot destructure non-tuple type `{}`",
                                    other.display_name()
                                ),
                                span: *span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
                Stmt::For {
                    binding,
                    iter,
                    body,
                    span,
                } => {
                    // 1. Check the once-evaluated `iter` expression FIRST in the pre-loop environment,
                    // BEFORE widening variables mutated by `body`, so mutations inside `iter`
                    // (e.g. `for i in { x = 1.0; 0..n } { x = y }`) are properly widened for both
                    // loop entry and post-loop exit!
                    self.check_expr(
                        iter,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let iter_ty = self.resolve_base_type(&self.infer_expr_type(iter, var_types));
                    // Pre-compute loop-body variable types including `binding` so method calls on
                    // the loop element receiver resolve `inout` arguments accurately.
                    let mut mut_scan_types = var_types.clone();
                    match (&iter_ty, binding) {
                        (TypeExpr::Named { name, .. }, ForBinding::Ident(v))
                            if name == "Range" && v != "_" =>
                        {
                            mut_scan_types.insert(v.clone(), named_ty("Int"));
                        }
                        (TypeExpr::Array { elem, .. }, ForBinding::Ident(v)) if v != "_" => {
                            mut_scan_types.insert(v.clone(), (**elem).clone());
                        }
                        (TypeExpr::Named { name, args, .. }, ForBinding::Ident(v))
                            if name == "List" && args.len() == 1 && v != "_" =>
                        {
                            mut_scan_types.insert(v.clone(), args[0].clone());
                        }
                        _ => {
                            if let Some(elem_ty) = self.resolve_iterator_elem_ty(&iter_ty) {
                                match binding {
                                    ForBinding::Ident(v) if v != "_" => {
                                        mut_scan_types.insert(v.clone(), elem_ty);
                                    }
                                    ForBinding::Tuple(names) => {
                                        if let TypeExpr::Tuple(elems, _) = self.resolve_base_type(&elem_ty) {
                                            for (i, n) in names.iter().enumerate() {
                                                if n != "_" {
                                                    if let Some(et) = elems.get(i) {
                                                        mut_scan_types.insert(n.clone(), et.clone());
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    let mut mutated = BTreeSet::new();
                    self.collect_mutated_targets_in_block(body, &mut_scan_types, &mut mutated);
                    // Snapshot pre-loop range endpoints if `body` mutates any variable mentioned
                    // in `start` or `end` (so `i < end` never conflates entry bound with mutated `end`).
                    let range_bounds_snap: Option<(Expr, Expr, AbsInt, AbsInt)> =
                        if let ExprKind::Range { start, end } = &iter.kind {
                            let start_abs = env.eval_abs_int(start, None);
                            let end_abs = env.eval_abs_int(end, None);
                            let start_mutated = mutated
                                .iter()
                                .any(|mv| premise_mentions_target(start, &BTreeMap::new(), mv));
                            let end_mutated = mutated
                                .iter()
                                .any(|mv| premise_mentions_target(end, &BTreeMap::new(), mv));
                            let eff_start = if start_mutated {
                                let lo_sym = self.fresh_internal_name("__for_lo");
                                Expr { kind: ExprKind::Ident(lo_sym), span: start.span }
                            } else {
                                (**start).clone()
                            };
                            let eff_end = if end_mutated {
                                let hi_sym = self.fresh_internal_name("__for_hi");
                                Expr { kind: ExprKind::Ident(hi_sym), span: end.span }
                            } else {
                                (**end).clone()
                            };
                            Some((eff_start, eff_end, start_abs, end_abs))
                        } else {
                            None
                        };
                    // 2. Now soundly widen all targets mutated inside `body` for both loop entry and post-loop exit!
                    self.widen_mutated_targets(&mutated, env, smt_int_vars, smt_premises, var_types);
                    let mut body_env = env.clone();
                    let mut body_vars = smt_int_vars.clone();
                    let mut body_premises = smt_premises.clone();
                    let mut body_types = var_types.clone();
                    let mut body_mut = mutable_vars.clone();

                    match &iter_ty {
                        TypeExpr::Named { name, args, .. } if name == "Range" => match binding {
                            ForBinding::Ident(v) => {
                                if v != "_" {
                                    body_types.insert(v.clone(), named_ty("Int"));
                                    body_mut.remove(v);
                                    body_vars.insert(v.clone());
                                    if let Some((eff_start, eff_end, start_abs, end_abs)) =
                                        range_bounds_snap
                                    {
                                        if let ExprKind::Ident(ref s) = eff_start.kind {
                                            if s.starts_with("__for_lo_") {
                                                body_env.set_int(s.clone(), start_abs);
                                                body_vars.insert(s.clone());
                                            }
                                        }
                                        if let ExprKind::Ident(ref s) = eff_end.kind {
                                            if s.starts_with("__for_hi_") {
                                                body_env.set_int(s.clone(), end_abs);
                                                body_vars.insert(s.clone());
                                            }
                                        }
                                        let ge = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Ge,
                                                left: Box::new(Expr {
                                                    kind: ExprKind::Ident(v.clone()),
                                                    span: *span,
                                                }),
                                                right: Box::new(eff_start),
                                            },
                                            span: *span,
                                        };
                                        let lt = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Lt,
                                                left: Box::new(Expr {
                                                    kind: ExprKind::Ident(v.clone()),
                                                    span: *span,
                                                }),
                                                right: Box::new(eff_end),
                                            },
                                            span: *span,
                                        };
                                        body_env.assume_expr(&ge, None);
                                        body_env.assume_expr(&lt, None);
                                        body_premises.push((ge, BTreeMap::new()));
                                        body_premises.push((lt, BTreeMap::new()));
                                    }
                                }
                            }
                            ForBinding::Tuple(_) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: "cannot destructure `Int` range item as tuple in `for` loop".into(),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        },
                        TypeExpr::Array { elem, .. } => match binding {
                            ForBinding::Ident(v) => {
                                if v != "_" {
                                    let ety: TypeExpr = (**elem).clone();
                                    body_types.insert(v.clone(), ety.clone());
                                    body_mut.remove(v);
                                    self.assume_type_facts(
                                        v,
                                        &ety,
                                        &mut body_env,
                                        &mut body_vars,
                                        &mut body_premises,
                                    );
                                }
                            }
                            ForBinding::Tuple(_) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: "tuple destructuring in `for` over fixed array requires tuple elements".into(),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        },
                        TypeExpr::Named { name, args, .. } if name == "List" => {
                            let elem_ty = args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                            match binding {
                                ForBinding::Ident(v) => {
                                    if v != "_" {
                                        body_types.insert(v.clone(), elem_ty.clone());
                                        body_mut.remove(v);
                                        self.assume_type_facts(
                                            v,
                                            &elem_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                }
                                ForBinding::Tuple(names) => {
                                    let eb = self.resolve_base_type(&elem_ty);
                                    match eb {
                                        TypeExpr::Tuple(elems, _) => {
                                            if elems.len() != names.len() {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0205".into(),
                                                    message: format!(
                                                        "for-loop tuple pattern expects {} element(s), found {}",
                                                        elems.len(),
                                                        names.len()
                                                    ),
                                                    span: *span,
                                                    notes: vec![],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                            for (i, n) in names.iter().enumerate() {
                                                if n != "_" {
                                                    let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                                    body_types.insert(n.clone(), ety.clone());
                                                    body_mut.remove(n);
                                                    self.assume_type_facts(
                                                        n,
                                                        &ety,
                                                        &mut body_env,
                                                        &mut body_vars,
                                                        &mut body_premises,
                                                    );
                                                }
                                            }
                                        }
                                        TypeExpr::Named { ref name, .. } if name == "Any" => {
                                            for n in names {
                                                if n != "_" {
                                                    body_types.insert(n.clone(), named_ty("Any"));
                                                    body_mut.remove(n);
                                                }
                                            }
                                        }
                                        other => {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0205".into(),
                                                message: format!(
                                                    "cannot destructure list element `{}` as tuple in `for` loop",
                                                    other.display_name()
                                                ),
                                                span: *span,
                                                notes: vec![],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        TypeExpr::Named { name, args, .. } if name == "Map" => {
                            let k_ty = args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                            let v_ty = args.get(1).cloned().unwrap_or_else(|| named_ty("Any"));
                            match binding {
                                ForBinding::Tuple(names) if names.len() == 2 => {
                                    if names[0] != "_" {
                                        body_types.insert(names[0].clone(), k_ty.clone());
                                        body_mut.remove(&names[0]);
                                        self.assume_type_facts(
                                            &names[0],
                                            &k_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                    if names[1] != "_" {
                                        body_types.insert(names[1].clone(), v_ty.clone());
                                        body_mut.remove(&names[1]);
                                        self.assume_type_facts(
                                            &names[1],
                                            &v_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                }
                                ForBinding::Ident(k) => {
                                    if k != "_" {
                                        body_types.insert(k.clone(), k_ty.clone());
                                        body_mut.remove(k);
                                        self.assume_type_facts(
                                            k,
                                            &k_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                }
                                _ => {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0205".into(),
                                        message: "`for` over `Map` expects `for (k, v) in m` or `for k in m`".into(),
                                        span: *span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                        TypeExpr::Named { name, .. } if name == "Any" => match binding {
                            ForBinding::Ident(v) => {
                                if v != "_" {
                                    body_types.insert(v.clone(), named_ty("Any"));
                                    body_mut.remove(v);
                                }
                            }
                            ForBinding::Tuple(names) => {
                                for n in names {
                                    if n != "_" {
                                        body_types.insert(n.clone(), named_ty("Any"));
                                        body_mut.remove(n);
                                    }
                                }
                            }
                        },
                        other => {
                            if let Some(elem_ty) = self.resolve_iterator_elem_ty(other) {
                                match binding {
                                    ForBinding::Ident(v) => {
                                        if v != "_" {
                                            body_types.insert(v.clone(), elem_ty.clone());
                                            body_mut.remove(v);
                                            self.assume_type_facts(
                                                v,
                                                &elem_ty,
                                                &mut body_env,
                                                &mut body_vars,
                                                &mut body_premises,
                                            );
                                        }
                                    }
                                    ForBinding::Tuple(names) => {
                                        let eb = self.resolve_base_type(&elem_ty);
                                        match eb {
                                            TypeExpr::Tuple(elems, _) => {
                                                if elems.len() != names.len() {
                                                    self.diagnostics.push(Diagnostic {
                                                        code: "E0205".into(),
                                                        message: format!(
                                                            "for-loop tuple pattern expects {} element(s), found {}",
                                                            elems.len(),
                                                            names.len()
                                                        ),
                                                        span: *span,
                                                        notes: vec![],
                                                        counterexample: BTreeMap::new(),
                                                    });
                                                }
                                                for (i, n) in names.iter().enumerate() {
                                                    if n != "_" {
                                                        let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                                        body_types.insert(n.clone(), ety.clone());
                                                        body_mut.remove(n);
                                                        self.assume_type_facts(
                                                            n,
                                                            &ety,
                                                            &mut body_env,
                                                            &mut body_vars,
                                                            &mut body_premises,
                                                        );
                                                    }
                                                }
                                            }
                                            TypeExpr::Named { ref name, .. } if name == "Any" => {
                                                for n in names {
                                                    if n != "_" {
                                                        body_types.insert(n.clone(), named_ty("Any"));
                                                        body_mut.remove(n);
                                                    }
                                                }
                                            }
                                            other_el => {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0205".into(),
                                                    message: format!(
                                                        "cannot destructure iterator item `{}` as tuple in `for` loop",
                                                        other_el.display_name()
                                                    ),
                                                    span: *span,
                                                    notes: vec![],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                        }
                                    }
                                }
                            } else {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "cannot iterate over `{}` in `for` loop (expected Range, List, Map, or Iterator)",
                                        other.display_name()
                                    ),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if let Some(btail) = self.check_block(
                        body,
                        cur_fn,
                        &mut body_env,
                        &mut body_vars,
                        &mut body_premises,
                        &mut body_types,
                        &mut body_mut,
                        active_mutate,
                        saw_return,
                    ) {
                        self.check_unused_must_use_expr(&btail, &cur_fn.name, &body_types, btail.span);
                    }
                }
                Stmt::Defer { body, .. } => {
                    let mut d_env = env.clone();
                    let mut d_vars = smt_int_vars.clone();
                    let mut d_prem = smt_premises.clone();
                    let mut d_types = var_types.clone();
                    let mut d_mut = mutable_vars.clone();
                    let mut d_sr = false;
                    if let Some(dtail) = self.check_block(
                        body,
                        cur_fn,
                        &mut d_env,
                        &mut d_vars,
                        &mut d_prem,
                        &mut d_types,
                        &mut d_mut,
                        active_mutate,
                        &mut d_sr,
                    ) {
                        self.check_unused_must_use_expr(&dtail, &cur_fn.name, &d_types, dtail.span);
                    }
                }
                Stmt::Ghost { body, .. } => {
                    // Ghost verification block: prove assertions & invoke lemmas, propagate proved
                    // facts back into the enclosing verification environment, zero runtime footprint!
                    let prev_ghost = self.in_ghost;
                    self.in_ghost = true;
                    let mut g_types = var_types.clone();
                    let mut g_mut = BTreeSet::new();
                    let mut g_sr = false;
                    let _ = self.check_block(
                        body,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        &mut g_types,
                        &mut g_mut,
                        active_mutate,
                        &mut g_sr,
                    );
                    self.in_ghost = prev_ghost;
                }
                Stmt::Break { .. } | Stmt::Continue { .. } => {}
            }
        }
        let ret_tail = if let Some(tail) = &blk.tail {
            self.cur_outer_mutable_vars = mutable_vars.clone();
            if !self.cur_closure_mutated_vars.is_empty() {
                let cmv = self.cur_closure_mutated_vars.clone();
                self.widen_mutated_targets(&cmv, env, smt_int_vars, smt_premises, var_types);
            }
            if let ExprKind::Lambda { params, ret_ty, body } = &tail.kind {
                let exp = match cur_fn.ret_ty.as_ref().map(|t| self.resolve_base_type(t)) {
                    Some(t @ TypeExpr::Fn { .. }) => Some(t),
                    _ => None,
                };
                self.check_lambda(params, ret_ty.as_ref(), body, exp.as_ref(), var_types, tail.span);
            } else {
                self.check_expr(
                    tail,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
            }
            Some((**tail).clone())
        } else {
            None
        };
        self.cur_outer_mutable_vars = saved_outer_mut;
        ret_tail
    }

    fn find_must_use_type_reason(&self, ty: &TypeExpr) -> Option<(String, Option<String>)> {
        let mut cur = ty;
        for _ in 0..8 {
            if let TypeExpr::Named { name, .. } = cur {
                if self.linear_records.contains(name) {
                    // `@linear` already enforces stricter E0821 consumption rules.
                    return None;
                }
                if let Some(reason) = self.must_use_types.get(name) {
                    return Some((name.clone(), reason.clone()));
                }
                if let Some(alias) = self.type_aliases.get(name) {
                    cur = &alias.base;
                    continue;
                }
            }
            break;
        }
        None
    }

    fn check_unused_must_use_expr(
        &mut self,
        expr: &Expr,
        fn_name: &str,
        var_types: &BTreeMap<String, TypeExpr>,
        stmt_span: Span,
    ) {
        if self.in_ghost {
            return;
        }
        match &expr.kind {
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                if let Some(t) = &b.tail {
                    let mut inner_vars = var_types.clone();
                    for st in &b.stmts {
                        if let Stmt::Let { name, ty, value, .. } = st {
                            let lty = ty
                                .clone()
                                .unwrap_or_else(|| self.infer_expr_type(value, &inner_vars));
                            inner_vars.insert(name.clone(), lty);
                        }
                    }
                    self.check_unused_must_use_expr(t, fn_name, &inner_vars, t.span);
                }
                return;
            }
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                if let Some(t) = &then_block.tail {
                    let mut inner_vars = var_types.clone();
                    for st in &then_block.stmts {
                        if let Stmt::Let { name, ty, value, .. } = st {
                            let lty = ty
                                .clone()
                                .unwrap_or_else(|| self.infer_expr_type(value, &inner_vars));
                            inner_vars.insert(name.clone(), lty);
                        }
                    }
                    self.check_unused_must_use_expr(t, fn_name, &inner_vars, t.span);
                }
                if let Some(eb) = else_branch {
                    self.check_unused_must_use_expr(eb, fn_name, var_types, eb.span);
                }
                return;
            }
            ExprKind::Match { arms, .. } => {
                for arm in arms {
                    self.check_unused_must_use_expr(&arm.body, fn_name, var_types, arm.body.span);
                }
                return;
            }
            _ => {}
        }

        // 1. Direct call to a `@must_use` function / method / extern function
        if let ExprKind::Call { callee, .. } = &expr.kind {
            if let Some(fd) = self.cur_resolved_calls.get(&(expr.span.start, expr.span.end)) {
                if let Some(reason) = extract_must_use_attr(&fd.attrs) {
                    let mut notes = Vec::new();
                    if let Some(r) = reason {
                        notes.push(r);
                    }
                    notes.push(
                        "handle the return value, bind it with `let`, or explicitly ignore it with `discard <expr>`"
                            .into(),
                    );
                    self.diagnostics.push(Diagnostic {
                        code: "E0822".into(),
                        message: format!(
                            "unused return value of `@must_use` function `{}` in `{}`",
                            fd.name, fn_name
                        ),
                        span: stmt_span,
                        notes,
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
            }
            if let ExprKind::Ident(cname) = &callee.kind {
                if let Some(ef) = self.extern_fns.get(cname) {
                    if let Some(reason) = extract_must_use_attr(&ef.attrs) {
                        let mut notes = Vec::new();
                        if let Some(r) = reason {
                            notes.push(r);
                        }
                        notes.push(
                            "handle the return value, bind it with `let`, or explicitly ignore it with `discard <expr>`"
                                .into(),
                        );
                        self.diagnostics.push(Diagnostic {
                            code: "E0822".into(),
                            message: format!(
                                "unused return value of `@must_use` extern function `{}` in `{}`",
                                ef.name, fn_name
                            ),
                            span: stmt_span,
                            notes,
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                }
            }
        }

        // 2. Expression whose type is `@must_use` (including built-in `Result[T, E]`,
        //    `@must_use type Errno = Int`, `@must_use record`, `@must_use enum`)
        let raw_ty = self.infer_expr_type(expr, var_types);
        if let Some((_mu_name, reason)) = self.find_must_use_type_reason(&raw_ty) {
            let mut notes = Vec::new();
            if let Some(r) = reason {
                notes.push(r);
            }
            notes.push(
                "handle the value (e.g. with `match`, `?`, or `let`), or explicitly ignore it with `discard <expr>`"
                    .into(),
            );
            self.diagnostics.push(Diagnostic {
                code: "E0822".into(),
                message: format!(
                    "unused `@must_use` value of type `{}` in `{}`",
                    raw_ty.display_name(),
                    fn_name
                ),
                span: stmt_span,
                notes,
                counterexample: BTreeMap::new(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_record_invariants_after_mutate(
        &mut self,
        var: &str,
        rec: &RecordDecl,
        body: &Block,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        span: Span,
    ) {
        let mut sym_fields: BTreeMap<String, String> = BTreeMap::new();
        for f in &rec.fields {
            sym_fields.insert(
                f.name.clone(),
                crate::smt::smt_ident(&format!("{}.{}", var, f.name)),
            );
        }
        let mut mutated_any = false;
        let real_var_names: BTreeSet<String> = self.cur_float_sorts.keys().cloned().collect();
        apply_mutate_block_symbolic(
            var,
            body,
            &mut sym_fields,
            &real_var_names,
            &mut mutated_any,
        );

        let mut subst = BTreeMap::new();
        subst.insert("self".into(), var.to_string());
        for f in &rec.fields {
            let post_expr = sym_fields
                .get(&f.name)
                .cloned()
                .unwrap_or_else(|| crate::smt::smt_ident(&format!("{}.{}", var, f.name)));
            subst.insert(f.name.clone(), post_expr.clone());
            subst.insert(format!("{}.{}", var, f.name), post_expr);
        }

        for f in &rec.fields {
            let mut field_preds: Vec<Expr> = Vec::new();
            if let TypeExpr::Named { name: fnm, .. } = &f.ty {
                if let Some(alias) = self.type_aliases.get(fnm) {
                    if let Some(ap) = &alias.predicate {
                        field_preds.push(ap.clone());
                    }
                }
            }
            if let Some(pred) = &f.predicate {
                field_preds.push(pred.clone());
            }
            for pred in &field_preds {
                let fkey = format!("{}.{}", var, f.name);
                let rewritten = substitute_field_idents(pred, &rec.fields, var);
                let l0_res = if mutated_any {
                    L0Result::Unknown
                } else {
                    env.check_predicate(&rewritten, Some(&fkey))
                };
                match l0_res {
                    L0Result::Proved => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("mutate({}) invariant `{}.{}`", var, rec.name, f.name),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                    }
                    L0Result::Disproved(reason) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0421".into(),
                            message: format!(
                                "mutate `{}` violates field invariant `{}.{}`",
                                var, rec.name, f.name
                            ),
                            span,
                            notes: vec![reason],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    L0Result::Unknown => {
                        let mut q = self.new_smt_query();
                        for v in smt_int_vars {
                            q.declare_int(v.clone());
                        }
                        for (p, s) in smt_premises {
                            if var == "self" && !s.contains_key("self") {
                                let mut s2 = s.clone();
                                s2.insert("self".into(), "self".into());
                                let _ = q.add_premise_expr(p, &s2);
                            } else {
                                let _ = q.add_premise_expr(p, s);
                            }
                        }
                        let mut fs = subst.clone();
                        fs.insert(
                            "self".into(),
                            sym_fields
                                .get(&f.name)
                                .cloned()
                                .unwrap_or_else(|| crate::smt::smt_ident(&fkey)),
                        );
                        if q.set_goal_expr(pred, &fs).is_ok() {
                            match q.solve() {
                                SmtOutcome::Proved => {
                                    self.proofs.push(ProofRecord {
                                        obligation: format!(
                                            "mutate({}) invariant `{}.{}`",
                                            var, rec.name, f.name
                                        ),
                                        tier: ProofTier::L1Smt,
                                        span,
                                    });
                                }
                                SmtOutcome::Counterexample(ce) => {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0421".into(),
                                        message: format!(
                                            "mutate `{}` may violate field invariant `{}.{}`",
                                            var, rec.name, f.name
                                        ),
                                        span,
                                        notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                                        counterexample: ce,
                                    });
                                }
                                SmtOutcome::Unknown(msg) => {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0422".into(),
                                        message: format!(
                                            "unproved mutate `{}` invariant `{}.{}` (Fail-Closed)",
                                            var, rec.name, f.name
                                        ),
                                        span,
                                        notes: vec![msg],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        for wc in &rec.where_clauses {
            let mut q = self.new_smt_query();
            for v in smt_int_vars {
                q.declare_int(v.clone());
            }
            for (p, s) in smt_premises {
                if var == "self" && !s.contains_key("self") {
                    let mut s2 = s.clone();
                    s2.insert("self".into(), "self".into());
                    let _ = q.add_premise_expr(p, &s2);
                } else {
                    let _ = q.add_premise_expr(p, s);
                }
            }
            if q.set_goal_expr(wc, &subst).is_ok() {
                match q.solve() {
                    SmtOutcome::Proved => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("mutate({}) record invariant `{}`", var, rec.name),
                            tier: ProofTier::L1Smt,
                            span,
                        });
                    }
                    SmtOutcome::Counterexample(ce) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0421".into(),
                            message: format!(
                                "mutate `{}` may violate record invariant on `{}`",
                                var, rec.name
                            ),
                            span,
                            notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                            counterexample: ce,
                        });
                    }
                    SmtOutcome::Unknown(msg) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0422".into(),
                            message: format!(
                                "unproved mutate `{}` record invariant on `{}` (Fail-Closed)",
                                var, rec.name
                            ),
                            span,
                            notes: vec![msg],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_expr(
        &mut self,
        expr: &Expr,
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        saw_return: &mut bool,
    ) {
        if crate::gpu_graph::has_kernel_attr(&cur_fn.attrs) {
            match &expr.kind {
                ExprKind::Cast { ty, .. } | ExprKind::TryCast { ty, .. } =>
                    self.check_kernel_precision(cur_fn, ty, expr.span),
                ExprKind::Ident(name) if !var_types.contains_key(name) => {
                    let ty = self.infer_expr_type(expr, var_types);
                    self.check_kernel_precision(cur_fn, &ty, expr.span);
                }
                ExprKind::Call { .. } => {
                    let ty = self.infer_expr_type(expr, var_types);
                    self.check_kernel_precision(cur_fn, &ty, expr.span);
                }
                ExprKind::Binary { left, right, .. } => {
                    // A bare literal can take the other operand's narrow type. Two
                    // uncontextualized Float operands require binary64 arithmetic.
                    let lt = self.infer_expr_type(left, var_types);
                    let rt = self.infer_expr_type(right, var_types);
                    let lk = self.scalar_kind_of_ty(&lt);
                    let rk = self.scalar_kind_of_ty(&rt);
                    let narrow = |k: ScalarKind| k.is_float() && k != ScalarKind::F64;
                    if lk == Some(ScalarKind::F64) && !rk.is_some_and(narrow) {
                        self.check_kernel_precision(cur_fn, &lt, expr.span);
                    } else if rk == Some(ScalarKind::F64) && !lk.is_some_and(narrow) {
                        self.check_kernel_precision(cur_fn, &rt, expr.span);
                    }
                }
                _ => {}
            }
        }
        match &expr.kind {
            ExprKind::Binary { op, left, right } => {
                self.check_expr(
                    left,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                if matches!(op, BinOp::And | BinOp::Or | BinOp::Implies) {
                    let pre_env = env.clone();
                    let mut r_env = env.clone();
                    let mut r_smt_vars = smt_int_vars.clone();
                    let mut r_premises = smt_premises.clone();
                    if matches!(op, BinOp::And | BinOp::Implies) {
                        r_env.assume_expr(left, None);
                        r_env.assume_float_expr(left, None);
                        r_premises.push(((**left).clone(), BTreeMap::new()));
                    } else {
                        let neg_l = Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: left.clone(),
                            },
                            span: left.span,
                        };
                        r_env.assume_expr(&neg_l, None);
                        r_env.assume_float_expr(&neg_l, None);
                        r_premises.push((neg_l, BTreeMap::new()));
                    }
                    self.check_expr(
                        right,
                        cur_fn,
                        &mut r_env,
                        &mut r_smt_vars,
                        &mut r_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let mut r_mutated = BTreeSet::new();
                    self.collect_mutated_targets_in_expr(right, var_types, &mut r_mutated);
                    if !r_mutated.is_empty() {
                        self.merge_mutated_targets_after_branches(
                            &r_mutated,
                            &[pre_env, r_env],
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                        );
                    }
                } else {
                    self.check_expr(
                        right,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                }
                let raw_lt = self.infer_expr_type(left, var_types);
                let user_op_method = match op {
                    BinOp::Add => self.resolve_op_method(&raw_lt, "add"),
                    BinOp::Sub => self.resolve_op_method(&raw_lt, "sub"),
                    BinOp::Mul => self.resolve_op_method(&raw_lt, "mul"),
                    BinOp::Div => self.resolve_op_method(&raw_lt, "div"),
                    BinOp::MatMul => self.resolve_op_method(&raw_lt, "matmul"),
                    _ => None,
                };
                if let Some(ref om) = user_op_method {
                    let rhs_arg = CallArg {
                        name: None,
                        value: (**right).clone(),
                    };
                    self.check_method_call_contract(
                        &format!("{}.{}", raw_lt.display_name(), om.name),
                        om,
                        Some(left),
                        &[rhs_arg],
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        expr.span,
                    );
                } else if *op == BinOp::MatMul && raw_lt.display_name() != "Any" {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "operator `@` is not defined for type `{}`",
                            raw_lt.display_name()
                        ),
                        span: expr.span,
                        notes: vec![format!(
                            "define `fn matmul(self, rhs ...) ...` in `impl {}`",
                            raw_lt.display_name()
                        )],
                        counterexample: BTreeMap::new(),
                    });
                }
                let mut lt = self.resolve_base_type(&raw_lt);
                let mut rt = self.resolve_base_type(&self.infer_expr_type(right, var_types));
                if is_untyped_int_expr(left) && self.is_int_ty(&rt) {
                    lt = rt.clone();
                } else if is_untyped_int_expr(right) && self.is_int_ty(&lt) {
                    rt = lt.clone();
                } else if is_untyped_float_expr(left) && self.is_float_ty(&rt) {
                    lt = rt.clone();
                } else if is_untyped_float_expr(right) && self.is_float_ty(&lt) {
                    rt = lt.clone();
                }
                let l_float = self.is_float_ty(&lt);
                let r_float = self.is_float_ty(&rt);
                let l_int = self.is_int_ty(&lt);
                let r_int = self.is_int_ty(&rt);
                let l_sk = self.scalar_kind_of_ty(&lt);
                let r_sk = self.scalar_kind_of_ty(&rt);
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        if (l_float && r_int)
                            || (l_int && r_float)
                            || matches!((l_sk, r_sk), (Some(a), Some(b)) if a != b)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot mix `{}` and `{}` in arithmetic expression",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec!["convert explicitly with `as` cast (e.g. `x as Int64`)".into()],
                                counterexample: BTreeMap::new(),
                            });
                        } else if l_int
                            && r_int
                            && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
                            && prove_binop_no_overflow(*op, left, right, l_sk.or(r_sk), env)
                        {
                            self.proved_no_overflow.insert(expr.span.start);
                        }
                    }
                    BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                        if l_float || r_float {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: "bitwise operators are not supported on `Float`".into(),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        } else if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                            && matches!((l_sk, r_sk), (Some(a), Some(b)) if a != b)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot mix `{}` and `{}` in bitwise expression",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec!["convert explicitly with `as` cast".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if (l_float && r_int)
                            || (l_int && r_float)
                            || matches!((l_sk, r_sk), (Some(a), Some(b)) if a != b)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot compare `{}` and `{}`",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec!["convert explicitly with `as` cast".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    BinOp::Eq | BinOp::Ne => {
                        if !self.types_compatible(&lt, &rt) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot compare `{}` and `{}` for equality",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        } else if let TypeExpr::Named { name: ln, .. } = &lt {
                            let is_prim = ln == "Any"
                                || ln == "Bool"
                                || ln == "Text"
                                || self.is_int_type_name(ln)
                                || self.is_float_type_name(ln)
                                || self.enums.contains_key(ln);
                            if !is_prim && !self.type_implements(&lt, "Eq") {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0505".into(),
                                    message: format!(
                                        "cannot compare `{}` with `==`/`!=`: type does not implement `Eq`",
                                        lt.display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![format!("add `@derive(Eq)` or `impl Eq for {} {{ ... }}`", lt.display_name())],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    _ => {}
                }
                if matches!(op, BinOp::Div | BinOp::Mod) && !l_float && !r_float && user_op_method.is_none() {
                    let denom = env.eval_abs_int(right, None);
                    if !denom.non_zero {
                        let ne_zero = Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Ne,
                                left: right.clone(),
                                right: Box::new(Expr {
                                    kind: ExprKind::Int(0),
                                    span: right.span,
                                }),
                            },
                            span: right.span,
                        };
                        if matches!(env.check_predicate(&ne_zero, None), L0Result::Proved) {
                            self.proved_nonzero_divs.insert(expr.span.start);
                            self.proofs.push(ProofRecord {
                                obligation: "division denominator != 0".into(),
                                tier: ProofTier::L0Fast,
                                span: expr.span,
                            });
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0430".into(),
                                message: "potential division/modulo by zero: denominator is not proved NonZero".into(),
                                span: expr.span,
                                notes: vec!["refine denominator with `where self != 0` or guard with `if denom != 0`".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else {
                        self.proved_nonzero_divs.insert(expr.span.start);
                        self.proofs.push(ProofRecord {
                            obligation: "division denominator != 0 (elided)".into(),
                            tier: ProofTier::L0Fast,
                            span: expr.span,
                        });
                    }
                }
            }
            ExprKind::Quantifier {
                var,
                lo,
                hi,
                body,
                ..
            } => {
                self.check_expr(lo, cur_fn, env, smt_int_vars, smt_premises, var_types, mutable_vars, active_mutate, saw_return);
                self.check_expr(hi, cur_fn, env, smt_int_vars, smt_premises, var_types, mutable_vars, active_mutate, saw_return);
                let mut q_vars = var_types.clone();
                q_vars.insert(var.clone(), named_ty("Int"));
                let mut q_env = env.clone();
                let mut q_smt_vars = smt_int_vars.clone();
                q_smt_vars.insert(var.clone());
                let mut q_premises = smt_premises.clone();
                self.check_expr(body, cur_fn, &mut q_env, &mut q_smt_vars, &mut q_premises, &q_vars, mutable_vars, active_mutate, saw_return);
            }
            ExprKind::Unary { op, expr: inner } => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                if *op == UnOp::Neg {
                    let raw_it = self.infer_expr_type(inner, var_types);
                    if let Some(om) = self.resolve_op_method(&raw_it, "neg") {
                        self.check_method_call_contract(
                            &format!("{}.neg", raw_it.display_name()),
                            &om,
                            Some(inner),
                            &[],
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            expr.span,
                        );
                    }
                }
            }
            ExprKind::Await(inner) | ExprKind::Old(inner) => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
            }
            ExprKind::Try(inner) => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let inner_ty = self.resolve_base_type(&self.infer_expr_type(inner, var_types));
                let fn_ret = cur_fn.ret_ty.as_ref().map(|t| self.resolve_base_type(t));
                match &inner_ty {
                    TypeExpr::Named { name, args, .. } if name == "Result" => match &fn_ret {
                        Some(TypeExpr::Named { name: rn, args: rargs, .. }) if rn == "Result" => {
                            if args.len() >= 2 && rargs.len() >= 2 && !self.types_compatible(&rargs[1], &args[1]) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "`?` error type mismatch in `{}`: function returns error `{}`, expression has error `{}`",
                                        cur_fn.name,
                                        rargs[1].display_name(),
                                        args[1].display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                        Some(TypeExpr::Named { name: rn, .. }) if rn == "Any" => {}
                        _ => {
                            self.diagnostics.push(Diagnostic {
                                code: "E0208".into(),
                                message: format!(
                                    "operator `?` on `Result` can only be used in a function returning `Result`, but `{}` returns `{}`",
                                    cur_fn.name,
                                    cur_fn
                                        .ret_ty
                                        .as_ref()
                                        .map(|t| t.display_name())
                                        .unwrap_or_else(|| "()".into())
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    },
                    TypeExpr::Named { name, .. } if name == "Option" => match &fn_ret {
                        Some(TypeExpr::Named { name: rn, .. }) if rn == "Option" || rn == "Any" => {}
                        _ => {
                            self.diagnostics.push(Diagnostic {
                                code: "E0208".into(),
                                message: format!(
                                    "operator `?` on `Option` can only be used in a function returning `Option`, but `{}` returns `{}`",
                                    cur_fn.name,
                                    cur_fn
                                        .ret_ty
                                        .as_ref()
                                        .map(|t| t.display_name())
                                        .unwrap_or_else(|| "()".into())
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    },
                    TypeExpr::Named { name, .. } if name == "Any" => {}
                    other => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0208".into(),
                            message: format!(
                                "operator `?` requires `Result` or `Option`, found `{}`",
                                other.display_name()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
            }
            ExprKind::TupleIndex { target, index } => {
                self.check_expr(
                    target,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let tty = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                match tty {
                    TypeExpr::Tuple(elems, _) => {
                        if *index >= elems.len() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!(
                                    "tuple index `.{}` out of bounds for {}-tuple",
                                    index,
                                    elems.len()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    TypeExpr::Named { ref name, .. } if name == "Any" => {}
                    other => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0206".into(),
                            message: format!(
                                "cannot use tuple index `.{}` on non-tuple type `{}`",
                                index,
                                other.display_name()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
            }
            ExprKind::Range { start, end } => {
                self.check_expr(
                    start,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                self.check_expr(
                    end,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let st = self.infer_expr_type(start, var_types);
                let et = self.infer_expr_type(end, var_types);
                if !self.types_compatible(&named_ty("Int"), &st) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "range start expects `Int`, found `{}`",
                            st.display_name()
                        ),
                        span: start.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                if !self.types_compatible(&named_ty("Int"), &et) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "range end expects `Int`, found `{}`",
                            et.display_name()
                        ),
                        span: end.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
            ExprKind::Lambda { params, ret_ty, body } => {
                self.check_lambda(params, ret_ty.as_ref(), body, None, var_types, expr.span);
            }
            ExprKind::List(elems) | ExprKind::Tuple(elems) => {
                for e in elems {
                    self.check_expr(
                        e,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                }
            }
            ExprKind::ArrayRepeat { value, .. } => {
                self.check_expr(
                    value,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
            }
            ExprKind::Cast { expr: inner, ty } => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let src_ty = self.resolve_base_type(&self.infer_expr_type(inner, var_types));
                let dst_ty = self.resolve_base_type(ty);
                let src_ok = self.scalar_kind_of_ty(&src_ty).is_some()
                    || matches!(&src_ty, TypeExpr::Named { name, .. } if matches!(name.as_str(), "Bool" | "Ptr" | "MutPtr" | "CStr" | "Any") || self.bitfields.contains_key(name));
                let dst_ok = self.scalar_kind_of_ty(&dst_ty).is_some()
                    || matches!(&dst_ty, TypeExpr::Named { name, .. } if matches!(name.as_str(), "Bool" | "Ptr" | "MutPtr" | "CStr" | "Any") || self.bitfields.contains_key(name));
                if !src_ok || !dst_ok {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "invalid cast from `{}` to `{}`",
                            src_ty.display_name(),
                            dst_ty.display_name()
                        ),
                        span: expr.span,
                        notes: vec!["`as` supports scalar, pointer, bool, refined alias, and bitfield casts".into()],
                        counterexample: BTreeMap::new(),
                    });
                } else if let TypeExpr::Named { name: dst_name, .. } = ty {
                    self.check_type_bounds(ty, expr.span);
                    // If target is a refined type alias (e.g. `Range2to6` or `NonNegative[Int]`), `x as T` MUST be proved statically!
                    if self.type_aliases.get(dst_name).and_then(|a| a.predicate.as_ref()).is_some() {
                        match self.eval_refinement_cast(inner, ty, env, smt_int_vars, smt_premises) {
                            CastVerdict::Infallible => {
                                self.infallible_casts.insert(expr.span.start);
                                self.proofs.push(ProofRecord {
                                    obligation: format!("infallible refinement cast `as {}`", dst_name),
                                    tier: ProofTier::L0Fast,
                                    span: expr.span,
                                });
                            }
                            CastVerdict::Disjoint(reason) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0416".into(),
                                    message: format!(
                                        "impossible cast to `{}`: source and target refinements are provably disjoint",
                                        dst_name
                                    ),
                                    span: expr.span,
                                    notes: vec![reason],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            CastVerdict::Fallible => {
                                self.check_expr_satisfies_type(
                                    inner,
                                    ty,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    &format!("cast `as {}` (use `as? {}` or `refine_cast[{}](...)` for fallible Result)", dst_name, dst_name, dst_name),
                                    expr.span,
                                );
                            }
                        }
                    }
                }
            }
            ExprKind::TryCast { expr: inner, ty } => {
                self.check_type_bounds(ty, expr.span);
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                match self.eval_refinement_cast(inner, ty, env, smt_int_vars, smt_premises) {
                    CastVerdict::Infallible => {
                        self.infallible_casts.insert(expr.span.start);
                        self.proofs.push(ProofRecord {
                            obligation: format!("`as? {}` proved infallible (check elided)", ty.display_name()),
                            tier: ProofTier::L0Fast,
                            span: expr.span,
                        });
                    }
                    CastVerdict::Disjoint(reason) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0416".into(),
                            message: format!(
                                "impossible fallible cast `as? {}`: source and target refinements are provably disjoint",
                                ty.display_name()
                            ),
                            span: expr.span,
                            notes: vec![reason],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    CastVerdict::Fallible => {}
                }
            }
            ExprKind::Unsafe(blk) => {
                let prev = self.in_unsafe;
                self.in_unsafe = true;
                let mut u_vars = var_types.clone();
                let mut u_mut = mutable_vars.clone();
                let mut m = active_mutate.clone();
                let _ = self.check_block(
                    blk,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &mut u_vars,
                    &mut u_mut,
                    &mut m,
                    saw_return,
                );
                self.in_unsafe = prev;
            }
            ExprKind::Index { target, index } => {
                self.check_expr(
                    target,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                self.check_expr(
                    index,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let tty = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                if let TypeExpr::Array { len, .. } = tty {
                    let idx_abs = env.eval_abs_int(index, None);
                    if idx_abs.interval.max < 0 || idx_abs.interval.min >= len as i128 {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!(
                                "fixed array index out of bounds for length {}",
                                len
                            ),
                            span: index.span,
                            notes: vec![format!("index interval [{}, {}] outside 0..{}", idx_abs.interval.min, idx_abs.interval.max, len)],
                            counterexample: BTreeMap::new(),
                        });
                    } else if idx_abs.interval.min >= 0 && idx_abs.interval.max < len as i128 {
                        self.proved_safe_indices.insert(expr.span.start);
                        self.proofs.push(ProofRecord {
                            obligation: format!("array index in bounds 0..{} (elided)", len),
                            tier: ProofTier::L0Fast,
                            span: index.span,
                        });
                    }
                } else if matches!(&tty, TypeExpr::Named { name, .. } if name == "List" || name == "Bytes") {
                    if let Some(lpath) = expr_simple_path(target) {
                        if let Some(tier) = self.try_prove_list_index_in_bounds(
                            target,
                            index,
                            env,
                            smt_int_vars,
                            smt_premises,
                        ) {
                            self.proved_safe_indices.insert(expr.span.start);
                            self.proofs.push(ProofRecord {
                                obligation: format!(
                                    "list index `{}[...]` proved in bounds `0 <= idx < len({})` (bounds-check elided)",
                                    lpath, lpath
                                ),
                                tier,
                                span: index.span,
                            });
                        }
                    }
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if !var_types.contains_key(ename) {
                        if self.enum_variants.contains_key(&format!("{}.{}", ename, field)) {
                            if let Some(ed) = self.enums.get(ename) {
                                self.check_symbol_visible(ename, ed.span.file_id, target.span);
                            }
                            return;
                        }
                        let use_fid = if target.span.file_id != 0 {
                            target.span.file_id
                        } else {
                            self.cur_file_id
                        };
                        if let Some(imp_path) = self
                            .file_visibility
                            .get(use_fid as usize)
                            .and_then(|v| v.imported_namespaces.get(ename))
                            .map(|(_, p)| p.clone())
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0106".into(),
                                message: format!(
                                    "item `{}` not found in module `{}` (`{}`)",
                                    field, ename, imp_path
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                            return;
                        }
                    }
                }
                self.check_expr(
                    target,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let tty = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                if let TypeExpr::Named { name: rname, .. } = tty {
                    if let Some(rec) = self.records.get(&rname) {
                        if !rec.fields.iter().any(|f| f.name == *field) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!("unknown field `{}` on record `{}`", field, rname),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else if let Some(bf) = self.bitfields.get(&rname) {
                        if !bf.fields.iter().any(|f| f.name == *field) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!("unknown field `{}` on bitfield `{}`", field, rname),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else if let Some(u) = self.unions.get(&rname) {
                        if !u.fields.iter().any(|f| f.name == *field) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!("unknown field `{}` on union `{}`", field, rname),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        } else if !self.in_unsafe {
                            self.diagnostics.push(Diagnostic {
                                code: "E0800".into(),
                                message: format!(
                                    "reading field `{}` of untagged union `{}` requires an `unsafe` block",
                                    field, rname
                                ),
                                span: expr.span,
                                notes: vec!["wrap union field access in `unsafe { ... }`".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(rec) = self.records.get(name) {
                    let def_fid = rec.span.file_id;
                    self.check_symbol_visible(name, def_fid, expr.span);
                }
                for (_, val) in fields {
                    self.check_expr(
                        val,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                }
                if let Some(rec) = self.records.get(name).cloned() {
                    let mut rsubst = BTreeMap::new();
                    if !rec.type_params.is_empty() {
                        fn unify_lit(
                            pat: &TypeExpr,
                            actual: &TypeExpr,
                            tps: &[String],
                            subst: &mut BTreeMap<String, TypeExpr>,
                        ) {
                            match (pat, actual) {
                                (TypeExpr::Named { name, args, .. }, _)
                                    if args.is_empty() && tps.contains(name) =>
                                {
                                    if actual.display_name() != "Any" {
                                        subst.entry(name.clone()).or_insert_with(|| actual.clone());
                                    }
                                }
                                (
                                    TypeExpr::Named { name: pn, args: pa, .. },
                                    TypeExpr::Named { name: an, args: aa, .. },
                                ) if pn == an && pa.len() == aa.len() => {
                                    for (x, y) in pa.iter().zip(aa.iter()) {
                                        unify_lit(x, y, tps, subst);
                                    }
                                }
                                _ => {}
                            }
                        }
                        for (fname, fval) in fields {
                            if let Some(fdecl) = rec.fields.iter().find(|f| f.name == *fname) {
                                let aty = self.infer_expr_type(fval, var_types);
                                unify_lit(&fdecl.ty, &aty, &rec.type_params, &mut rsubst);
                            }
                        }
                        for (tp, def) in &rec.type_param_defaults {
                            rsubst.entry(tp.clone()).or_insert_with(|| def.clone());
                        }
                    }
                    // Check unknown & missing required fields + field type compatibility!
                    let provided_names: BTreeSet<&str> =
                        fields.iter().map(|(n, _)| n.as_str()).collect();
                    for (fname, fval) in fields {
                        if let Some(fdecl) = rec.fields.iter().find(|f| f.name == *fname) {
                            let expected_fty = if rsubst.is_empty() {
                                fdecl.ty.clone()
                            } else {
                                subst_type_expr(&fdecl.ty, &rsubst)
                            };
                            let actual_ty =
                                self.infer_expr_type_expected(fval, Some(&expected_fty), var_types);
                            if !self.types_compatible(&expected_fty, &actual_ty) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "field `{}` of `{}` expects `{}`, found `{}`",
                                        fname,
                                        rec.name,
                                        expected_fty.display_name(),
                                        actual_ty.display_name()
                                    ),
                                    span: fval.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "unknown field `{}` in `{}` literal",
                                    fname, rec.name
                                ),
                                span: fval.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    for fdecl in &rec.fields {
                        if fdecl.default.is_none() && !provided_names.contains(fdecl.name.as_str()) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "missing required field `{}` in `{}` literal",
                                    fdecl.name, rec.name
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    self.check_record_construction(
                        &rec,
                        fields,
                        env,
                        smt_int_vars,
                        smt_premises,
                        expr.span,
                    );
                } else if let Some(bf) = self.bitfields.get(name).cloned() {
                    for (fname, fval) in fields {
                        if let Some(bfd) = bf.fields.iter().find(|f| f.name == *fname) {
                            let max_v = if bfd.bits >= 64 {
                                u64::MAX as i128
                            } else {
                                ((1u64 << bfd.bits) - 1) as i128
                            };
                            let abs = env.eval_abs_int(fval, None);
                            if abs.interval.max < 0 || abs.interval.min > max_v {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0410".into(),
                                    message: format!(
                                        "bitfield `{}.{}` ({}-bit) value out of range 0..={}",
                                        bf.name, fname, bfd.bits, max_v
                                    ),
                                    span: fval.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "unknown field `{}` in bitfield `{}` literal",
                                    fname, bf.name
                                ),
                                span: fval.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                } else if let Some(u) = self.unions.get(name).cloned() {
                    if fields.len() != 1 {
                        self.diagnostics.push(Diagnostic {
                            code: "E0204".into(),
                            message: format!(
                                "union `{}` literal must initialize exactly 1 field, found {}",
                                u.name,
                                fields.len()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    for (fname, fval) in fields {
                        if let Some(uf) = u.fields.iter().find(|f| f.name == *fname) {
                            let actual =
                                self.infer_expr_type_expected(fval, Some(&uf.ty), var_types);
                            if !self.types_compatible(&uf.ty, &actual) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "union field `{}.{}` expects `{}`, found `{}`",
                                        u.name,
                                        fname,
                                        uf.ty.display_name(),
                                        actual.display_name()
                                    ),
                                    span: fval.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "unknown field `{}` in union `{}` literal",
                                    fname, u.name
                                ),
                                span: fval.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                self.check_expr_call(
                    expr,
                    callee,
                    args,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.check_expr(
                    cond,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let pre_env = env.clone();
                let mut then_env = env.clone();
                then_env.assume_expr(cond, None);
                then_env.assume_float_expr(cond, None);
                let mut then_smt_vars = smt_int_vars.clone();
                let mut then_premises = smt_premises.clone();
                then_premises.push(((**cond).clone(), BTreeMap::new()));
                let mut then_vars = var_types.clone();
                let mut then_mut = mutable_vars.clone();
                let mut m = active_mutate.clone();
                self.check_block(
                    then_block,
                    cur_fn,
                    &mut then_env,
                    &mut then_smt_vars,
                    &mut then_premises,
                    &mut then_vars,
                    &mut then_mut,
                    &mut m,
                    saw_return,
                );
                let mut else_state: Option<(L0Env, BTreeSet<String>, Vec<(Expr, BTreeMap<String, String>)>)> = None;
                if let Some(eb) = else_branch {
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    let mut else_env = env.clone();
                    else_env.assume_expr(&neg_cond, None);
                    else_env.assume_float_expr(&neg_cond, None);
                    let mut else_smt_vars = smt_int_vars.clone();
                    let mut else_premises = smt_premises.clone();
                    else_premises.push((neg_cond, BTreeMap::new()));
                    self.check_expr(
                        eb,
                        cur_fn,
                        &mut else_env,
                        &mut else_smt_vars,
                        &mut else_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    else_state = Some((else_env, else_smt_vars, else_premises));
                }
                let then_diverges = block_always_diverges(then_block);
                let else_diverges = else_branch.as_deref().is_some_and(expr_always_diverges);
                let mut mutated = BTreeSet::new();
                self.collect_mutated_targets_in_block(then_block, var_types, &mut mutated);
                if let Some(eb) = else_branch {
                    self.collect_mutated_targets_in_expr(eb, var_types, &mut mutated);
                }
                match (then_diverges, else_diverges) {
                    (false, true) => {
                        *env = then_env;
                        *smt_int_vars = then_smt_vars;
                        *smt_premises = then_premises;
                    }
                    (true, false) => {
                        if let Some((e_env, e_vars, e_prems)) = else_state {
                            *env = e_env;
                            *smt_int_vars = e_vars;
                            *smt_premises = e_prems;
                        }
                    }
                    (true, true) => {
                        if !mutated.is_empty() {
                            self.widen_mutated_targets(
                                &mutated,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                            );
                        }
                    }
                    (false, false) => {
                        if !mutated.is_empty() {
                            let mut branch_envs = Vec::with_capacity(2);
                            branch_envs.push(then_env);
                            if let Some((e_env, _, _)) = else_state {
                                branch_envs.push(e_env);
                            } else {
                                branch_envs.push(pre_env);
                            }
                            let mut cond_mut = BTreeSet::new();
                            self.collect_mutated_targets_in_expr(cond, var_types, &mut cond_mut);
                            let phi_ctx = if cond_mut.is_empty() && self.expr_smt_encodable(cond) {
                                Some((cond.as_ref(), then_block, else_branch.as_deref()))
                            } else {
                                None
                            };
                            self.merge_mutated_targets_after_branches(
                                &mutated,
                                &branch_envs,
                                phi_ctx,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                            );
                        }
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_expr(
                    scrutinee,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let st = self.infer_expr_type(scrutinee, var_types);
                self.check_match_exhaustiveness(&st, arms, cur_fn, expr.span);
                // Running fallthrough state across match arms so side effects from a failed
                // earlier arm guard (`pat1 if { x = 2; false } => ...`) are soundly merged
                // before checking subsequent arms!
                let mut fall_env = env.clone();
                let mut fall_smt_vars = smt_int_vars.clone();
                let mut fall_premises = smt_premises.clone();
                let mut mutated = BTreeSet::new();
                let mut branch_envs: Vec<L0Env> = Vec::new();
                for arm in arms {
                    let mut arm_vars = var_types.clone();
                    self.bind_match_arm_types(&st, arm, &mut arm_vars);
                    if let Some(g) = &arm.guard {
                        self.collect_mutated_targets_in_expr(g, &arm_vars, &mut mutated);
                    }
                    self.collect_mutated_targets_in_expr(&arm.body, &arm_vars, &mut mutated);
                    let mut arm_env = fall_env.clone();
                    let mut arm_smt_vars = fall_smt_vars.clone();
                    let mut arm_premises = fall_premises.clone();
                    // Assume type facts for all bound pattern variables (including nested & tuple patterns)
                    let mut bound_names = BTreeSet::new();
                    for p in &arm.patterns {
                        collect_pattern_bindings(p, &mut bound_names);
                    }
                    for bname in &bound_names {
                        if let Some(bty) = arm_vars.get(bname).cloned() {
                            self.assume_type_facts(
                                bname,
                                &bty,
                                &mut arm_env,
                                &mut arm_smt_vars,
                                &mut arm_premises,
                            );
                        }
                    }
                    if let Some(g) = &arm.guard {
                        let mut guard_muts = BTreeSet::new();
                        self.collect_mutated_targets_in_expr(g, &arm_vars, &mut guard_muts);
                        // Keep only targets rooted outside this arm's local pattern bindings
                        guard_muts.retain(|tgt| {
                            !bound_names
                                .iter()
                                .any(|b| crate::l0::key_matches_var(tgt, b))
                        });
                        self.check_expr(
                            g,
                            cur_fn,
                            &mut arm_env,
                            &mut arm_smt_vars,
                            &mut arm_premises,
                            &arm_vars,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        if !guard_muts.is_empty() {
                            let pre_arm_fall = fall_env.clone();
                            let post_guard_env = arm_env.clone();
                            self.merge_mutated_targets_after_branches(
                                &guard_muts,
                                &[pre_arm_fall, post_guard_env],
                                None,
                                &mut fall_env,
                                &mut fall_smt_vars,
                                &mut fall_premises,
                                var_types,
                            );
                        }
                        arm_env.assume_expr(g, None);
                        arm_env.assume_float_expr(g, None);
                        if self.expr_smt_encodable(g) {
                            arm_premises.push((g.clone(), BTreeMap::new()));
                        }
                    }
                    self.check_expr(
                        &arm.body,
                        cur_fn,
                        &mut arm_env,
                        &mut arm_smt_vars,
                        &mut arm_premises,
                        &arm_vars,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    if !expr_always_diverges(&arm.body) {
                        branch_envs.push(arm_env);
                    }
                }
                if !mutated.is_empty() {
                    if branch_envs.is_empty() {
                        self.widen_mutated_targets(
                            &mutated,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                        );
                    } else {
                        // Conservatively include running fallthrough state if match has guards without an unguarded fallback
                        let has_unguarded_catchall = arms.iter().any(|a| {
                            a.guard.is_none()
                                && a.patterns.iter().any(pattern_is_irrefutable)
                        });
                        if !has_unguarded_catchall && arms.iter().any(|a| a.guard.is_some()) {
                            branch_envs.push(fall_env);
                        }
                        self.merge_mutated_targets_after_branches(
                            &mutated,
                            &branch_envs,
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                        );
                    }
                }
            }
            ExprKind::Block(blk) => {
                let mut b_vars = var_types.clone();
                let mut b_mut = mutable_vars.clone();
                let mut m = active_mutate.clone();
                self.check_block(
                    blk,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &mut b_vars,
                    &mut b_mut,
                    &mut m,
                    saw_return,
                );
            }
            ExprKind::Ident(name) => {
                if !self.cur_shadowed_consts.contains(name) {
                    if let Some((cdecl, _, _)) = self.consts.get(name) {
                        let def_fid = cdecl.span.file_id;
                        self.check_symbol_visible(name, def_fid, expr.span);
                    }
                }
                if !var_types.contains_key(name) {
                    if let Some(cands) = self.fn_overloads.get(name) {
                        let any_vis = cands
                            .iter()
                            .any(|c| self.is_symbol_visible_quiet(name, c.span.file_id, expr.span));
                        if !any_vis {
                            if let Some(pub_c) = cands.iter().find(|c| c.is_pub) {
                                let def_fid = pub_c.span.file_id;
                                self.check_symbol_visible(name, def_fid, expr.span);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn check_expr_call(
        &mut self,
        expr: &Expr,
        callee: &Expr,
        args: &[CallArg],
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        saw_return: &mut bool,
    ) {
        // Check non-lambda arguments upfront; lambda arguments are checked with bidirectional expected fn types!
        for a in args {
            if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                self.check_expr(
                    &a.value,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
            }
        }
        let mut lambdas_checked = false;
        match &callee.kind {
            ExprKind::Field { target, field }
                if field == "parse"
                    && matches!(&target.kind, ExprKind::Ident(rname) if self.records.contains_key(rname) && self.resolve_assoc_method_sig(rname, "parse").is_none()) =>
            {
                if let ExprKind::Ident(rname) = &target.kind {
                    if let Some(rec) = self.records.get(rname) {
                        if args.len() != rec.fields.len() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0202".into(),
                                message: format!(
                                    "`{}.parse` expects {} argument(s), found {}",
                                    rname,
                                    rec.fields.len(),
                                    args.len()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::Field { target, field } => {
                let is_enum_ctor = matches!(&target.kind, ExprKind::Ident(ename)
                    if self.enum_variants.contains_key(&format!("{}.{}", ename, field)));
                if is_enum_ctor {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vi) =
                            self.enum_variants.get(&format!("{}.{}", ename, field)).cloned()
                        {
                            self.check_variant_ctor_args(&format!("{}.{}", ename, field), &vi, args, var_types, expr.span);
                        }
                    }
                } else if let ExprKind::GenericInst { expr: inner, type_args } = &target.kind {
                    if let ExprKind::Ident(tname) = &inner.kind {
                        if !var_types.contains_key(tname) && self.is_known_type_name(tname) {
                            let inst_ty = TypeExpr::Named {
                                name: tname.clone(),
                                version: None,
                                args: type_args.clone(),
                                span: inner.span,
                            };
                            self.check_type_bounds(&inst_ty, inner.span);
                            let raw_cands = self.resolve_assoc_method_candidates(tname, field);
                            if !raw_cands.is_empty() {
                                let inst_cands: Vec<FnDecl> = raw_cands
                                    .iter()
                                    .map(|m| self.instantiate_container_method(m, tname, type_args))
                                    .collect();
                                match self.select_overload(
                                    &format!("{}.{}", inst_ty.display_name(), field),
                                    &inst_cands,
                                    false,
                                    &[],
                                    args,
                                    var_types,
                                    expr.span,
                                ) {
                                    Ok(inst0) => {
                                        if let Some(mdecl) = raw_cands.first() {
                                            for (tp, ta) in mdecl.type_params.iter().zip(type_args.iter()) {
                                                if ta.display_name() != "Any" && !self.cur_type_params.contains(&ta.display_name()) {
                                                    if let Some(bounds) = mdecl.type_param_bounds.get(tp) {
                                                        for b in bounds {
                                                            if !self.type_implements(ta, b) {
                                                                self.diagnostics.push(Diagnostic {
                                                                    code: "E0505".into(),
                                                                    message: format!(
                                                                        "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}.{}`",
                                                                        ta.display_name(),
                                                                        b,
                                                                        tp,
                                                                        tname,
                                                                        field
                                                                    ),
                                                                    span: expr.span,
                                                                    notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                                    counterexample: BTreeMap::new(),
                                                                });
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let inst = self.instantiate_assoc_method_from_args(&inst0, args, var_types);
                                        self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                        self.check_method_call_contract(
                                            &format!("{}.{}", inst_ty.display_name(), field),
                                            &inst,
                                            None,
                                            args,
                                            cur_fn,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                            var_types,
                                            mutable_vars,
                                            active_mutate,
                                            expr.span,
                                        );
                                        lambdas_checked = true;
                                    }
                                    Err(diag) => {
                                        self.diagnostics.push(diag);
                                        lambdas_checked = true;
                                    }
                                }
                            } else {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0207".into(),
                                    message: format!(
                                        "unknown associated method `{}` on type `{}`",
                                        field, tname
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                } else if let ExprKind::Ident(tname) = &target.kind {
                    if !var_types.contains_key(tname) && self.is_known_type_name(tname) {
                        if let Some(def_fid) = self.lookup_type_def_file_id(tname) {
                            self.check_symbol_visible(tname, def_fid, target.span);
                        }
                        // Bitfield `from_raw(val)` constructor
                        if field == "from_raw" && self.bitfields.contains_key(tname) {
                            if args.len() != 1 {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0202".into(),
                                    message: format!(
                                        "`{}.from_raw` expects 1 argument, found {}",
                                        tname,
                                        args.len()
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            lambdas_checked = true;
                        } else if let Some(res) = self.resolve_assoc_method_overload(tname, field, &[], args, var_types, expr.span) {
                            match res {
                                Ok(mdecl) => {
                                    let inst = self.instantiate_assoc_method_from_args(&mdecl, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.{}", tname, field),
                                        &inst,
                                        None,
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0207".into(),
                                message: format!(
                                    "unknown associated method `{}` on type `{}`",
                                    field, tname
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else if !var_types.contains_key(tname)
                        && self
                            .file_visibility
                            .get(if target.span.file_id != 0 {
                                target.span.file_id as usize
                            } else {
                                self.cur_file_id as usize
                            })
                            .is_some_and(|v| v.imported_namespaces.contains_key(tname))
                    {
                        let use_fid = if target.span.file_id != 0 {
                            target.span.file_id
                        } else {
                            self.cur_file_id
                        };
                        let imp_path = self.file_visibility[use_fid as usize]
                            .imported_namespaces
                            .get(tname)
                            .map(|(_, p)| p.clone())
                            .unwrap_or_default();
                        self.diagnostics.push(Diagnostic {
                            code: "E0106".into(),
                            message: format!(
                                "item `{}` not found in module `{}` (`{}`)",
                                field, tname, imp_path
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        lambdas_checked = true;
                    } else {
                        // Receiver method call on variable `target.field(args)` (or callable record field!)
                        self.check_expr(
                            target,
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        let recv_ty = self.infer_expr_type(target, var_types);
                        if field == "raw"
                            && matches!(self.resolve_base_type(&recv_ty), TypeExpr::Named { ref name, .. } if self.bitfields.contains_key(name))
                        {
                            if !args.is_empty() {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0202".into(),
                                    message: "bitfield `.raw()` expects 0 arguments".into(),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            lambdas_checked = true;
                        } else if let Some(res) = self.resolve_method_overload(&recv_ty, field, &[], args, var_types, expr.span) {
                            match res {
                                Ok(mdecl) => {
                                    let inst = self.instantiate_method_from_args(&mdecl, true, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.{}", recv_ty.display_name(), field),
                                        &inst,
                                        Some(target),
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else {
                            let raw_fty = self.infer_expr_type(callee, var_types);
                            if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&raw_fty) {
                                self.check_indirect_fn_call(
                                    &format!("{}.{}", recv_ty.display_name(), field),
                                    &params,
                                    args,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    expr.span,
                                );
                                lambdas_checked = true;
                            } else if let Some(res) = self.resolve_method_overload(&raw_fty, "call", &[], args, var_types, expr.span) {
                                match res {
                                    Ok(cm) => {
                                        let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                                        self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                        self.check_method_call_contract(
                                            &format!("{}.call", raw_fty.display_name()),
                                            &inst,
                                            Some(callee),
                                            args,
                                            cur_fn,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                            var_types,
                                            mutable_vars,
                                            active_mutate,
                                            expr.span,
                                        );
                                    }
                                    Err(diag) => self.diagnostics.push(diag),
                                }
                                lambdas_checked = true;
                            } else if recv_ty.display_name() != "Any" {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0207".into(),
                                    message: format!(
                                        "unknown method `{}` on type `{}`",
                                        field,
                                        recv_ty.display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                } else {
                    // Receiver method call on arbitrary expression `(expr).field(args)`
                    self.check_expr(
                        target,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let recv_ty = self.infer_expr_type(target, var_types);
                    if let Some(res) = self.resolve_method_overload(&recv_ty, field, &[], args, var_types, expr.span) {
                        match res {
                            Ok(mdecl) => {
                                let inst = self.instantiate_method_from_args(&mdecl, true, args, var_types);
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                self.check_method_call_contract(
                                    &format!("{}.{}", recv_ty.display_name(), field),
                                    &inst,
                                    Some(target),
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else {
                        let raw_fty = self.infer_expr_type(callee, var_types);
                        if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&raw_fty) {
                            self.check_indirect_fn_call(
                                &format!("{}.{}", recv_ty.display_name(), field),
                                &params,
                                args,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                expr.span,
                            );
                            lambdas_checked = true;
                        } else if let Some(res) = self.resolve_method_overload(&raw_fty, "call", &[], args, var_types, expr.span) {
                            match res {
                                Ok(cm) => {
                                    let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.call", raw_fty.display_name()),
                                        &inst,
                                        Some(callee),
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else if recv_ty.display_name() != "Any" {
                            self.diagnostics.push(Diagnostic {
                                code: "E0207".into(),
                                message: format!(
                                    "unknown method `{}` on type `{}`",
                                    field,
                                    recv_ty.display_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::GenericInst { expr: inner, type_args } => {
                if let ExprKind::Ident(fname) = &inner.kind {
                    if fname == "refine_cast" && args.len() == 1 {
                        let dst_ty = type_args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                        match self.eval_refinement_cast(
                            &args[0].value,
                            &dst_ty,
                            env,
                            smt_int_vars,
                            smt_premises,
                        ) {
                            CastVerdict::Infallible => {
                                self.infallible_casts.insert(expr.span.start);
                                self.refine_cast_types.insert(expr.span.start, dst_ty.clone());
                                self.proofs.push(ProofRecord {
                                    obligation: format!(
                                        "refine_cast[{}] proved infallible (direct `{}`)",
                                        dst_ty.display_name(),
                                        dst_ty.display_name()
                                    ),
                                    tier: ProofTier::L0Fast,
                                    span: expr.span,
                                });
                            }
                            CastVerdict::Fallible => {
                                self.refine_cast_types.insert(
                                    expr.span.start,
                                    generic_ty("Result", vec![dst_ty, named_ty("Text")]),
                                );
                            }
                            CastVerdict::Disjoint(reason) => {
                                self.refine_cast_types.insert(
                                    expr.span.start,
                                    generic_ty("Result", vec![dst_ty.clone(), named_ty("Text")]),
                                );
                                self.diagnostics.push(Diagnostic {
                                    code: "E0416".into(),
                                    message: format!(
                                        "impossible `refine_cast[{}]`: source and target refinements are provably disjoint",
                                        dst_ty.display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![reason],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    } else if let Some(res) = self.resolve_fn_overload(fname, type_args, args, var_types, inner.span, expr.span) {
                        match res {
                            Ok(fdecl) => {
                                let mut tsubst = BTreeMap::new();
                                for (tp, ta) in fdecl.type_params.iter().zip(type_args.iter()) {
                                    tsubst.insert(tp.clone(), ta.clone());
                                    if let Some(bounds) = fdecl.type_param_bounds.get(tp) {
                                        for b in bounds {
                                            if !self.type_implements(ta, b) {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0505".into(),
                                                    message: format!(
                                                        "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                                        ta.display_name(),
                                                        b,
                                                        tp,
                                                        fname
                                                    ),
                                                    span: expr.span,
                                                    notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                        }
                                    }
                                }
                                let mut inst_fn = fdecl.clone();
                                for p in &mut inst_fn.params {
                                    p.ty = subst_type_expr(&p.ty, &tsubst);
                                }
                                if let Some(rt) = &inst_fn.ret_ty {
                                    inst_fn.ret_ty = Some(subst_type_expr(rt, &tsubst));
                                }
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst_fn.clone());
                                self.check_method_call_contract(
                                    fname,
                                    &inst_fn,
                                    None,
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else if !var_types.contains_key(fname) && self.is_known_type_name(fname) {
                        let inst_ty = generic_ty(fname, type_args.clone());
                        self.check_type_bounds(&inst_ty, expr.span);
                        let raw_cands = self.resolve_assoc_method_candidates(fname, "new");
                        if !raw_cands.is_empty() {
                            let inst_cands: Vec<FnDecl> = raw_cands
                                .iter()
                                .map(|m| self.instantiate_container_method(m, fname, type_args))
                                .collect();
                            match self.select_overload(
                                &format!("{}.new", inst_ty.display_name()),
                                &inst_cands,
                                false,
                                &[],
                                args,
                                var_types,
                                expr.span,
                            ) {
                                Ok(inst0) => {
                                    let inst = self.instantiate_assoc_method_from_args(&inst0, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.new", inst_ty.display_name()),
                                        &inst,
                                        None,
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        }
                    }
                } else if let ExprKind::Field { target, field } = &inner.kind {
                    let mut handled_assoc = false;
                    if let ExprKind::Ident(tname) = &target.kind {
                        if !var_types.contains_key(tname) {
                            if let Some(res) = self.resolve_assoc_method_overload(tname, field, type_args, args, var_types, expr.span) {
                                match res {
                                    Ok(mdecl) => {
                                        let mut tsubst = BTreeMap::new();
                                        for (tp, ta) in mdecl.type_params.iter().zip(type_args.iter()) {
                                            tsubst.insert(tp.clone(), ta.clone());
                                            if let Some(bounds) = mdecl.type_param_bounds.get(tp) {
                                                for b in bounds {
                                                    if !self.type_implements(ta, b) {
                                                        self.diagnostics.push(Diagnostic {
                                                            code: "E0505".into(),
                                                            message: format!(
                                                                "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}.{}`",
                                                                ta.display_name(),
                                                                b,
                                                                tp,
                                                                tname,
                                                                field
                                                            ),
                                                            span: expr.span,
                                                            notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                            counterexample: BTreeMap::new(),
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                        let mut pre = mdecl.clone();
                                        for p in &mut pre.params {
                                            p.ty = subst_type_expr(&p.ty, &tsubst);
                                        }
                                        if let Some(rt) = &pre.ret_ty {
                                            pre.ret_ty = Some(subst_type_expr(rt, &tsubst));
                                        }
                                        pre.type_params.retain(|tp| !tsubst.contains_key(tp));
                                        let inst = self.instantiate_assoc_method_from_args(&pre, args, var_types);
                                        self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                        self.check_method_call_contract(
                                            &format!("{}.{}", tname, field),
                                            &inst,
                                            None,
                                            args,
                                            cur_fn,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                            var_types,
                                            mutable_vars,
                                            active_mutate,
                                            expr.span,
                                        );
                                    }
                                    Err(diag) => self.diagnostics.push(diag),
                                }
                                lambdas_checked = true;
                                handled_assoc = true;
                            }
                        }
                    }
                    if !handled_assoc {
                        self.check_expr(
                            target,
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        let recv_ty = self.infer_expr_type(target, var_types);
                        if let Some(res) = self.resolve_method_overload(&recv_ty, field, type_args, args, var_types, expr.span) {
                            match res {
                                Ok(mdecl) => {
                                    let mut tsubst = BTreeMap::new();
                                    for (tp, ta) in mdecl.type_params.iter().zip(type_args.iter()) {
                                        tsubst.insert(tp.clone(), ta.clone());
                                        if let Some(bounds) = mdecl.type_param_bounds.get(tp) {
                                            for b in bounds {
                                                if !self.type_implements(ta, b) {
                                                    self.diagnostics.push(Diagnostic {
                                                        code: "E0505".into(),
                                                        message: format!(
                                                            "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}.{}`",
                                                            ta.display_name(),
                                                            b,
                                                            tp,
                                                            recv_ty.display_name(),
                                                            field
                                                        ),
                                                        span: expr.span,
                                                        notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                        counterexample: BTreeMap::new(),
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    let mut pre = mdecl.clone();
                                    for p in &mut pre.params {
                                        p.ty = subst_type_expr(&p.ty, &tsubst);
                                    }
                                    if let Some(rt) = &pre.ret_ty {
                                        pre.ret_ty = Some(subst_type_expr(rt, &tsubst));
                                    }
                                    pre.type_params.retain(|tp| !tsubst.contains_key(tp));
                                    let inst = self.instantiate_method_from_args(&pre, true, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.{}", recv_ty.display_name(), field),
                                        &inst,
                                        Some(target),
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else if recv_ty.display_name() != "Any" {
                            self.diagnostics.push(Diagnostic {
                                code: "E0207".into(),
                                message: format!(
                                    "unknown method `{}` on type `{}`",
                                    field,
                                    recv_ty.display_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::Ident(fname) => {
                if let Some(vty) = var_types.get(fname).cloned() {
                    if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&vty) {
                        self.check_indirect_fn_call(
                            fname,
                            &params,
                            args,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            expr.span,
                        );
                        lambdas_checked = true;
                    } else if let Some(res) = self.resolve_method_overload(&vty, "call", &[], args, var_types, expr.span) {
                        match res {
                            Ok(cm) => {
                                let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                self.check_method_call_contract(
                                    &format!("{}.call", vty.display_name()),
                                    &inst,
                                    Some(callee),
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else if let Some(res) = self.resolve_fn_overload(fname, &[], args, var_types, callee.span, expr.span) {
                        match res {
                            Ok(fdecl) => {
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), fdecl.clone());
                                self.check_direct_fn_call(
                                    fname,
                                    &fdecl,
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else {
                        self.diagnostics.push(Diagnostic {
                            code: "E0201".into(),
                            message: format!(
                                "`{}` of type `{}` is not callable",
                                fname,
                                vty.display_name()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                } else if let Some(res) = self.resolve_fn_overload(fname, &[], args, var_types, callee.span, expr.span) {
                    let is_overloaded = self.fn_overloads.get(fname).is_some_and(|v| v.len() > 1);
                    match res {
                        Ok(fdecl) => {
                            self.cur_resolved_calls.insert((expr.span.start, expr.span.end), fdecl.clone());
                            if is_overloaded {
                                if fdecl.is_async && !cur_fn.is_async {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0601".into(),
                                        message: format!(
                                            "async effect violation: `{}` is `async` and cannot be called directly from sync fn `{}`",
                                            fname, cur_fn.name
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("use `await {}(...)` inside an `async fn` or `block_on({}(...))`", fname, fname)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                                if cur_fn.is_pure {
                                    let eff_params = fdecl.effect_params();
                                    let decl_effs = fdecl.declared_effects();
                                    let is_effect_poly_pure = !eff_params.is_empty()
                                        && decl_effs.iter().all(|e| e == "pure" || eff_params.contains(e));
                                    let has_impure_decl = decl_effs
                                        .iter()
                                        .any(|e| matches!(e.as_str(), "io" | "net" | "db" | "async"));
                                    if has_impure_decl || (!fdecl.is_pure && !is_effect_poly_pure) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0610".into(),
                                            message: format!(
                                                "purity violation: `pure fn {}` cannot call non-pure function `{}`",
                                                cur_fn.name, fname
                                            ),
                                            span: expr.span,
                                            notes: vec![],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                                if cur_fn.attrs.iter().any(|a| a.name == "mem.no_heap")
                                    && !fdecl.attrs.iter().any(|a| a.name == "mem.no_heap")
                                {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0701".into(),
                                        message: format!(
                                            "`@mem.no_heap` contract violated in `{}`: callee `{}` is not annotated `@mem.no_heap`",
                                            cur_fn.name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("annotate `{}` with `@mem.no_heap` to call it from a no-alloc hot path", fname)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            if fdecl.is_unsafe && !self.in_unsafe {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0800".into(),
                                    message: format!(
                                        "calling `unsafe fn {}` requires an `unsafe` block or `unsafe fn`",
                                        fname
                                    ),
                                    span: expr.span,
                                    notes: vec!["wrap the call in `unsafe { ... }`".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            if !self.same_package(self.cur_file_id, fdecl.span.file_id)
                                && !fdecl.is_pub
                                && !fdecl.name.starts_with("__")
                            {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0105".into(),
                                    message: format!(
                                        "private function `{}` cannot be accessed outside its defining package",
                                        fname
                                    ),
                                    span: expr.span,
                                    notes: vec![format!("mark `pub fn {}` to export it", fname)],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            if self.cur_file_id != 0
                                && !self.test_file_ids.contains(&self.cur_file_id)
                                && self.test_file_ids.contains(&fdecl.span.file_id)
                            {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0107".into(),
                                    message: format!(
                                        "production code cannot depend on test-only function `{}`",
                                        fname
                                    ),
                                    span: expr.span,
                                    notes: vec!["move shared helpers out of `*_test.taut` into a production file".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            // MVS Send thread-safety boundary check on `thread_start` / `sched.spawn` / `spawn_async_int`
                            let base_fn = strip_pkg_prefix(fname);
                            let is_concurrent_spawn_fn = matches!(
                                base_fn,
                                "thread_start" | "spawn_async_int"
                            ) || (base_fn == "spawn"
                                && fdecl.params.first().is_some_and(|p| {
                                    matches!(self.resolve_base_type(&p.ty), TypeExpr::Fn { .. })
                                }));
                            if is_concurrent_spawn_fn {
                                if let Some(arg0) = args.first() {
                                    self.check_spawn_closure_send(&arg0.value, base_fn, var_types);
                                }
                            }
                            self.check_direct_fn_call(
                                fname,
                                &fdecl,
                                args,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                expr.span,
                            );
                        }
                        Err(diag) => self.diagnostics.push(diag),
                    }
                    lambdas_checked = true;
                } else if let Some(ef) = self.extern_fns.get(fname).cloned() {
                    if !self.in_unsafe {
                        self.diagnostics.push(Diagnostic {
                            code: "E0800".into(),
                            message: format!(
                                "calling `extern \"{}\"` function `{}` requires an `unsafe` block",
                                ef.abi, fname
                            ),
                            span: expr.span,
                            notes: vec!["wrap C FFI calls in `unsafe { ... }`".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    let arity_ok = if ef.is_variadic {
                        args.len() >= ef.params.len()
                    } else {
                        args.len() == ef.params.len()
                    };
                    if !arity_ok {
                        self.diagnostics.push(Diagnostic {
                            code: "E0202".into(),
                            message: format!(
                                "extern function `{}` expects {} argument(s), found {}",
                                fname,
                                ef.params.len(),
                                args.len()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    for (p, a) in ef.params.iter().zip(args.iter()) {
                        let actual = self.infer_expr_type_expected(&a.value, Some(&p.ty), var_types);
                        if !self.types_compatible(&p.ty, &actual) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "extern `{}` argument `{}` expects `{}`, found `{}`",
                                    fname,
                                    p.name,
                                    p.ty.display_name(),
                                    actual.display_name()
                                ),
                                span: a.value.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    lambdas_checked = true;
                } else if let Some(vi) = self.enum_variants.get(fname).cloned() {
                    self.check_variant_ctor_args(fname, &vi, args, var_types, expr.span);
                } else if let Some(b) = lookup_builtin(fname) {
                    if fname == "thread_spawn" || fname == "task_spawn" {
                        if let Some(arg0) = args.first() {
                            self.check_spawn_closure_send(&arg0.value, fname, var_types);
                        }
                    }
                    if is_unsafe_builtin(fname) && !self.in_unsafe {
                        self.diagnostics.push(Diagnostic {
                            code: "E0800".into(),
                            message: format!(
                                "calling unsafe memory/pointer builtin `{}` requires an `unsafe` block",
                                fname
                            ),
                            span: expr.span,
                            notes: vec!["wrap raw pointer/memory calls in `unsafe { ... }`".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if fname == "c_fn_ptr" && args.len() == 1 {
                        match &args[0].value.kind {
                            ExprKind::Ident(target_fn) => {
                                if let Some(fdecl) = self.all_fns.get(target_fn) {
                                    if !fdecl.type_params.is_empty()
                                        || fdecl.is_async
                                        || fdecl.params.iter().any(|p| p.is_inout)
                                    {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0801".into(),
                                            message: format!(
                                                "`c_fn_ptr({})` requires a concrete synchronous function without `inout` parameters",
                                                target_fn
                                            ),
                                            span: args[0].value.span,
                                            notes: vec![],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                } else {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0801".into(),
                                        message: format!(
                                            "`c_fn_ptr` target `{}` is not a top-level function",
                                            target_fn
                                        ),
                                        span: args[0].value.span,
                                        notes: vec!["pass the name of a top-level `fn` (capturing closures cannot be converted to C function pointers)".into()],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            _ => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0801".into(),
                                    message: "`c_fn_ptr` expects a top-level function identifier".into(),
                                    span: args[0].value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if fname == "offset_of" && args.len() == 2 {
                        match (&args[0].value.kind, &args[1].value.kind) {
                            (ExprKind::Ident(tname), ExprKind::Str(field_name)) => {
                                if self.layout.offset_of(tname, field_name).is_none() {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0206".into(),
                                        message: format!(
                                            "unknown field `{}` on type `{}` in `offset_of`",
                                            field_name, tname
                                        ),
                                        span: expr.span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            _ => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: "`offset_of` expects `(TypeName, \"field_name\")`".into(),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if fname == "push" && args.len() == 2 {
                        let list_ty = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name: ln, args: la, .. } = list_ty {
                            if ln == "List" && la.len() == 1 {
                                let item_ty = self.infer_expr_type(&args[1].value, var_types);
                                if let TypeExpr::Dyn { interface, .. } = &la[0] {
                                    if !self.type_implements(&item_ty, interface) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0505".into(),
                                            message: format!(
                                                "cannot push `{}` into `List[dyn {}]`: `{}` does not implement `{}`",
                                                item_ty.display_name(),
                                                interface,
                                                item_ty.display_name(),
                                                interface
                                            ),
                                            span: args[1].value.span,
                                            notes: vec![format!("add `impl {} for {} {{ ... }}`", interface, item_ty.display_name())],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if fname == "print" {
                        if args.is_empty() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0202".into(),
                                message: "builtin `print` expects at least 1 argument, found 0".into(),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        for a in args {
                            if let Some(ref k) = a.name {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0202".into(),
                                    message: format!("unknown named argument `{}` for builtin `print`", k),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            let actual = self.infer_expr_type(&a.value, var_types);
                            let base = self.resolve_base_type(&actual);
                            let supported = match &base {
                                TypeExpr::Named { name, args: ta, .. } if ta.is_empty() => {
                                    name == "Any"
                                        || name == "Bool"
                                        || name == "Text"
                                        || ScalarKind::from_name(name).is_some()
                                        || self.cur_type_params.contains(name)
                                }
                                _ => false,
                            };
                            if !supported {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "builtin `print` expects `Int`, `Float`, `Bool`, or `Text`, found `{}`",
                                        actual.display_name()
                                    ),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    } else {
                        if args.len() != b.arity {
                            self.diagnostics.push(Diagnostic {
                                code: "E0202".into(),
                                message: format!(
                                    "builtin `{}` expects {} argument(s), found {}",
                                    fname,
                                    b.arity,
                                    args.len()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        for (pt, a) in b.param_types.iter().zip(args.iter()) {
                            let expected = named_ty(pt);
                            let actual =
                                self.infer_expr_type_expected(&a.value, Some(&expected), var_types);
                            if !self.types_compatible(&expected, &actual) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "builtin `{}` argument expects `{}`, found `{}`",
                                        fname,
                                        pt,
                                        actual.display_name()
                                    ),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                } else if self.is_known_type_name(fname) {
                    if let Some(def_fid) = self.lookup_type_def_file_id(fname) {
                        self.check_symbol_visible(fname, def_fid, callee.span);
                    }
                    if let Some(res) = self.resolve_assoc_method_overload(fname, "new", &[], args, var_types, expr.span) {
                        match res {
                            Ok(mdecl) => {
                                let inst = self.instantiate_assoc_method_from_args(&mdecl, args, var_types);
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                self.check_method_call_contract(
                                    &format!("{}.new", fname),
                                    &inst,
                                    None,
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else {
                        self.diagnostics.push(Diagnostic {
                            code: "E0201".into(),
                            message: format!(
                                "type `{}` is not directly callable (no associated `new` method)",
                                fname
                            ),
                            span: expr.span,
                            notes: vec![format!("define `impl {} {{ pub fn new(...) {} }}` or use record literal `{} {{ ... }}`", fname, fname, fname)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                } else if let Some(hidden_fid) = self
                    .fn_overloads
                    .get(fname)
                    .and_then(|cs| cs.iter().find(|c| c.is_pub).or_else(|| cs.first()))
                    .map(|c| c.span.file_id)
                {
                    self.check_symbol_visible(fname, hidden_fid, callee.span);
                } else {
                    self.diagnostics.push(Diagnostic {
                        code: "E0201".into(),
                        message: format!("call to undefined function `{}`", fname),
                        span: expr.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
            _ => {
                self.check_expr(
                    callee,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let raw_cty = self.infer_expr_type(callee, var_types);
                if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&raw_cty) {
                    self.check_indirect_fn_call(
                        "<fn>",
                        &params,
                        args,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        expr.span,
                    );
                    lambdas_checked = true;
                } else if let Some(res) = self.resolve_method_overload(&raw_cty, "call", &[], args, var_types, expr.span) {
                    match res {
                        Ok(cm) => {
                            let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                            self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                            self.check_method_call_contract(
                                &format!("{}.call", raw_cty.display_name()),
                                &inst,
                                Some(callee),
                                args,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                expr.span,
                            );
                        }
                        Err(diag) => self.diagnostics.push(diag),
                    }
                    lambdas_checked = true;
                }
            }
        }
        if !lambdas_checked {
            for a in args {
                if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                    self.check_lambda(
                        params,
                        ret_ty.as_ref(),
                        body,
                        None,
                        var_types,
                        a.value.span,
                    );
                }
            }
        }
    }

    fn finite_constructors_for_type(&self, ty: &TypeExpr) -> Option<Vec<(String, Vec<TypeExpr>)>> {
        let base = self.resolve_base_type(ty);
        match &base {
            TypeExpr::Named { name: tname, .. } => {
                if tname == "Option" {
                    Some(vec![
                        (
                            "Some".into(),
                            self.resolve_variant_payload_tys(&base, "Some"),
                        ),
                        ("None".into(), vec![]),
                    ])
                } else if tname == "Result" {
                    Some(vec![
                        ("Ok".into(), self.resolve_variant_payload_tys(&base, "Ok")),
                        ("Err".into(), self.resolve_variant_payload_tys(&base, "Err")),
                    ])
                } else if tname == "Bool" {
                    Some(vec![("true".into(), vec![]), ("false".into(), vec![])])
                } else if let Some(ed) = self.enums.get(tname) {
                    Some(
                        ed.variants
                            .iter()
                            .map(|v| {
                                (
                                    v.name.clone(),
                                    self.resolve_variant_payload_tys(&base, &v.name),
                                )
                            })
                            .collect(),
                    )
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn type_has_finite_structure(&self, ty: &TypeExpr) -> bool {
        let base = self.resolve_base_type(ty);
        match &base {
            TypeExpr::Tuple(elems, _) => elems.iter().any(|e| self.type_has_finite_structure(e)),
            _ => self.finite_constructors_for_type(&base).is_some(),
        }
    }

    fn pat_is_wildcard_for_exhaustiveness(&self, pat: &Pattern) -> bool {
        match pat {
            Pattern::Wildcard(_) => true,
            Pattern::Ident(s, _) => s != "None" && !self.enum_variants.contains_key(s),
            _ => false,
        }
    }

    /// Maranget-style recursive pattern-matrix witness finder for tuples, nested tuples,
    /// enums, Option, Result, Bool, and payload variants. Returns up to `max_witnesses`
    /// concrete missing pattern vectors (one string per column in `tys`).
    fn find_missing_pattern_rows(
        &self,
        tys: &[TypeExpr],
        rows: &[Vec<Pattern>],
        max_witnesses: usize,
        depth: usize,
    ) -> Vec<Vec<String>> {
        if max_witnesses == 0 || depth > 12 {
            return Vec::new();
        }
        if tys.is_empty() {
            return if rows.is_empty() {
                vec![Vec::new()]
            } else {
                Vec::new()
            };
        }
        if rows.is_empty() {
            return vec![vec!["_".into(); tys.len()]];
        }
        let head_ty = self.resolve_base_type(&tys[0]);
        let tail_tys = &tys[1..];
        let wild = Pattern::Wildcard(Span::default());

        // Case 1: Tuple column — unpack tuple elements into leading columns and re-wrap witnesses.
        if let TypeExpr::Tuple(elem_tys, _) = &head_ty {
            let k = elem_tys.len();
            let mut sub_tys = Vec::with_capacity(k + tail_tys.len());
            sub_tys.extend(elem_tys.iter().cloned());
            sub_tys.extend(tail_tys.iter().cloned());

            let mut sub_rows = Vec::with_capacity(rows.len());
            for row in rows {
                let mut nr = Vec::with_capacity(k + row.len().saturating_sub(1));
                match &row[0] {
                    Pattern::Tuple(ps, _) if ps.len() == k => {
                        nr.extend(ps.iter().cloned());
                    }
                    p if self.pat_is_wildcard_for_exhaustiveness(p) => {
                        for _ in 0..k {
                            nr.push(wild.clone());
                        }
                    }
                    _ => continue,
                }
                nr.extend(row[1..].iter().cloned());
                sub_rows.push(nr);
            }
            let sub_missing =
                self.find_missing_pattern_rows(&sub_tys, &sub_rows, max_witnesses, depth + 1);
            return sub_missing
                .into_iter()
                .map(|mut w| {
                    let rest = w.split_off(k);
                    let tup = format!("({})", w.join(", "));
                    let mut out = Vec::with_capacity(1 + rest.len());
                    out.push(tup);
                    out.extend(rest);
                    out
                })
                .collect();
        }

        // Case 2: Finite enum / Option / Result / Bool column — specialize per constructor.
        if let Some(ctors) = self.finite_constructors_for_type(&head_ty) {
            let is_bool = matches!(&head_ty, TypeExpr::Named { name, .. } if name == "Bool");
            let mut missing = Vec::new();
            for (cname, payload_tys) in ctors {
                if missing.len() >= max_witnesses {
                    break;
                }
                let arity = payload_tys.len();
                let mut sub_tys = Vec::with_capacity(arity + tail_tys.len());
                sub_tys.extend(payload_tys.iter().cloned());
                sub_tys.extend(tail_tys.iter().cloned());

                let mut sub_rows = Vec::new();
                for row in rows {
                    let p0 = &row[0];
                    if self.pat_is_wildcard_for_exhaustiveness(p0) {
                        let mut nr = vec![wild.clone(); arity];
                        nr.extend(row[1..].iter().cloned());
                        sub_rows.push(nr);
                        continue;
                    }
                    if is_bool {
                        if let Pattern::Bool(b, _) = p0 {
                            if (*b && cname == "true") || (!*b && cname == "false") {
                                sub_rows.push(row[1..].to_vec());
                            }
                        }
                        continue;
                    }
                    match p0 {
                        Pattern::Variant { name, binding, .. } => {
                            let short = name.rsplit('.').next().unwrap_or(name);
                            if short == cname {
                                let mut nr = Vec::with_capacity(arity + row.len().saturating_sub(1));
                                if arity == 1 {
                                    if let Some(bn) = binding {
                                        nr.push(Pattern::Ident(bn.clone(), Span::default()));
                                    } else {
                                        nr.push(wild.clone());
                                    }
                                } else {
                                    for _ in 0..arity {
                                        nr.push(wild.clone());
                                    }
                                }
                                nr.extend(row[1..].iter().cloned());
                                sub_rows.push(nr);
                            }
                        }
                        Pattern::VariantMulti { name, patterns, .. } => {
                            let short = name.rsplit('.').next().unwrap_or(name);
                            if short == cname && patterns.len() == arity {
                                let mut nr = Vec::with_capacity(arity + row.len().saturating_sub(1));
                                nr.extend(patterns.iter().cloned());
                                nr.extend(row[1..].iter().cloned());
                                sub_rows.push(nr);
                            }
                        }
                        Pattern::Ident(s, _) if s == &cname => {
                            let mut nr = vec![wild.clone(); arity];
                            nr.extend(row[1..].iter().cloned());
                            sub_rows.push(nr);
                        }
                        _ => {}
                    }
                }

                let rem = max_witnesses - missing.len();
                let sub_missing =
                    self.find_missing_pattern_rows(&sub_tys, &sub_rows, rem, depth + 1);
                for mut w in sub_missing {
                    let rest = w.split_off(arity);
                    let head_str = if arity == 0 {
                        cname.clone()
                    } else {
                        format!("{}({})", cname, w.join(", "))
                    };
                    let mut out = Vec::with_capacity(1 + rest.len());
                    out.push(head_str);
                    out.extend(rest);
                    missing.push(out);
                }
            }
            return missing;
        }

        // Case 3: Infinite domain (Int, Text, Float, Record, etc.) — default matrix of wildcard rows.
        let default_rows: Vec<Vec<Pattern>> = rows
            .iter()
            .filter(|r| self.pat_is_wildcard_for_exhaustiveness(&r[0]))
            .map(|r| r[1..].to_vec())
            .collect();
        let sub_missing =
            self.find_missing_pattern_rows(tail_tys, &default_rows, max_witnesses, depth + 1);
        sub_missing
            .into_iter()
            .map(|rest| {
                let mut out = Vec::with_capacity(1 + rest.len());
                out.push("_".into());
                out.extend(rest);
                out
            })
            .collect()
    }

    fn check_match_exhaustiveness(
        &mut self,
        scrutinee_ty: &TypeExpr,
        arms: &[MatchArm],
        cur_fn: &FnDecl,
        span: Span,
    ) {
        let base = self.resolve_base_type(scrutinee_ty);
        if !self.type_has_finite_structure(&base) {
            return;
        }

        let strict_match = cur_fn.attrs.iter().any(|a| a.name == "verify.strict_match");
        if strict_match {
            for arm in arms {
                if arm.guard.is_none()
                    && arm
                        .patterns
                        .iter()
                        .any(|p| self.pat_is_wildcard_for_exhaustiveness(p))
                {
                    self.diagnostics.push(Diagnostic {
                        code: "E0302".into(),
                        message: format!(
                            "`@verify.strict_match` forbids catch-all wildcard pattern on `{}`: enumerate all cases explicitly",
                            base.display_name()
                        ),
                        span: arm.span,
                        notes: vec![
                            "remove the catch-all `_` arm or remove `@verify.strict_match` if a fallback policy is intended".into(),
                        ],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }

        let unguarded_rows: Vec<Vec<Pattern>> = arms
            .iter()
            .filter(|a| a.guard.is_none())
            .flat_map(|a| a.patterns.iter())
            .map(|p| vec![p.clone()])
            .collect();

        let missing = self.find_missing_pattern_rows(&[base.clone()], &unguarded_rows, 16, 0);
        if missing.is_empty() {
            self.proofs.push(ProofRecord {
                obligation: format!("exhaustive match on `{}`", base.display_name()),
                tier: ProofTier::L0Fast,
                span,
            });
        } else {
            let formatted: Vec<String> = missing
                .into_iter()
                .filter_map(|mut row| row.pop())
                .collect();
            self.diagnostics.push(Diagnostic {
                code: "E0301".into(),
                message: format!(
                    "non-exhaustive `match` on `{}`: missing pattern(s) {}",
                    base.display_name(),
                    formatted.join(", ")
                ),
                span,
                notes: vec!["handle all variants explicitly or add a wildcard `_ => ...` arm".into()],
                counterexample: BTreeMap::new(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_predicate_obligation(
        &mut self,
        pred: &Expr,
        self_val_expr: Option<&Expr>,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        context: &str,
        fail_code: &str,
        unknown_code: &str,
        span: Span,
    ) {
        let mut check_env = env.clone();
        let val_sym = self.alloc_val_symbol();
        let self_var_name = if let Some(se) = self_val_expr {
            check_env.remove_var_and_fields(&val_sym);
            let abs = env.eval_abs_int(se, None);
            check_env.set_int(val_sym.clone(), abs);
            if let Some(sk) = env.expr_float_scalar(se, None) {
                check_env.float_precisions.insert(val_sym.clone(), sk);
            }
            if let Some((lo, hi)) = env.eval_abs_float(se, None) {
                check_env.floats.insert(val_sym.clone(), (lo, hi));
            }
            if env.eval_is_finite(se, None) {
                check_env.finite_floats.insert(val_sym.clone());
            }
            Some(val_sym.as_str())
        } else {
            None
        };

        match check_env.check_predicate(pred, self_var_name) {
            L0Result::Proved => {
                self.proofs.push(ProofRecord {
                    obligation: context.to_string(),
                    tier: ProofTier::L0Fast,
                    span,
                });
            }
            L0Result::Disproved(reason) => {
                self.diagnostics.push(Diagnostic {
                    code: fail_code.into(),
                    message: format!("{} violated", context),
                    span,
                    notes: vec![reason],
                    counterexample: BTreeMap::new(),
                });
            }
            L0Result::Unknown => {
                let mut q = self.new_smt_query();
                self.declare_query_vars(&mut q, smt_int_vars);
                let mut subst = BTreeMap::new();
                if let Some(se) = self_val_expr {
                    let fvars = q.float_var_sorts();
                    let ffns = q.float_fn_sorts();
                    match crate::smt::expr_float_sort_with_aliases(
                        se,
                        &BTreeMap::new(),
                        &fvars,
                        &ffns,
                        &self.type_aliases,
                        Some(crate::smt::SmtSort::Float64),
                    ) {
                        Some(crate::smt::SmtSort::Float32) => q.declare_f32(val_sym.clone()),
                        Some(crate::smt::SmtSort::Float64 | crate::smt::SmtSort::Real) => {
                            q.declare_f64(val_sym.clone());
                        }
                        _ => {
                            let is_bool = matches!(&se.kind, ExprKind::Bool(_))
                                || matches!(&se.kind, ExprKind::Ident(n) if self.cur_bool_vars.contains(n));
                            if is_bool {
                                q.declare_bool(val_sym.clone());
                            } else {
                                q.declare_int(val_sym.clone());
                            }
                        }
                    }
                    subst.insert("self".into(), val_sym.clone());
                    if q.add_binding_eq(&val_sym, se, &BTreeMap::new()).is_err() {
                        self.diagnostics.push(Diagnostic {
                            code: unknown_code.into(),
                            message: format!("unproved {} (Fail-Closed)", context),
                            span,
                            notes: vec!["expression outside supported SMT fragment".into()],
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                }
                for (p, s) in smt_premises {
                    let _ = q.add_premise_expr(p, s);
                }
                if let Err(e) = q.set_goal_expr(pred, &subst) {
                    self.diagnostics.push(Diagnostic {
                        code: unknown_code.into(),
                        message: format!("unproved {} (Fail-Closed)", context),
                        span,
                        notes: vec![e],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                match q.solve() {
                    SmtOutcome::Proved => self.proofs.push(ProofRecord {
                        obligation: context.to_string(),
                        tier: ProofTier::L1Smt,
                        span,
                    }),
                    SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                        code: fail_code.into(),
                        message: format!("{} may be violated", context),
                        span,
                        notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                        counterexample: ce,
                    }),
                    SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                        code: unknown_code.into(),
                        message: format!("unproved {} (Fail-Closed)", context),
                        span,
                        notes: vec![msg],
                        counterexample: BTreeMap::new(),
                    }),
                }
            }
        }
    }

    fn check_record_construction(
        &mut self,
        rec: &RecordDecl,
        provided: &[(String, Expr)],
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        span: Span,
    ) {
        let mut local_env = env.clone();
        let mut local_vars = smt_int_vars.clone();
        let mut local_premises = smt_premises.to_vec();
        let mut field_exprs: BTreeMap<String, Expr> = BTreeMap::new();

        for (fname, fexpr) in provided {
            field_exprs.insert(fname.clone(), fexpr.clone());
        }

        for f in &rec.fields {
            let Some(val_expr) = field_exprs.get(&f.name) else {
                continue;
            };
            let abs = local_env.eval_abs_int(val_expr, None);
            local_env.set_int(f.name.clone(), abs);
            if let ExprKind::Ident(vname) = &val_expr.kind {
                let extra: Vec<String> = local_env
                    .proved_calls
                    .iter()
                    .filter_map(|c| {
                        let pat = format!("({})", vname);
                        if c.ends_with(&pat) {
                            Some(format!("{}({})", &c[..c.len() - pat.len()], f.name))
                        } else {
                            None
                        }
                    })
                    .collect();
                for e in extra {
                    local_env.proved_calls.insert(e);
                }
            }
            local_vars.insert(f.name.clone());
            let eq = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Eq,
                    left: Box::new(Expr {
                        kind: ExprKind::Ident(f.name.clone()),
                        span: val_expr.span,
                    }),
                    right: Box::new(val_expr.clone()),
                },
                span: val_expr.span,
            };
            local_premises.push((eq, BTreeMap::new()));
            // Propagate list/text length equality (`len(field) == len(val_var)`) for record invariants
            if matches!(
                self.resolve_base_type(&f.ty),
                TypeExpr::Named { ref name, .. } if name == "List" || name == "Text"
            ) {
                if let Some(src_var) = expr_simple_path(val_expr) {
                    let src_len = format!("len({})", src_var);
                    let dst_len = format!("len({})", f.name);
                    if src_len != dst_len {
                        local_env.set_int(dst_len.clone(), local_env.get_int(&src_len));
                        local_env.diffs.insert((dst_len.clone(), src_len.clone()), 0);
                        local_env.diffs.insert((src_len.clone(), dst_len.clone()), 0);
                        let mk_len = |arg: Expr| Expr {
                            kind: ExprKind::Call {
                                callee: Box::new(Expr {
                                    kind: ExprKind::Ident("len".into()),
                                    span: val_expr.span,
                                }),
                                args: vec![CallArg {
                                    name: None,
                                    value: arg,
                                }],
                            },
                            span: val_expr.span,
                        };
                        local_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(mk_len(Expr {
                                        kind: ExprKind::Ident(f.name.clone()),
                                        span: val_expr.span,
                                    })),
                                    right: Box::new(mk_len(val_expr.clone())),
                                },
                                span: val_expr.span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                }
            }
            // Propagate nested record field facts (e.g. `weight = Parameter.new(...)` -> `weight.rows == in_features`)
            if let TypeExpr::Named { name: sub_rname, .. } = self.resolve_base_type(&f.ty) {
                if let Some(sub_rec) = self.records.get(&sub_rname).cloned() {
                    let src_pfx = self
                        .cur_call_ret_syms
                        .get(&(val_expr.span.start, val_expr.span.end))
                        .cloned()
                        .or_else(|| expr_simple_path(val_expr));
                    if let Some(spfx) = src_pfx {
                        for sf in &sub_rec.fields {
                            let src_k = format!("{}.{}", spfx, sf.name);
                            let dst_k = format!("{}.{}", f.name, sf.name);
                            local_env.set_int(dst_k.clone(), local_env.get_int(&src_k));
                            if self.is_int_ty(&sf.ty) {
                                local_env.diffs.insert((dst_k.clone(), src_k.clone()), 0);
                                local_env.diffs.insert((src_k.clone(), dst_k.clone()), 0);
                                local_vars.insert(dst_k.clone());
                                local_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr {
                                                kind: ExprKind::Ident(dst_k),
                                                span: val_expr.span,
                                            }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Ident(src_k),
                                                span: val_expr.span,
                                            }),
                                        },
                                        span: val_expr.span,
                                    },
                                    BTreeMap::new(),
                                ));
                            }
                        }
                    }
                }
            }

            self.check_expr_satisfies_type(
                val_expr,
                &f.ty,
                &local_env,
                &local_vars,
                &local_premises,
                &format!("field `{}` of `{}`", f.name, rec.name),
                val_expr.span,
            );

            if let Some(pred) = &f.predicate {
                match local_env.check_predicate(pred, Some(&f.name)) {
                    L0Result::Proved => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("record `{}` field `{}` refinement", rec.name, f.name),
                            tier: ProofTier::L0Fast,
                            span: val_expr.span,
                        });
                    }
                    L0Result::Disproved(reason) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0412".into(),
                            message: format!(
                                "refinement constraint not satisfied for field `{}` of `{}`",
                                f.name, rec.name
                            ),
                            span: val_expr.span,
                            notes: vec![
                                reason,
                                format!("hint: use `{}.parse(...)` for unchecked runtime inputs", rec.name),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    L0Result::Unknown => {
                        let mut q = self.new_smt_query();
                        for v in &local_vars {
                            q.declare_int(v.clone());
                        }
                        for (p, s) in &local_premises {
                            let _ = q.add_premise_expr(p, s);
                        }
                        let mut subst = BTreeMap::new();
                        subst.insert("self".into(), f.name.clone());
                        if let Err(e) = q.set_goal_expr(pred, &subst) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0413".into(),
                                message: format!(
                                    "cannot statically prove refinement for `{}.{}` (Fail-Closed)",
                                    rec.name, f.name
                                ),
                                span: val_expr.span,
                                notes: vec![e],
                                counterexample: BTreeMap::new(),
                            });
                            continue;
                        }
                        match q.solve() {
                            SmtOutcome::Proved => {
                                self.proofs.push(ProofRecord {
                                    obligation: format!(
                                        "record `{}` field `{}` refinement",
                                        rec.name, f.name
                                    ),
                                    tier: ProofTier::L1Smt,
                                    span: val_expr.span,
                                });
                            }
                            SmtOutcome::Counterexample(ce) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0412".into(),
                                    message: format!(
                                        "refinement constraint not satisfied for field `{}` of `{}`",
                                        f.name, rec.name
                                    ),
                                    span: val_expr.span,
                                    notes: vec![
                                        "counterexample found by L1 SMT (Z3)".into(),
                                        format!("hint: use `{}.parse(...)` for unchecked runtime inputs", rec.name),
                                    ],
                                    counterexample: ce,
                                });
                            }
                            SmtOutcome::Unknown(msg) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0413".into(),
                                    message: format!(
                                        "unproved refinement for `{}.{}` (Fail-Closed)",
                                        rec.name, f.name
                                    ),
                                    span: val_expr.span,
                                    notes: vec![msg],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                }
            }
        }

        for wc in &rec.where_clauses {
            let rewritten = substitute_self_fields(wc);
            match local_env.check_predicate(&rewritten, None) {
                L0Result::Proved => {
                    self.proofs.push(ProofRecord {
                        obligation: format!("record `{}` invariant", rec.name),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                }
                L0Result::Disproved(reason) => {
                    self.diagnostics.push(Diagnostic {
                        code: "E0414".into(),
                        message: format!("record invariant not satisfied for `{}`", rec.name),
                        span,
                        notes: vec![reason],
                        counterexample: BTreeMap::new(),
                    });
                }
                L0Result::Unknown => {
                    let mut q = self.new_smt_query();
                    for v in &local_vars {
                        q.declare_int(v.clone());
                    }
                    for (p, s) in &local_premises {
                        let _ = q.add_premise_expr(p, s);
                    }
                    if q.set_goal_expr(&rewritten, &BTreeMap::new()).is_ok() {
                        match q.solve() {
                            SmtOutcome::Proved => self.proofs.push(ProofRecord {
                                obligation: format!("record `{}` invariant", rec.name),
                                tier: ProofTier::L1Smt,
                                span,
                            }),
                            SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                                code: "E0414".into(),
                                message: format!("record invariant not satisfied for `{}`", rec.name),
                                span,
                                notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                                counterexample: ce,
                            }),
                            SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                                code: "E0415".into(),
                                message: format!("unproved record invariant for `{}` (Fail-Closed)", rec.name),
                                span,
                                notes: vec![msg],
                                counterexample: BTreeMap::new(),
                            }),
                        }
                    }
                }
            }
        }
    }

    fn canonicalize_call_args(
        &mut self,
        kind_word: &str,
        label: &str,
        params: &[ParamDecl],
        args: &[CallArg],
        span: Span,
    ) -> (Vec<Option<ResolvedCallArg>>, bool) {
        match resolve_call_args(params, args, span) {
            Ok(resolved) => (resolved.into_iter().map(Some).collect(), true),
            Err(errs) => {
                for e in errs {
                    let (msg, err_span) = match e {
                        CallArgError::PositionalAfterNamed { span: s } => (
                            format!(
                                "positional argument cannot follow named argument in call to `{}`",
                                label
                            ),
                            s,
                        ),
                        CallArgError::UnknownNamed { name, span: s } => (
                            format!(
                                "unknown named argument `{}` for {} `{}`",
                                name, kind_word, label
                            ),
                            s,
                        ),
                        CallArgError::DuplicateArg { name, span: s } => (
                            format!(
                                "duplicate argument `{}` for {} `{}`",
                                name, kind_word, label
                            ),
                            s,
                        ),
                        CallArgError::TooManyPositional {
                            expected_min,
                            expected_max,
                            found,
                            span: s,
                        } => {
                            if expected_min == expected_max {
                                (
                                    format!(
                                        "{} `{}` expects {} argument(s), found {}",
                                        kind_word, label, expected_max, found
                                    ),
                                    s,
                                )
                            } else {
                                (
                                    format!(
                                        "{} `{}` expects at most {} argument(s), found {}",
                                        kind_word, label, expected_max, found
                                    ),
                                    s,
                                )
                            }
                        }
                        CallArgError::MissingRequired {
                            missing,
                            expected_min,
                            expected_max,
                            found,
                            span: s,
                        } => {
                            if expected_min == expected_max {
                                (
                                    format!(
                                        "{} `{}` expects {} argument(s), found {}",
                                        kind_word, label, expected_min, found
                                    ),
                                    s,
                                )
                            } else if expected_max == usize::MAX {
                                (
                                    format!(
                                        "{} `{}` missing required argument(s) `{}` (expects at least {} argument(s), found {})",
                                        kind_word,
                                        label,
                                        missing.join("`, `"),
                                        expected_min,
                                        found
                                    ),
                                    s,
                                )
                            } else {
                                (
                                    format!(
                                        "{} `{}` missing required argument(s) `{}` (expects {}-{} argument(s), found {})",
                                        kind_word,
                                        label,
                                        missing.join("`, `"),
                                        expected_min,
                                        expected_max,
                                        found
                                    ),
                                    s,
                                )
                            }
                        }
                    };
                    self.diagnostics.push(Diagnostic {
                        code: "E0202".into(),
                        message: msg,
                        span: err_span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                (resolve_call_args_best_effort(params, args), false)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_method_call_contract(
        &mut self,
        label: &str,
        mdecl: &FnDecl,
        recv: Option<&Expr>,
        args: &[CallArg],
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        span: Span,
    ) {
        if label == "TaskScope.spawn"
            || (label.ends_with(".spawn")
                && mdecl.params.get(1).is_some_and(|p| {
                    matches!(self.resolve_base_type(&p.ty), TypeExpr::Fn { .. })
                }))
        {
            if let Some(arg0) = args.first() {
                self.check_spawn_closure_send(&arg0.value, label, var_types);
            }
        }
        if cur_fn.is_pure && !mdecl.is_pure {
            self.diagnostics.push(Diagnostic {
                code: "E0610".into(),
                message: format!(
                    "purity violation: `pure fn {}` cannot call non-pure method `{}`",
                    cur_fn.name, label
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
        if cur_fn.attrs.iter().any(|a| a.name == "mem.no_heap")
            && !mdecl.attrs.iter().any(|a| a.name == "mem.no_heap")
        {
            self.diagnostics.push(Diagnostic {
                code: "E0701".into(),
                message: format!(
                    "`@mem.no_heap` contract violated in `{}`: method `{}` is not `@mem.no_heap`",
                    cur_fn.name, label
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }

        let has_self = recv.is_some() && mdecl.params.first().is_some_and(|p| p.name == "self");
        let explicit_params = if has_self {
            &mdecl.params[1..]
        } else {
            &mdecl.params[..]
        };

        if has_self {
            if let Some(r_expr) = recv {
                if mdecl.params[0].is_inout {
                    let root_var = match &r_expr.kind {
                        ExprKind::Ident(v) => Some(v.as_str()),
                        ExprKind::Field { target, .. } => match &target.kind {
                            ExprKind::Ident(v) => Some(v.as_str()),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(v) = root_var {
                        if !mutable_vars.contains(v) && var_types.contains_key(v) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0203".into(),
                                message: format!(
                                    "cannot call `inout self` method `{}` on immutable binding `{}`",
                                    label, v
                                ),
                                span: r_expr.span,
                                notes: vec![format!("declare `{}` with `var` or `inout`", v)],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
        }

        let (resolved_slots, arity_ok) =
            self.canonicalize_call_args("method", label, explicit_params, args, span);

        let mut param_arg_map: BTreeMap<String, Expr> = BTreeMap::new();
        let mut excl_inout_paths: Vec<(Vec<String>, Span, String)> = Vec::new();
        let mut excl_read_paths: Vec<(Vec<String>, Span, TypeExpr)> = Vec::new();
        let mut mutated_inout_targets: Vec<(String, TypeExpr)> = Vec::new();
        if let Some(r_expr) = recv {
            let eff_recv = if !matches!(r_expr.kind, ExprKind::Ident(_)) {
                self.cur_call_ret_syms
                    .get(&(r_expr.span.start, r_expr.span.end))
                    .map(|sym| Expr {
                        kind: ExprKind::Ident(sym.clone()),
                        span: r_expr.span,
                    })
                    .unwrap_or_else(|| r_expr.clone())
            } else {
                r_expr.clone()
            };
            param_arg_map.insert("self".into(), eff_recv);
            if let Some(rp) = extract_access_path(r_expr) {
                if has_self && mdecl.params[0].is_inout {
                    excl_inout_paths.push((rp, r_expr.span, "self".into()));
                    if let Some(rpath) = expr_simple_path(r_expr) {
                        let rty = self.infer_expr_type(r_expr, var_types);
                        mutated_inout_targets.push((rpath, rty));
                    }
                } else {
                    let rty = self.infer_expr_type(r_expr, var_types);
                    excl_read_paths.push((rp, r_expr.span, rty));
                }
            }
        }
        for (p, opt_ra) in explicit_params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            let eff_arg = if !ra.is_default && !matches!(a.value.kind, ExprKind::Ident(_)) {
                self.cur_call_ret_syms
                    .get(&(a.value.span.start, a.value.span.end))
                    .map(|sym| Expr {
                        kind: ExprKind::Ident(sym.clone()),
                        span: a.value.span,
                    })
                    .unwrap_or_else(|| a.value.clone())
            } else {
                a.value.clone()
            };
            param_arg_map.insert(p.name.clone(), eff_arg);
            if ra.is_default {
                self.check_expr_satisfies_type(
                    &a.value,
                    &p.ty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("default argument `{}` of `{}`", p.name, label),
                    span,
                );
                if let Some(pred) = &p.predicate {
                    self.check_predicate_obligation(
                        pred,
                        Some(&a.value),
                        env,
                        smt_int_vars,
                        smt_premises,
                        &format!("parameter `{}` predicate of `{}`", p.name, label),
                        "E0440",
                        "E0441",
                        span,
                    );
                }
                continue;
            }
            let eff_pty = p.effective_type();
            if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                self.check_lambda(params, ret_ty.as_ref(), body, Some(&eff_pty), var_types, a.value.span);
            }
            let actual_ty = self.infer_expr_type_expected(&a.value, Some(&eff_pty), var_types);
            if let Some(ap) = extract_access_path(&a.value) {
                if p.is_inout {
                    for (prev_p, _, prev_lbl) in &excl_inout_paths {
                        if access_paths_overlap(prev_p, &ap) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0820".into(),
                                message: format!(
                                    "Law of Exclusivity violation in `{}`: `inout` parameter `{}` (`{}`) overlaps with `inout` `{}` (`{}`)",
                                    label,
                                    p.name,
                                    ap.join("."),
                                    prev_lbl,
                                    prev_p.join(".")
                                ),
                                span: a.value.span,
                                notes: vec!["disjoint fields (e.g. `r.a`, `r.b`) are permitted, but overlapping mutable projections are forbidden".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    excl_inout_paths.push((ap, a.value.span, p.name.clone()));
                } else {
                    excl_read_paths.push((ap, a.value.span, actual_ty.clone()));
                }
            }
            if let TypeExpr::Dyn { interface, .. } = &eff_pty {
                if !self.type_implements(&actual_ty, interface) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0505".into(),
                        message: format!(
                            "argument `{}` of `{}`: type `{}` does not implement interface `{}`",
                            p.name,
                            label,
                            actual_ty.display_name(),
                            interface
                        ),
                        span: a.value.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            } else if p.is_variadic {
                if let ExprKind::List(ref elems) = a.value.kind {
                    for elem in elems {
                        let ety = self.infer_expr_type_expected(elem, Some(&p.ty), var_types);
                        if !self.types_compatible(&p.ty, &ety) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch for variadic argument `{}` of `{}`: expected `{}`, found `{}`",
                                    p.name,
                                    label,
                                    p.ty.display_name(),
                                    ety.display_name()
                                ),
                                span: elem.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        self.check_expr_satisfies_type(
                            elem,
                            &p.ty,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("variadic argument `{}` of `{}`", p.name, label),
                            elem.span,
                        );
                    }
                }
            } else if !self.types_compatible(&eff_pty, &actual_ty) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "type mismatch for argument `{}` of `{}`: expected `{}`, found `{}`",
                        p.name,
                        label,
                        eff_pty.display_name(),
                        actual_ty.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
            if p.is_inout {
                if let ExprKind::Ident(v) = &a.value.kind {
                    if active_mutate.as_deref() == Some(v.as_str()) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0502".into(),
                            message: format!(
                                "cannot pass `{}` (currently unsealed inside `mutate {}`) to `{}`",
                                v, v, label
                            ),
                            span: a.value.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if !mutable_vars.contains(v) && var_types.contains_key(v) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0203".into(),
                            message: format!(
                                "cannot pass immutable binding `{}` to `inout` parameter `{}` of `{}`",
                                v, p.name, label
                            ),
                            span: a.value.span,
                            notes: vec![format!("declare `{}` with `var`", v)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                if let Some(tpath) = expr_simple_path(&a.value) {
                    mutated_inout_targets.push((tpath, p.ty.clone()));
                }
            }
            if !p.is_variadic {
                self.check_expr_satisfies_type(
                    &a.value,
                    &eff_pty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("argument `{}` of `{}`", p.name, label),
                    a.value.span,
                );
            }
            if let Some(pred) = &p.predicate {
                self.check_predicate_obligation(
                    pred,
                    Some(&a.value),
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("parameter `{}` predicate of `{}`", p.name, label),
                    "E0440",
                    "E0441",
                    a.value.span,
                );
            }
        }
        for (ip, _, iname) in &excl_inout_paths {
            for (rp, rspan, rty) in &excl_read_paths {
                let is_scalar = matches!(
                    self.resolve_base_type(rty),
                    TypeExpr::Named { name, .. }
                        if matches!(
                            name.as_str(),
                            "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                            | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                            | "Float" | "Float32" | "Float64" | "Bool"
                        )
                );
                if access_paths_overlap(ip, rp) && (!is_scalar || (ip.len() == 1 && rp.len() == 1 && ip[0] == rp[0])) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0820".into(),
                        message: format!(
                            "Law of Exclusivity violation in `{}`: read argument `{}` aliases `inout` `{}` (`{}`)",
                            label,
                            rp.join("."),
                            iname,
                            ip.join(".")
                        ),
                        span: *rspan,
                        notes: vec!["copy the needed value into a separate `let` binding before mutating via `inout`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }
        for req in &mdecl.requires {
            let instantiated = substitute_expr_idents(req, &param_arg_map);
            self.check_predicate_obligation(
                &instantiated,
                None,
                env,
                smt_int_vars,
                smt_premises,
                &format!("precondition `requires` of `{}`", label),
                "E0440",
                "E0441",
                span,
            );
        }
        let mut inout_param_names = BTreeSet::new();
        if has_self && mdecl.params[0].is_inout {
            inout_param_names.insert("self".to_string());
        }
        for p in explicit_params {
            if p.is_inout {
                inout_param_names.insert(p.name.clone());
            }
        }
        self.apply_call_postconditions(
            label,
            mdecl,
            mdecl.ret_ty.as_ref(),
            arity_ok,
            &inout_param_names,
            &mutated_inout_targets,
            &param_arg_map,
            env,
            smt_int_vars,
            smt_premises,
            span,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_direct_fn_call(
        &mut self,
        fname: &str,
        fdecl: &FnDecl,
        args: &[CallArg],
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        span: Span,
    ) {
        let (resolved_slots, arity_ok) =
            self.canonicalize_call_args("function", fname, &fdecl.params, args, span);
        // Infer generic type parameter bindings (two-pass: non-lambda then lambda) & verify interface bounds!
        let mut inferred_tp: BTreeMap<String, TypeExpr> = BTreeMap::new();
        if !fdecl.type_params.is_empty() {
            for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
                let Some(ra) = opt_ra else { continue; };
                let a = &ra.arg;
                if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                    let aty = self.infer_expr_type(&a.value, var_types);
                    self.unify_type_pattern(&p.ty, &aty, &fdecl.type_params, &mut inferred_tp);
                }
            }
            self.expand_assoc_projections(&mut inferred_tp);
            for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
                let Some(ra) = opt_ra else { continue; };
                let a = &ra.arg;
                if matches!(a.value.kind, ExprKind::Lambda { .. }) {
                    let expected_pty = subst_type_expr(&p.ty, &inferred_tp);
                    let aty = self.infer_expr_type_expected(&a.value, Some(&expected_pty), var_types);
                    self.unify_type_pattern(&p.ty, &aty, &fdecl.type_params, &mut inferred_tp);
                }
            }
            self.expand_assoc_projections(&mut inferred_tp);
            for (tp, concrete_ty) in &inferred_tp {
                if let Some(bounds) = fdecl.type_param_bounds.get(tp) {
                    for b in bounds {
                        if !self.type_implements(concrete_ty, b) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0505".into(),
                                message: format!(
                                    "type `{}` does not implement interface `{}` required by `{}`",
                                    concrete_ty.display_name(),
                                    b,
                                    fname
                                ),
                                span,
                                notes: vec![format!("add `impl {} for {} {{ ... }}`", b, concrete_ty.display_name())],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
        }
        let mut inout_vars_seen = BTreeSet::new();
        let mut param_arg_map: BTreeMap<String, Expr> = BTreeMap::new();
        let mut mutated_inout_targets: Vec<(String, TypeExpr)> = Vec::new();
        for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            let eff_arg = if !ra.is_default && !matches!(a.value.kind, ExprKind::Ident(_)) {
                self.cur_call_ret_syms
                    .get(&(a.value.span.start, a.value.span.end))
                    .map(|sym| Expr {
                        kind: ExprKind::Ident(sym.clone()),
                        span: a.value.span,
                    })
                    .unwrap_or_else(|| a.value.clone())
            } else {
                a.value.clone()
            };
            param_arg_map.insert(p.name.clone(), eff_arg);
            let raw_eff_pty = p.effective_type();
            let expected_pty = if inferred_tp.is_empty() {
                raw_eff_pty
            } else {
                subst_type_expr(&raw_eff_pty, &inferred_tp)
            };
            let expected_elem_pty = if inferred_tp.is_empty() {
                p.ty.clone()
            } else {
                subst_type_expr(&p.ty, &inferred_tp)
            };
            if ra.is_default {
                self.check_expr_satisfies_type(
                    &a.value,
                    &expected_pty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("default argument `{}` of `{}`", p.name, fname),
                    span,
                );
                if let Some(pred) = &p.predicate {
                    self.check_predicate_obligation(
                        pred,
                        Some(&a.value),
                        env,
                        smt_int_vars,
                        smt_premises,
                        &format!("parameter `{}` predicate of `{}`", p.name, fname),
                        "E0440",
                        "E0441",
                        span,
                    );
                }
                continue;
            }
            if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                self.check_lambda(params, ret_ty.as_ref(), body, Some(&expected_pty), var_types, a.value.span);
            }
            let actual_ty = self.infer_expr_type_expected(&a.value, Some(&expected_pty), var_types);
            if let TypeExpr::Dyn { interface, .. } = &expected_pty {
                if !self.type_implements(&actual_ty, interface) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0505".into(),
                        message: format!(
                            "argument `{}` of `{}`: type `{}` does not implement interface `{}`",
                            p.name,
                            fname,
                            actual_ty.display_name(),
                            interface
                        ),
                        span: a.value.span,
                        notes: vec![format!("add `impl {} for {} {{ ... }}`", interface, actual_ty.display_name())],
                        counterexample: BTreeMap::new(),
                    });
                } else if !matches!(actual_ty, TypeExpr::Dyn { .. })
                    && cur_fn.attrs.iter().any(|at| at.name == "mem.no_heap")
                {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: boxing `{}` into `dyn {}` allocates",
                            cur_fn.name,
                            actual_ty.display_name(),
                            interface
                        ),
                        span: a.value.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            } else if p.is_variadic {
                if let ExprKind::List(ref elems) = a.value.kind {
                    for elem in elems {
                        let ety = self.infer_expr_type_expected(elem, Some(&expected_elem_pty), var_types);
                        if !self.types_compatible(&expected_elem_pty, &ety) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch for variadic argument `{}` of `{}`: expected `{}`, found `{}`",
                                    p.name,
                                    fname,
                                    expected_elem_pty.display_name(),
                                    ety.display_name()
                                ),
                                span: elem.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        self.check_expr_satisfies_type(
                            elem,
                            &expected_elem_pty,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("variadic argument `{}` of `{}`", p.name, fname),
                            elem.span,
                        );
                    }
                }
            } else if !self.types_compatible(&expected_pty, &actual_ty) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "type mismatch for argument `{}` of `{}`: expected `{}`, found `{}`",
                        p.name,
                        fname,
                        expected_pty.display_name(),
                        actual_ty.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
            if p.is_inout {
                if let ExprKind::Ident(v) = &a.value.kind {
                    if !inout_vars_seen.insert(v.clone()) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0501".into(),
                            message: format!(
                                "MVS exclusivity violation: variable `{}` passed to multiple `inout` parameters of `{}`",
                                v, fname
                            ),
                            span: a.value.span,
                            notes: vec!["Taut forbids overlapping mutable aliases".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if active_mutate.as_deref() == Some(v.as_str()) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0502".into(),
                            message: format!(
                                "cannot pass `{}` (currently unsealed inside `mutate {}`) to `{}`",
                                v, v, fname
                            ),
                            span: a.value.span,
                            notes: vec!["record invariant is temporarily suspended inside `mutate`".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if !mutable_vars.contains(v) && var_types.contains_key(v) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0203".into(),
                            message: format!(
                                "cannot pass immutable binding `{}` to `inout` parameter `{}` of `{}`",
                                v, p.name, fname
                            ),
                            span: a.value.span,
                            notes: vec![format!("declare `{}` with `var`", v)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                if let Some(tpath) = expr_simple_path(&a.value) {
                    mutated_inout_targets.push((tpath, expected_pty.clone()));
                }
            }
            if !p.is_variadic {
                self.check_expr_satisfies_type(
                    &a.value,
                    &expected_pty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("argument `{}` of `{}`", p.name, fname),
                    a.value.span,
                );
            }
            if let Some(pred) = &p.predicate {
                self.check_predicate_obligation(
                    pred,
                    Some(&a.value),
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("parameter `{}` predicate of `{}`", p.name, fname),
                    "E0440",
                    "E0441",
                    a.value.span,
                );
            }
        }
        // Law of Exclusivity (`E0820`): reject overlapping `inout` projections (`f(r, r.x)`)
        // and simultaneous mutable + read aliases (`f(inout r, r)`).
        let mut fn_inout_paths: Vec<(Vec<String>, Span, String)> = Vec::new();
        let mut fn_read_paths: Vec<(Vec<String>, Span, TypeExpr)> = Vec::new();
        for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            if ra.is_default {
                continue;
            }
            let a = &ra.arg;
            if let Some(ap) = extract_access_path(&a.value) {
                if p.is_inout {
                    for (prev_p, _, prev_name) in &fn_inout_paths {
                        if access_paths_overlap(prev_p, &ap)
                            && !(prev_p.len() == 1 && ap.len() == 1 && prev_p[0] == ap[0])
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0820".into(),
                                message: format!(
                                    "Law of Exclusivity violation in `{}`: `inout` argument `{}` (`{}`) overlaps with `inout` `{}` (`{}`)",
                                    fname,
                                    p.name,
                                    ap.join("."),
                                    prev_name,
                                    prev_p.join(".")
                                ),
                                span: a.value.span,
                                notes: vec!["disjoint fields (e.g. `r.a`, `r.b`) are permitted, but overlapping mutable projections are forbidden".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    fn_inout_paths.push((ap, a.value.span, p.name.clone()));
                } else {
                    let rty = self.infer_expr_type(&a.value, var_types);
                    fn_read_paths.push((ap, a.value.span, rty));
                }
            }
        }
        for (ip, _, iname) in &fn_inout_paths {
            for (rp, rspan, rty) in &fn_read_paths {
                let is_scalar = matches!(
                    self.resolve_base_type(rty),
                    TypeExpr::Named { name, .. }
                        if matches!(
                            name.as_str(),
                            "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                            | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                            | "Float" | "Float32" | "Float64" | "Bool"
                        )
                );
                if access_paths_overlap(ip, rp) && (!is_scalar || (ip.len() == 1 && rp.len() == 1 && ip[0] == rp[0])) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0820".into(),
                        message: format!(
                            "Law of Exclusivity violation in `{}`: read argument `{}` aliases `inout` parameter `{}` (`{}`)",
                            fname,
                            rp.join("."),
                            iname,
                            ip.join(".")
                        ),
                        span: *rspan,
                        notes: vec!["copy the needed value into a separate `let` binding before mutating via `inout`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }
        for req in &fdecl.requires {
            let instantiated = substitute_expr_idents(req, &param_arg_map);
            self.check_predicate_obligation(
                &instantiated,
                None,
                env,
                smt_int_vars,
                smt_premises,
                &format!("precondition `requires` of `{}`", fname),
                "E0440",
                "E0441",
                span,
            );
        }
        let inout_param_names: BTreeSet<String> = fdecl
            .params
            .iter()
            .filter(|p| p.is_inout)
            .map(|p| p.name.clone())
            .collect();
        let inst_ret_ty = fdecl.ret_ty.as_ref().map(|rt| {
            if inferred_tp.is_empty() {
                rt.clone()
            } else {
                subst_type_expr(rt, &inferred_tp)
            }
        });
        self.apply_call_postconditions(
            fname,
            fdecl,
            inst_ret_ty.as_ref(),
            arity_ok,
            &inout_param_names,
            &mutated_inout_targets,
            &param_arg_map,
            env,
            smt_int_vars,
            smt_premises,
            span,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_indirect_fn_call(
        &mut self,
        label: &str,
        expected_params: &[TypeExpr],
        args: &[CallArg],
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) {
        if args.len() != expected_params.len() {
            self.diagnostics.push(Diagnostic {
                code: "E0202".into(),
                message: format!(
                    "function value `{}` expects {} argument(s), found {}",
                    label,
                    expected_params.len(),
                    args.len()
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
        for (idx, (ep, a)) in expected_params.iter().zip(args.iter()).enumerate() {
            if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                self.check_lambda(params, ret_ty.as_ref(), body, Some(ep), var_types, a.value.span);
            }
            let actual = self.infer_expr_type_expected(&a.value, Some(ep), var_types);
            if !self.types_compatible(ep, &actual) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "type mismatch calling `{}`: expected `{}`, found `{}`",
                        label,
                        ep.display_name(),
                        actual.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            } else {
                self.check_expr_satisfies_type(
                    &a.value,
                    ep,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("argument #{} of higher-order `{}`", idx + 1, label),
                    a.value.span,
                );
            }
        }
    }

    fn check_variant_ctor_args(
        &mut self,
        label: &str,
        vi: &VariantInfo,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) {
        if args.len() != vi.payload_tys.len() {
            self.diagnostics.push(Diagnostic {
                code: "E0202".into(),
                message: format!(
                    "variant `{}` expects {} argument(s), found {}",
                    label,
                    vi.payload_tys.len(),
                    args.len()
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
        let mut esubst = BTreeMap::new();
        if let Some(ed) = self.enums.get(&vi.enum_name).cloned() {
            if !ed.type_params.is_empty() {
                for (pty, a) in vi.payload_tys.iter().zip(args.iter()) {
                    let aty = self.infer_expr_type(&a.value, var_types);
                    self.unify_type_pattern(pty, &aty, &ed.type_params, &mut esubst);
                }
                for (tp, ta) in &esubst {
                    if ta.display_name() != "Any" && !self.cur_type_params.contains(&ta.display_name()) {
                        if let Some(bounds) = ed.type_param_bounds.get(tp) {
                            for b in bounds {
                                if !self.type_implements(ta, b) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0505".into(),
                                        message: format!(
                                            "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                            ta.display_name(),
                                            b,
                                            tp,
                                            ed.name
                                        ),
                                        span,
                                        notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        for (pty, a) in vi.payload_tys.iter().zip(args.iter()) {
            let expected = if esubst.is_empty() {
                pty.clone()
            } else {
                subst_type_expr(pty, &esubst)
            };
            let actual_ty = self.infer_expr_type(&a.value, var_types);
            if !self.types_compatible(&expected, &actual_ty) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "variant `{}` payload expects `{}`, found `{}`",
                        label,
                        expected.display_name(),
                        actual_ty.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
        }
    }

    fn check_lambda(
        &mut self,
        params: &[LambdaParam],
        ret_ty: Option<&TypeExpr>,
        body: &Expr,
        expected: Option<&TypeExpr>,
        outer_var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) {
        let (exp_params, exp_ret): (Vec<TypeExpr>, Option<TypeExpr>) =
            match expected.map(|t| self.resolve_base_type(t)) {
                Some(TypeExpr::Fn { params: ep, ret: er, .. }) => (ep, er.map(|r| *r)),
                _ => (Vec::new(), None),
            };
        let mut lam_vars = outer_var_types.clone();
        let mut lam_env = L0Env {
            pure_fns: self.pure_fns.clone(),
            pure_fn_overloads: self.pure_fn_overloads.clone(),
            type_aliases: self.type_aliases.clone(),
            ..Default::default()
        };
        let mut lam_smt_vars = BTreeSet::new();
        let mut lam_premises = Vec::new();
        let prev_shadowed_consts = self.cur_shadowed_consts.clone();
        let prev_used_idents = self.cur_used_idents.clone();
        let prev_call_ret_syms = std::mem::take(&mut self.cur_call_ret_syms);
        let mut lam_scope: BTreeSet<String> = outer_var_types.keys().cloned().collect();
        for cname in self.consts.keys() {
            lam_scope.insert(cname.clone());
            self.cur_used_idents.insert(cname.clone());
        }
        for k in outer_var_types.keys() {
            self.cur_used_idents.insert(k.clone());
        }
        for p in params {
            self.cur_used_idents.insert(p.name.clone());
        }
        collect_all_idents_expr(body, &mut self.cur_used_idents);
        for reserved in ["result", "__val", "self", "__elem__"] {
            lam_scope.insert(reserved.to_string());
            self.cur_used_idents.insert(reserved.to_string());
        }
        let mut lam_canon_map = BTreeMap::new();
        for (i, p) in params.iter().enumerate() {
            let pty = p
                .ty
                .clone()
                .or_else(|| exp_params.get(i).cloned())
                .unwrap_or_else(|| named_ty("Any"));
            if p.name != "_" {
                if self.consts.contains_key(&p.name) {
                    self.cur_shadowed_consts.insert(p.name.clone());
                }
                let eff_name = if p.name == "result" || p.name.contains("__") {
                    let fresh = self.fresh_internal_name("__up");
                    lam_canon_map.insert(p.name.clone(), fresh.clone());
                    fresh
                } else {
                    p.name.clone()
                };
                lam_scope.insert(p.name.clone());
                lam_scope.insert(eff_name.clone());
                self.cur_used_idents.insert(eff_name.clone());
                lam_vars.insert(eff_name.clone(), pty.clone());
                self.assume_type_facts(&eff_name, &pty, &mut lam_env, &mut lam_smt_vars, &mut lam_premises);
            }
        }
        let empty_old = BTreeMap::new();
        let alpha_lam_body =
            self.alpha_rename_expr_with_init(body, &lam_scope, &lam_canon_map, &empty_old);
        let body = &alpha_lam_body;
        let effective_ret = ret_ty.cloned().or(exp_ret);
        let synth_fn = FnDecl {
            attrs: vec![],
            is_pub: false,
            is_pure: false,
            is_async: false,
            is_test: false,
            is_unsafe: false,
            is_comptime: false,
            is_ghost: false,
            name: "<lambda>".into(),
            type_params: vec![],
            type_param_bounds: BTreeMap::new(),
            params: vec![],
            ret_ty: effective_ret.clone(),
            requires: vec![],
            ensures: vec![],
            body: Block { stmts: vec![], tail: None, span },
            span,
        };
        let mut lam_mut = self.cur_outer_mutable_vars.clone();
        for p in params {
            lam_mut.remove(&p.name);
        }
        let mut lam_saw_return = false;
        self.check_expr(
            body,
            &synth_fn,
            &mut lam_env,
            &mut lam_smt_vars,
            &mut lam_premises,
            &lam_vars,
            &lam_mut,
            &None,
            &mut lam_saw_return,
        );
        if let Some(rt) = ret_ty {
            let actual = self.infer_expr_type_expected(body, Some(rt), &lam_vars);
            if !self.types_compatible(rt, &actual) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "lambda return type mismatch: expected `{}`, found `{}`",
                        rt.display_name(),
                        actual.display_name()
                    ),
                    span: body.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
        }
        if let Some(eff_rt) = &effective_ret {
            self.check_expr_satisfies_type(
                body,
                eff_rt,
                &lam_env,
                &lam_smt_vars,
                &lam_premises,
                "higher-order lambda return",
                body.span,
            );
        }
        let _ = &mut lam_mut;
        self.cur_shadowed_consts = prev_shadowed_consts;
        self.cur_used_idents = prev_used_idents;
        self.cur_call_ret_syms = prev_call_ret_syms;
    }

    #[allow(clippy::too_many_arguments)]
    fn check_expr_satisfies_type(
        &mut self,
        expr: &Expr,
        ty: &TypeExpr,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        context: &str,
        span: Span,
    ) {
        let TypeExpr::Named { name, .. } = ty else {
            return;
        };
        // Check exact-width scalar range bounds (e.g. `let x UInt8 = 256` rejected at L0!)
        if let Some(sk) = ScalarKind::from_name(name) {
            if sk.is_int() && sk != ScalarKind::I64 {
                if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                    let abs = if sk == ScalarKind::U64 {
                        if let ExprKind::Int(n) = &expr.kind {
                            AbsInt::exact((*n as u64) as i128)
                        } else {
                            env.eval_abs_int(expr, None)
                        }
                    } else {
                        env.eval_abs_int(expr, None)
                    };
                    if abs.interval.max < lo || abs.interval.min > hi {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!(
                                "{} violates range of `{}` ({}..={})",
                                context, name, lo, hi
                            ),
                            span,
                            notes: vec![format!(
                                "value interval [{}, {}] is outside {}..={}",
                                abs.interval.min, abs.interval.max, lo, hi
                            )],
                            counterexample: BTreeMap::new(),
                        });
                    } else if abs.interval.min >= lo && abs.interval.max <= hi {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} fits in `{}` ({}..={})", context, name, lo, hi),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                    }
                }
            }
            return;
        }
        let Some(pred_owned) = self.resolve_alias_predicate(ty) else {
            return;
        };
        let pred = &pred_owned;

        // Float refinement verification: structural branch/block/match decomposition -> L0 -> L1 Z3 IEEE-754!
        if self.is_float_ty(ty) {
            if let ExprKind::If { cond, then_block, else_branch: Some(eb) } = &expr.kind {
                let mut cond_muts = BTreeSet::new();
                self.collect_mutated_targets_in_expr_opt(cond, None, &mut cond_muts);
                if cond_muts.is_empty() {
                    let diag_before = self.diagnostics.len();
                    let proofs_before = self.proofs.len();
                    let mut then_env = env.clone();
                    then_env.assume_expr(cond, None);
                    then_env.assume_float_expr(cond, None);
                    let mut then_prems = smt_premises.to_vec();
                    if self.expr_smt_encodable(cond) {
                        then_prems.push((cond.as_ref().clone(), BTreeMap::new()));
                    }
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    let mut else_env = env.clone();
                    else_env.assume_expr(&neg_cond, None);
                    else_env.assume_float_expr(&neg_cond, None);
                    let mut else_prems = smt_premises.to_vec();
                    if self.expr_smt_encodable(&neg_cond) {
                        else_prems.push((neg_cond, BTreeMap::new()));
                    }
                    let then_expr = Expr {
                        kind: ExprKind::Block(then_block.clone()),
                        span: then_block.span,
                    };
                    self.check_expr_satisfies_type(
                        &then_expr,
                        ty,
                        &then_env,
                        smt_int_vars,
                        &then_prems,
                        context,
                        span,
                    );
                    self.check_expr_satisfies_type(
                        eb,
                        ty,
                        &else_env,
                        smt_int_vars,
                        &else_prems,
                        context,
                        span,
                    );
                    if self.diagnostics.len() == diag_before {
                        return;
                    }
                    self.diagnostics.truncate(diag_before);
                    self.proofs.truncate(proofs_before);
                }
            } else if let ExprKind::Block(blk) = &expr.kind {
                let only_pure_lets = blk
                    .stmts
                    .iter()
                    .all(|s| matches!(s, Stmt::Let { .. } | Stmt::Expr { .. }));
                if only_pure_lets {
                    if let Some(tail_e) = &blk.tail {
                        let mut invalidated: BTreeSet<String> = blk
                            .stmts
                            .iter()
                            .filter_map(|s| match s {
                                Stmt::Let { name, .. } => Some(name.clone()),
                                _ => None,
                            })
                            .collect();
                        self.collect_mutated_targets_in_block_opt(blk, None, &mut invalidated);
                        let mut inner_env = env.clone();
                        for s in &invalidated {
                            inner_env.remove_var_and_fields(s);
                        }
                        let inner_prems: Vec<(Expr, BTreeMap<String, String>)> = if invalidated.is_empty() {
                            smt_premises.to_vec()
                        } else {
                            smt_premises
                                .iter()
                                .filter(|(p, sub)| {
                                    !invalidated
                                        .iter()
                                        .any(|tgt| premise_mentions_target(p, sub, tgt))
                                })
                                .cloned()
                                .collect()
                        };
                        let diag_before = self.diagnostics.len();
                        let proofs_before = self.proofs.len();
                        self.check_expr_satisfies_type(
                            tail_e,
                            ty,
                            &inner_env,
                            smt_int_vars,
                            &inner_prems,
                            context,
                            span,
                        );
                        if self.diagnostics.len() == diag_before {
                            return;
                        }
                        self.diagnostics.truncate(diag_before);
                        self.proofs.truncate(proofs_before);
                    }
                }
            } else if let ExprKind::Match { scrutinee, arms } = &expr.kind {
                if !arms.is_empty() {
                    let diag_before = self.diagnostics.len();
                    let proofs_before = self.proofs.len();
                    let mut prior_muts = BTreeSet::new();
                    self.collect_mutated_targets_in_expr_opt(scrutinee, None, &mut prior_muts);
                    for arm in arms {
                        if let Some(g) = &arm.guard {
                            self.collect_mutated_targets_in_expr_opt(g, None, &mut prior_muts);
                        }
                        let mut bound = BTreeSet::new();
                        for pat in &arm.patterns {
                            collect_pattern_bindings(pat, &mut bound);
                        }
                        let mut arm_env = env.clone();
                        for b in bound.iter().chain(prior_muts.iter()) {
                            arm_env.remove_var_and_fields(b);
                        }
                        let arm_prems: Vec<(Expr, BTreeMap<String, String>)> =
                            if bound.is_empty() && prior_muts.is_empty() {
                                smt_premises.to_vec()
                            } else {
                                smt_premises
                                    .iter()
                                    .filter(|(p, sub)| {
                                        !bound.iter().chain(prior_muts.iter()).any(|tgt| {
                                            premise_mentions_target(p, sub, tgt)
                                        })
                                    })
                                    .cloned()
                                    .collect()
                            };
                        self.check_expr_satisfies_type(
                            &arm.body,
                            ty,
                            &arm_env,
                            smt_int_vars,
                            &arm_prems,
                            context,
                            span,
                        );
                    }
                    if self.diagnostics.len() == diag_before {
                        return;
                    }
                    self.diagnostics.truncate(diag_before);
                    self.proofs.truncate(proofs_before);
                }
            }
            let val_fscalar = self.float_scalar_of_ty(ty);
            let val_fsort = self
                .float_sort_of_ty(ty)
                .unwrap_or(crate::smt::SmtSort::Float64);
            if let Some(fval) = eval_const_float_for_scalar(
                expr,
                &self.consts,
                &self.cur_shadowed_consts,
                val_fscalar,
            ) {
                match check_float_refinement_l0(pred, fval) {
                    Some(true) => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies float refinement `{}`", context, name),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                        return;
                    }
                    Some(false) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!(
                                "{} ({}) violates float refinement `{}`",
                                context, fval, name
                            ),
                            span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                    None => {}
                }
            }
            // Strip `is_finite(self)` conjuncts when L0 already proves `expr` is finite (in its actual precision!).
            let expr_is_finite = env.eval_is_finite_with_prec(expr, None, val_fscalar);
            let stripped_pred_owned: Option<Expr> = if expr_is_finite {
                strip_is_finite_conjuncts(pred)
            } else {
                None
            };
            let effective_pred: &Expr = match &stripped_pred_owned {
                Some(ep) => ep,
                None => pred,
            };
            let val_sym = self.alloc_val_symbol();
            // L0 symbolic finiteness & predicate check (handles `is_finite(self)` / `FiniteFloat`!)
            {
                let mut fenv = env.clone();
                fenv.remove_var_and_fields(&val_sym);
                if let Some(sk) = val_fscalar {
                    fenv.float_precisions.insert(val_sym.clone(), sk);
                }
                if expr_is_finite {
                    fenv.finite_floats.insert(val_sym.clone());
                }
                if let Some((lo, hi)) = env.eval_abs_float_with_prec(expr, None, val_fscalar) {
                    fenv.floats.insert(val_sym.clone(), (lo, hi));
                }
                if fenv.check_predicate(effective_pred, Some(&val_sym)) == L0Result::Proved {
                    self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies float refinement `{}`", context, name),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                    return;
                }
            }
            // L0 symbolic float interval check (strictly sound for convex predicates & finite intervals
            // computed in the expression's ACTUAL precision — `Float64` or `Float32`!)
            if matches!(val_fscalar, Some(ScalarKind::F64 | ScalarKind::F32)) {
                if let Some((lo, hi)) = env.eval_abs_float_with_prec(expr, None, val_fscalar) {
                    if lo.is_finite()
                        && hi.is_finite()
                        && lo <= hi
                        && check_float_interval_l0(effective_pred, lo, hi) == Some(true)
                    {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies float refinement `{}` (interval [{}, {}])", context, name, lo, hi),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                        return;
                    }
                }
            }
            // L1 Z3 IEEE-754 Floating-Point symbolic proof (`Float64`/`Float32`), with sound
            // Stage-1 dead-binding pruning (avoids bit-blasting unrelated `fp.div`/`fp.mul` locals)
            // and sound IEEE-754 RNE Real-abstraction fallback ONLY when `QF_FP` returns `Unknown`
            // on provably finite & bounded variables (never overriding a `Counterexample`!).
            let mut fail_note: String = "expression outside supported float SMT fragment".into();
            if self.expr_smt_encodable(expr) {
                let mut subst = BTreeMap::new();
                subst.insert("self".into(), val_sym.clone());
                let mut needed_vars = BTreeSet::new();
                collect_expr_var_refs(expr, &BTreeMap::new(), &mut needed_vars);
                collect_expr_var_refs(pred, &subst, &mut needed_vars);

                let run_float_smt = |prems: &[(Expr, BTreeMap<String, String>)]| -> Result<SmtOutcome, String> {
                    let mut q = self.new_smt_query();
                    self.declare_query_vars(&mut q, smt_int_vars);
                    match val_fsort {
                        crate::smt::SmtSort::Float32 => q.declare_f32(val_sym.clone()),
                        _ => q.declare_f64(val_sym.clone()),
                    }
                    for (p, s) in prems {
                        let _ = q.add_premise_expr(p, s);
                    }
                    q.add_binding_eq(&val_sym, expr, &BTreeMap::new())?;
                    q.set_goal_expr(pred, &subst)?;
                    Ok(q.solve())
                };

                // Stage 1 (strictly sound subset): keep only premises relevant to `needed_vars`
                // and drop dead `(__smt_bind_eq lhs rhs)` bindings for unrelated variables.
                let relevant_prems: Vec<(Expr, BTreeMap<String, String>)> = smt_premises
                    .iter()
                    .filter(|(p, s)| {
                        if let ExprKind::Call { callee, args } = &p.kind {
                            if matches!(&callee.kind, ExprKind::Ident(f) if f == "__smt_bind_eq")
                                && args.len() == 2
                            {
                                let mut lhs_vars = BTreeSet::new();
                                collect_expr_var_refs(&args[0].value, s, &mut lhs_vars);
                                return !lhs_vars.is_disjoint(&needed_vars);
                            }
                        }
                        let mut pvars = BTreeSet::new();
                        collect_expr_var_refs(p, s, &mut pvars);
                        !pvars.is_disjoint(&needed_vars)
                    })
                    .cloned()
                    .collect();

                let stage1_outcome = if relevant_prems.len() < smt_premises.len() {
                    run_float_smt(&relevant_prems)
                } else {
                    Err("skip".into())
                };
                if matches!(stage1_outcome, Ok(SmtOutcome::Proved)) {
                    self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies float refinement `{}`", context, name),
                        tier: ProofTier::L1Smt,
                        span,
                    });
                    return;
                }

                // Stage 2: full premises (required before emitting Counterexample or Unknown!)
                match run_float_smt(smt_premises) {
                    Ok(SmtOutcome::Proved) => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies float refinement `{}`", context, name),
                            tier: ProofTier::L1Smt,
                            span,
                        });
                        return;
                    }
                    Ok(SmtOutcome::Counterexample(ce)) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!("{} may violate float refinement `{}`", context, name),
                            span,
                            notes: vec!["counterexample found by L1 SMT (Z3 IEEE-754)".into()],
                            counterexample: ce,
                        });
                        return;
                    }
                    Ok(SmtOutcome::Unknown(msg)) => {
                        if let Some(bounds) = self.collect_bounded_floats_for_expr(expr, env) {
                            if crate::smt::try_prove_bounded_ieee_real_abstraction(
                                expr,
                                effective_pred,
                                &subst,
                                &val_sym,
                                &bounds,
                                smt_premises,
                                &self.smt_pure_fns,
                            ) {
                                self.proofs.push(ProofRecord {
                                    obligation: format!(
                                        "{} satisfies float refinement `{}`",
                                        context, name
                                    ),
                                    tier: ProofTier::L1Smt,
                                    span,
                                });
                                return;
                            }
                        }
                        fail_note = msg;
                    }
                    Err(e) => {
                        fail_note = e;
                    }
                }
            }
            // Fail-Closed: never silently accept an unproved float refinement!
            self.diagnostics.push(Diagnostic {
                code: "E0411".into(),
                message: format!(
                    "unproved float refinement `{}` for {} (Fail-Closed)",
                    name, context
                ),
                span,
                notes: vec![fail_note],
                counterexample: BTreeMap::new(),
            });
            return;
        }

        // Record-level refinement alias fast path (e.g. `type Matrix[R, C] = Tensor2D where self.rows == R && self.cols == C`):
        // Supports `Ident(v)`, `RecordLit { fields }`, and `Call` (instantiating callee `ensures` & return refinement)!
        let pred_uses_self_field = expr_mentions_self_field(pred);
        if pred_uses_self_field {
            let mut extra_smt_premises: Vec<(Expr, BTreeMap<String, String>)> = Vec::new();
            let mut extra_smt_vars: BTreeSet<String> = BTreeSet::new();
            let (l0_res, l1_goal, l1_subst) = if let Some(crs) = self
                .cur_call_ret_syms
                .get(&(expr.span.start, expr.span.end))
                .cloned()
            {
                let mut s = BTreeMap::new();
                s.insert("self".into(), crs.clone());
                (env.check_predicate(pred, Some(&crs)), pred.clone(), s)
            } else {
                match &expr.kind {
                ExprKind::Ident(vname) => {
                    let mut s = BTreeMap::new();
                    s.insert("self".into(), vname.clone());
                    (env.check_predicate(pred, Some(vname)), pred.clone(), s)
                }
                ExprKind::RecordLit { fields, .. } => {
                    let rewritten = substitute_self_fields_from_lit(pred, fields);
                    (env.check_predicate(&rewritten, None), rewritten, BTreeMap::new())
                }
                ExprKind::Call { callee, args } => {
                    let fd_opt = self
                        .cur_resolved_calls
                        .get(&(expr.span.start, expr.span.end))
                        .cloned()
                        .or_else(|| match &callee.kind {
                            ExprKind::Ident(fnm) => self.all_fns.get(fnm).cloned().or_else(|| {
                                if self.is_known_type_name(fnm) {
                                    self.resolve_assoc_method_sig(fnm, "new")
                                } else {
                                    None
                                }
                            }),
                            ExprKind::Field { target, field } => {
                                if let ExprKind::Ident(tname) = &target.kind {
                                    self.resolve_assoc_method_sig(tname, field)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        });
                    if let Some(fdecl) = fd_opt {
                        let mut call_env = env.clone();
                        let res_sym = "__call_res".to_string();
                        extra_smt_vars.insert(res_sym.clone());
                        if let Some(rt) = &fdecl.ret_ty {
                            self.assume_type_facts(
                                &res_sym,
                                rt,
                                &mut call_env,
                                &mut extra_smt_vars,
                                &mut extra_smt_premises,
                            );
                        }
                        if !fdecl.ensures.is_empty() {
                            if let Ok(resolved) = resolve_call_args(&fdecl.params, args, span) {
                                let mut map = BTreeMap::new();
                                map.insert(
                                    "result".to_string(),
                                    Expr { kind: ExprKind::Ident(res_sym.clone()), span },
                                );
                                for (p, ra) in fdecl.params.iter().zip(resolved.iter()) {
                                    map.insert(p.name.clone(), ra.arg.value.clone());
                                }
                                for ens in &fdecl.ensures {
                                    let inst = substitute_expr_idents(ens, &map);
                                    call_env.assume_expr(&inst, None);
                                    extra_smt_premises.push((inst, BTreeMap::new()));
                                }
                            }
                        }
                        let mut s = BTreeMap::new();
                        s.insert("self".into(), res_sym.clone());
                        (call_env.check_predicate(pred, Some(&res_sym)), pred.clone(), s)
                    } else {
                        (L0Result::Unknown, pred.clone(), BTreeMap::new())
                    }
                }
                _ => (L0Result::Unknown, pred.clone(), BTreeMap::new()),
            }
            };
            match l0_res {
                L0Result::Proved => {
                    self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies `{}`", context, name),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                    return;
                }
                L0Result::Disproved(reason) => {
                    self.diagnostics.push(Diagnostic {
                        code: "E0410".into(),
                        message: format!("{} violates refinement type `{}`", context, name),
                        span,
                        notes: vec![reason],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                L0Result::Unknown => {
                    let mut q = self.new_smt_query();
                    self.declare_query_vars(&mut q, smt_int_vars);
                    for v in &extra_smt_vars {
                        if v != "_"
                            && !self.cur_float_sorts.contains_key(v)
                            && !self.cur_bool_vars.contains(v)
                        {
                            q.declare_int(v.clone());
                        }
                    }
                    for (p, s) in smt_premises.iter().chain(extra_smt_premises.iter()) {
                        let _ = q.add_premise_expr(p, s);
                    }
                    if let Err(e) = q.set_goal_expr(&l1_goal, &l1_subst) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0411".into(),
                            message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                            span,
                            notes: vec![e],
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                    match q.solve() {
                        SmtOutcome::Proved => self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies `{}`", context, name),
                            tier: ProofTier::L1Smt,
                            span,
                        }),
                        SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!("{} may violate refinement type `{}`", context, name),
                            span,
                            notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                            counterexample: ce,
                        }),
                        SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                            code: "E0411".into(),
                            message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                            span,
                            notes: vec![msg],
                            counterexample: BTreeMap::new(),
                        }),
                    }
                    return;
                }
            }
        }

        let val_sym = self.alloc_val_symbol();
        let mut check_env = env.clone();
        check_env.remove_var_and_fields(&val_sym);
        let call_ret_opt = self
            .cur_call_ret_syms
            .get(&(expr.span.start, expr.span.end))
            .cloned();
        if let Some(crs) = &call_ret_opt {
            check_env.rename_symbol(crs, &val_sym);
        } else {
            let abs = env.eval_abs_int(expr, None);
            check_env.set_int(val_sym.clone(), abs);
        }
        if let ExprKind::Ident(vname) = &expr.kind {
            let extra: Vec<String> = env
                .proved_calls
                .iter()
                .filter_map(|c| {
                    let pat = format!("({})", vname);
                    if c.ends_with(&pat) {
                        Some(format!("{}({})", &c[..c.len() - pat.len()], val_sym))
                    } else {
                        None
                    }
                })
                .collect();
            for e in extra {
                check_env.proved_calls.insert(e);
            }
        }

        match check_env.check_predicate(pred, Some(&val_sym)) {
            L0Result::Proved => {
                self.proofs.push(ProofRecord {
                    obligation: format!("{} satisfies `{}`", context, name),
                    tier: ProofTier::L0Fast,
                    span,
                });
            }
            L0Result::Disproved(reason) => {
                self.diagnostics.push(Diagnostic {
                    code: "E0410".into(),
                    message: format!("{} violates refinement type `{}`", context, name),
                    span,
                    notes: vec![reason],
                    counterexample: BTreeMap::new(),
                });
            }
            L0Result::Unknown => {
                let mut q = self.new_smt_query();
                self.declare_query_vars(&mut q, smt_int_vars);
                q.declare_int(val_sym.clone());
                for (p, s) in smt_premises {
                    let _ = q.add_premise_expr(p, s);
                }
                if let Some(crs) = &call_ret_opt {
                    q.declare_int(crs.clone());
                    q.premises.push(format!("(= {} {})", val_sym, crs));
                } else if q.add_binding_eq(&val_sym, expr, &BTreeMap::new()).is_err() {
                    self.diagnostics.push(Diagnostic {
                        code: "E0411".into(),
                        message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                        span,
                        notes: vec!["expression outside supported SMT fragment".into()],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                let mut subst = BTreeMap::new();
                subst.insert("self".into(), val_sym);
                if let Err(e) = q.set_goal_expr(pred, &subst) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0411".into(),
                        message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                        span,
                        notes: vec![e],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                match q.solve() {
                    SmtOutcome::Proved => self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies `{}`", context, name),
                        tier: ProofTier::L1Smt,
                        span,
                    }),
                    SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                        code: "E0410".into(),
                        message: format!("{} may violate refinement type `{}`", context, name),
                        span,
                        notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                        counterexample: ce,
                    }),
                    SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                        code: "E0411".into(),
                        message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                        span,
                        notes: vec![msg],
                        counterexample: BTreeMap::new(),
                    }),
                }
            }
        }
    }

    fn check_ensures(
        &mut self,
        f: &FnDecl,
        ens: &Expr,
        tail_expr: Option<&Expr>,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        var_types: &BTreeMap<String, TypeExpr>,
    ) {
        // Isolate postcondition return symbol `result` from any user parameter/const named `result`!
        let result_collides = var_types.contains_key("result") || self.consts.contains_key("result");
        let ret_sym = if result_collides {
            self.fresh_internal_name("__ret")
        } else {
            "result".to_string()
        };
        let mut ens_subst = BTreeMap::new();
        if result_collides {
            ens_subst.insert("result".to_string(), ret_sym.clone());
        }
        let ens_for_l0 = if result_collides {
            let mut emap = BTreeMap::new();
            emap.insert(
                "result".to_string(),
                Expr {
                    kind: ExprKind::Ident(ret_sym.clone()),
                    span: ens.span,
                },
            );
            substitute_expr_idents(ens, &emap)
        } else {
            ens.clone()
        };

        let mut check_env = env.clone();
        check_env.remove_var_and_fields(&ret_sym);
        if let Some(te) = tail_expr {
            let abs = env.eval_abs_int(te, None);
            check_env.set_int(ret_sym.clone(), abs);
            if let Some(sk) = f
                .ret_ty
                .as_ref()
                .and_then(|rt| self.float_scalar_of_ty(rt))
                .or_else(|| env.expr_float_scalar(te, None))
            {
                check_env.float_precisions.insert(ret_sym.clone(), sk);
                if env.eval_is_finite_with_prec(te, None, Some(sk)) {
                    check_env.finite_floats.insert(ret_sym.clone());
                }
                if let Some((lo, hi)) = env.eval_abs_float_with_prec(te, None, Some(sk)) {
                    check_env.floats.insert(ret_sym.clone(), (lo, hi));
                }
            }
            if let ExprKind::RecordLit { fields, .. } = &te.kind {
                for (fname, fexpr) in fields {
                    let rf = format!("{}.{}", ret_sym, fname);
                    check_env.set_int(rf.clone(), env.eval_abs_int(fexpr, None));
                    if let Some(fp) = expr_simple_path(fexpr) {
                        check_env.diffs.insert((rf.clone(), fp.clone()), 0);
                        check_env.diffs.insert((fp.clone(), rf.clone()), 0);
                        let rlk = format!("__len__{}__{}", ret_sym, fname);
                        let slk = format!("__len__{}", fp.replace('.', "__"));
                        check_env.set_int(rlk.clone(), env.get_int(&slk));
                        check_env.diffs.insert((rlk.clone(), slk.clone()), 0);
                        check_env.diffs.insert((slk.clone(), rlk.clone()), 0);
                        if let Some(prods) = env.product_lbs.get(&slk).cloned() {
                            for (a, b) in prods {
                                check_env.record_product_lb(rlk.clone(), a, b);
                            }
                        }
                    }
                }
            } else {
                // Propagate symbolic length `__len__<ret_sym>` for direct List/Text/Bytes returns!
                let rlk = format!("__len__{}", ret_sym);
                match &te.kind {
                    ExprKind::List(elems) => {
                        check_env.set_int(rlk, AbsInt::exact(elems.len() as i128));
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "list_filled" || fnm == "bytes_filled")
                            && args.len() == 2 =>
                    {
                        let n_abs = env.eval_abs_int(&args[0].value, None);
                        if n_abs.interval.min >= 0 {
                            check_env.set_int(rlk.clone(), n_abs);
                            if let ExprKind::Ident(nvar) = &args[0].value.kind {
                                check_env.diffs.insert((rlk.clone(), nvar.clone()), 0);
                                check_env.diffs.insert((nvar.clone(), rlk.clone()), 0);
                            }
                        }
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "push")
                            && args.len() == 2 =>
                    {
                        if let Some(fp) = expr_simple_path(&args[0].value) {
                            let slk = format!("__len__{}", fp.replace('.', "__"));
                            let sl_abs = env.get_int(&slk);
                            check_env.set_int(
                                rlk,
                                AbsInt::top().refine_interval(sl_abs.interval.add(Interval::exact(1))),
                            );
                        }
                    }
                    _ => {
                        if let Some(fp) = expr_simple_path(te) {
                            let slk = format!("__len__{}", fp.replace('.', "__"));
                            check_env.set_int(rlk.clone(), env.get_int(&slk));
                            check_env.diffs.insert((rlk.clone(), slk.clone()), 0);
                            check_env.diffs.insert((slk.clone(), rlk.clone()), 0);
                            if let Some(prods) = env.product_lbs.get(&slk).cloned() {
                                for (a, b) in prods {
                                    check_env.record_product_lb(rlk.clone(), a, b);
                                }
                            }
                        } else if let Some(crs) = self
                            .cur_call_ret_syms
                            .get(&(te.span.start, te.span.end))
                            .cloned()
                        {
                            check_env.rename_symbol(&crs, &ret_sym);
                        }
                    }
                }
            }
        }

        match check_env.check_predicate(&ens_for_l0, Some(&ret_sym)) {
            L0Result::Proved => {
                self.proofs.push(ProofRecord {
                    obligation: format!("ensures on `{}`", f.name),
                    tier: ProofTier::L0Fast,
                    span: ens.span,
                });
                return;
            }
            L0Result::Disproved(reason) => {
                self.diagnostics.push(Diagnostic {
                    code: "V1004".into(),
                    message: format!("postcondition `ensures` violated on `{}`", f.name),
                    span: ens.span,
                    notes: vec![reason],
                    counterexample: BTreeMap::new(),
                });
                return;
            }
            L0Result::Unknown => {}
        }

        let mut q = self.new_smt_query();
        self.declare_query_vars(&mut q, smt_int_vars);
        let ret_fp_sort = f.ret_ty.as_ref().and_then(|rt| self.float_sort_of_ty(rt));
        if let Some(fsort) = ret_fp_sort {
            match fsort {
                crate::smt::SmtSort::Float32 => q.declare_f32(ret_sym.clone()),
                _ => q.declare_f64(ret_sym.clone()),
            }
        } else if f.ret_ty.as_ref().is_some_and(|rt| self.is_bool_ty(rt)) {
            q.declare_bool(ret_sym.clone());
        } else {
            q.declare_int(ret_sym.clone());
        }
        for (p, s) in smt_premises {
            let _ = q.add_premise_expr(p, s);
        }
        if let Some(te) = tail_expr {
            if let ExprKind::RecordLit { name: rname, fields, .. } = &te.kind {
                let rec_decl = self.records.get(rname).cloned();
                for (fname, fexpr) in fields {
                    let rf_smt = format!("{}__{}", ret_sym, fname);
                    let fty = rec_decl
                        .as_ref()
                        .and_then(|r| r.fields.iter().find(|fld| fld.name == *fname))
                        .map(|fld| fld.ty.clone())
                        .unwrap_or_else(|| self.infer_expr_type(fexpr, var_types));
                    if q.is_expr_declared(fexpr, &BTreeMap::new()) {
                        if let Some(fsort) = self.float_sort_of_ty(&fty) {
                            match fsort {
                                crate::smt::SmtSort::Float32 => q.declare_f32(rf_smt.clone()),
                                _ => q.declare_f64(rf_smt.clone()),
                            }
                            let _ = q.add_binding_eq(&rf_smt, fexpr, &BTreeMap::new());
                        } else if self.is_bool_ty(&fty) {
                            q.declare_bool(rf_smt.clone());
                            let _ = q.add_binding_eq(&rf_smt, fexpr, &BTreeMap::new());
                        } else if self.is_int_ty(&fty) {
                            q.declare_int(rf_smt.clone());
                            let _ = q.add_binding_eq(&rf_smt, fexpr, &BTreeMap::new());
                        }
                    }
                    if let Some(fp) = expr_simple_path(fexpr) {
                        let rlk = format!("__len__{}__{}", ret_sym, fname);
                        let slk = format!("__len__{}", fp.replace('.', "__"));
                        q.declare_int(rlk.clone());
                        q.declare_int(slk.clone());
                        q.premises.push(format!("(= {} {})", rlk, slk));
                    }
                }
            } else {
                // Propagate symbolic length `__len__<ret_sym>` into SMT premises for direct List/Text/Bytes returns!
                let rlk = format!("__len__{}", ret_sym);
                match &te.kind {
                    ExprKind::List(elems) => {
                        q.declare_int(rlk.clone());
                        q.premises.push(format!("(= {} {})", rlk, elems.len()));
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "list_filled" || fnm == "bytes_filled")
                            && args.len() == 2 =>
                    {
                        if let Ok(n_smt) = q.encode_expr(&args[0].value, &BTreeMap::new()) {
                            q.declare_int(rlk.clone());
                            q.premises.push(format!("(= {} (ite (>= {} 0) {} 0))", rlk, n_smt, n_smt));
                        }
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "push")
                            && args.len() == 2 =>
                    {
                        if let Some(fp) = expr_simple_path(&args[0].value) {
                            let slk = format!("__len__{}", fp.replace('.', "__"));
                            q.declare_int(rlk.clone());
                            q.declare_int(slk.clone());
                            q.premises.push(format!("(= {} (+ {} 1))", rlk, slk));
                        }
                    }
                    _ => {
                        if let Some(fp) = expr_simple_path(te) {
                            let slk = format!("__len__{}", fp.replace('.', "__"));
                            q.declare_int(rlk.clone());
                            q.declare_int(slk.clone());
                            q.premises.push(format!("(= {} {})", rlk, slk));
                        } else if let Some(crs) = self
                            .cur_call_ret_syms
                            .get(&(te.span.start, te.span.end))
                            .cloned()
                        {
                            let slk = format!("__len__{}", crs);
                            q.declare_int(rlk.clone());
                            q.declare_int(slk.clone());
                            q.premises.push(format!("(= {} {})", rlk, slk));
                            if q.is_expr_declared(
                                &Expr {
                                    kind: ExprKind::Ident(crs.clone()),
                                    span: te.span,
                                },
                                &BTreeMap::new(),
                            ) {
                                q.premises.push(format!("(= {} {})", ret_sym, crs));
                            }
                            // Also propagate Record field values & field lengths when tail-calling a Record-returning fn!
                            if let Some(rt) = &f.ret_ty {
                                if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(rt) {
                                    if let Some(rec) = self.records.get(&rname).cloned() {
                                        for fld in &rec.fields {
                                            let r_fld = format!("{}__{}", ret_sym, fld.name);
                                            let c_fld = format!("{}__{}", crs, fld.name);
                                            if self.is_int_ty(&fld.ty) {
                                                q.declare_int(r_fld.clone());
                                                q.declare_int(c_fld.clone());
                                                q.premises.push(format!("(= {} {})", r_fld, c_fld));
                                            }
                                            let r_flk = format!("__len__{}__{}", ret_sym, fld.name);
                                            let c_flk = format!("__len__{}__{}", crs, fld.name);
                                            q.declare_int(r_flk.clone());
                                            q.declare_int(c_flk.clone());
                                            q.premises.push(format!("(= {} {})", r_flk, c_flk));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if q.add_binding_eq(&ret_sym, te, &BTreeMap::new()).is_ok() {
                    // bound structurally via `(= <ret_sym> <te>)`
                } else if q.is_block_declared(&f.body, &BTreeMap::new())
                    && let Ok(body_smt) = q.encode_block_with_default_fp(&f.body, &BTreeMap::new(), ret_fp_sort)
                {
                    q.premises.push(format!("(= {} {})", ret_sym, body_smt));
                }
            }
        } else if q.is_block_declared(&f.body, &BTreeMap::new())
            && let Ok(body_smt) = q.encode_block_with_default_fp(&f.body, &BTreeMap::new(), ret_fp_sort)
        {
            q.premises.push(format!("(= {} {})", ret_sym, body_smt));
        }
        if let Err(e) = q.set_goal_expr(ens, &ens_subst) {
            self.diagnostics.push(Diagnostic {
                code: "V1005".into(),
                message: format!("unproved `ensures` on `{}` (Fail-Closed)", f.name),
                span: ens.span,
                notes: vec![e],
                counterexample: BTreeMap::new(),
            });
            return;
        }
        match q.solve() {
            SmtOutcome::Proved => self.proofs.push(ProofRecord {
                obligation: format!("ensures on `{}`", f.name),
                tier: ProofTier::L1Smt,
                span: ens.span,
            }),
            SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                code: "V1004".into(),
                message: format!("postcondition `ensures` may be violated on `{}`", f.name),
                span: ens.span,
                notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                counterexample: ce,
            }),
            SmtOutcome::Unknown(msg) => {
                if q.uses_ieee_fp()
                    && let Some(te) = tail_expr
                    && let Some(bounds) = self.collect_bounded_floats_for_expr(te, env)
                    && crate::smt::try_prove_bounded_ieee_real_abstraction(
                        te,
                        ens,
                        &ens_subst,
                        &ret_sym,
                        &bounds,
                        smt_premises,
                        &self.smt_pure_fns,
                    )
                {
                    self.proofs.push(ProofRecord {
                        obligation: format!("ensures on `{}`", f.name),
                        tier: ProofTier::L1Smt,
                        span: ens.span,
                    });
                    return;
                }
                self.diagnostics.push(Diagnostic {
                    code: "V1005".into(),
                    message: format!("unproved `ensures` on `{}` (Fail-Closed)", f.name),
                    span: ens.span,
                    notes: vec![msg],
                    counterexample: BTreeMap::new(),
                });
            }
        }
    }

    fn compute_elem_abs_int(&self, elem_ty: &TypeExpr, base_env: &L0Env) -> Option<AbsInt> {
        let mut tmp = L0Env {
            pure_fns: base_env.pure_fns.clone(),
            pure_fn_overloads: base_env.pure_fn_overloads.clone(),
            type_aliases: base_env.type_aliases.clone(),
            ..Default::default()
        };
        let mut cur = elem_ty.clone();
        let mut refined = false;
        for _ in 0..8 {
            let TypeExpr::Named { name, args, .. } = cur else {
                break;
            };
            if let Some(sk) = ScalarKind::from_name(&name) {
                if sk.is_int() {
                    if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                        if sk != ScalarKind::I64 {
                            let prev = tmp.get_int("__elem__");
                            tmp.set_int(
                                "__elem__",
                                prev.refine_interval(Interval { min: lo, max: hi }),
                            );
                            refined = true;
                        }
                    }
                }
                break;
            } else if let Some(alias) = self.type_aliases.get(&name) {
                if let Some(pred) = instantiate_alias_predicate(alias, &args) {
                    tmp.assume_expr(&pred, Some("__elem__"));
                    refined = true;
                }
                cur = alias.base.clone();
            } else {
                break;
            }
        }
        if refined {
            Some(tmp.get_int("__elem__"))
        } else {
            None
        }
    }

    fn try_prove_list_index_in_bounds(
        &self,
        list_expr: &Expr,
        index: &Expr,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
    ) -> Option<ProofTier> {
        let len_expr = Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident("len".into()),
                    span: index.span,
                }),
                args: vec![CallArg {
                    name: None,
                    value: list_expr.clone(),
                }],
            },
            span: index.span,
        };
        let goal = Expr {
            kind: ExprKind::Binary {
                op: BinOp::And,
                left: Box::new(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Ge,
                        left: Box::new(index.clone()),
                        right: Box::new(Expr {
                            kind: ExprKind::Int(0),
                            span: index.span,
                        }),
                    },
                    span: index.span,
                }),
                right: Box::new(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Lt,
                        left: Box::new(index.clone()),
                        right: Box::new(len_expr),
                    },
                    span: index.span,
                }),
            },
            span: index.span,
        };
        if env.check_predicate(&goal, None) == L0Result::Proved {
            return Some(ProofTier::L0Fast);
        }
        // Sound BitAnd mask reduction: for any 64-bit integer `x` and non-negative mask `m`,
        // `0 <= (x & m) <= m`. Proving `0 <= m < len(list)` proves `0 <= (x & m) < len(list)`
        // algebraically without Z3's nonlinear `int2bv`/`bv2nat` bridge!
        if let ExprKind::Binary {
            op: BinOp::BitAnd,
            left,
            right,
        } = &index.kind
        {
            if let Some(t) = self.try_prove_list_index_in_bounds(
                list_expr,
                right,
                env,
                smt_int_vars,
                smt_premises,
            ) {
                return Some(t);
            }
            if let Some(t) = self.try_prove_list_index_in_bounds(
                list_expr,
                left,
                env,
                smt_int_vars,
                smt_premises,
            ) {
                return Some(t);
            }
        }
        if !self.expr_smt_encodable(index) {
            return None;
        }
        let mut q = self.new_smt_query();
        for v in smt_int_vars {
            if v != "_"
                && !self.cur_float_sorts.contains_key(v)
                && !self.cur_bool_vars.contains(v)
            {
                q.declare_int(v.clone());
            }
        }
        for bv in &self.cur_bool_vars {
            if bv != "_" {
                q.declare_bool(bv.clone());
            }
        }
        let len_sym = expr_simple_path(list_expr)
            .map(|lpath| crate::smt::smt_ident(&format!("__len__{}", lpath.replace('.', "__"))));
        if let Some(ls) = &len_sym {
            q.declare_int(ls.clone());
        }
        // Stage 1: prove index bounds using quantifier-free length/coordinate/loop premises first.
        // Adding unrelated `forall` array-element value constraints (e.g. `List[PosInt]`) forces
        // Z3 4.13.3 out of QF_NIA into the quantified array engine, returning `unknown` on 2D
        // nonlinear indices like `grid[y * w + x]`. Dropping premises is strictly sound.
        let mut quantified_premises: Vec<&(Expr, BTreeMap<String, String>)> = Vec::new();
        for pair in smt_premises {
            if expr_contains_quantifier(&pair.0) {
                quantified_premises.push(pair);
            } else {
                let _ = q.add_premise_expr(&pair.0, &pair.1);
            }
        }
        // Sound fast-reject: if the list's length symbol `__len__<list>` does not appear in any
        // quantifier-free premise, no upper bound on the list length is known (so `idx < len(list)`
        // cannot be proved from length facts). Skip invoking Z3 on speculative bounds-elision.
        if let Some(ls) = &len_sym {
            let has_len_fact = q.premises.iter().any(|p| p.contains(ls.as_str()));
            if !has_len_fact {
                return None;
            }
        }
        if q.set_goal_expr(&goal, &BTreeMap::new()).is_err() {
            return None;
        }
        if q.solve() == SmtOutcome::Proved {
            return Some(ProofTier::L1Smt);
        }
        // Stage 2: fallback with quantified element premises ONLY when the query actually
        // reads an array element (`__arr__`), since otherwise element-value `forall` axioms
        // cannot constrain any symbol in the bounds obligation.
        let query_reads_arr = q.goal.contains("__arr__")
            || q.premises.iter().any(|p| p.contains("__arr__"));
        if query_reads_arr && !quantified_premises.is_empty() {
            for (p, s) in quantified_premises {
                let _ = q.add_premise_expr(p, s);
            }
            if q.solve() == SmtOutcome::Proved {
                return Some(ProofTier::L1Smt);
            }
        }
        None
    }

    fn resolve_alias_predicate(&self, ty: &TypeExpr) -> Option<Expr> {
        let mut combined: Option<Expr> = None;
        let mut cur = ty.clone();
        for _ in 0..16 {
            let TypeExpr::Named { name, args, .. } = cur else {
                break;
            };
            let Some(alias) = self.type_aliases.get(&name) else {
                break;
            };
            if let Some(p) = instantiate_alias_predicate(alias, &args) {
                let p_span = p.span;
                combined = Some(match combined {
                    None => p,
                    Some(acc) => Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::And,
                            left: Box::new(acc),
                            right: Box::new(p),
                        },
                        span: p_span,
                    },
                });
            }
            cur = instantiate_alias_base(alias, &args);
        }
        combined
    }

    fn eval_type_subsumption(&self, src_ty: &TypeExpr, dst_ty: &TypeExpr) -> CastVerdict {
        let sn = src_ty.display_name();
        let dn = dst_ty.display_name();
        if sn == dn {
            return CastVerdict::Infallible;
        }
        let s_base = self.resolve_base_type(src_ty);
        let d_base = self.resolve_base_type(dst_ty);
        let dst_pred = self.resolve_alias_predicate(dst_ty);
        let Some(pred) = dst_pred else {
            // Unrefined target: check scalar widening
            if s_base.display_name() == d_base.display_name() {
                return CastVerdict::Infallible;
            }
            if let (Some(sk), Some(dk)) = (self.scalar_kind_of_ty(&s_base), self.scalar_kind_of_ty(&d_base)) {
                if let (Some(s0), Some(s1), Some(d0), Some(d1)) =
                    (sk.min_i128(), sk.max_i128(), dk.min_i128(), dk.max_i128())
                {
                    if s0 >= d0 && s1 <= d1 {
                        return CastVerdict::Infallible;
                    }
                }
            }
            return CastVerdict::Fallible;
        };

        let mut env = L0Env {
            pure_fns: self.pure_fns.clone(),
            pure_fn_overloads: self.pure_fn_overloads.clone(),
            type_aliases: self.type_aliases.clone(),
            ..Default::default()
        };
        let mut smt_int_vars = BTreeSet::new();
        let mut smt_premises = Vec::new();
        let mut tmp_reals = BTreeSet::new();
        self.assume_type_facts_readonly("__src", src_ty, &mut env, &mut smt_int_vars, &mut tmp_reals, &mut smt_premises);

        // 1. L0 fast subsumption & disjointness check
        match env.check_predicate(&pred, Some("__src")) {
            L0Result::Proved => return CastVerdict::Infallible,
            L0Result::Disproved(reason) => return CastVerdict::Disjoint(reason),
            L0Result::Unknown => {}
        }
        // 2. L1 Z3 subsumption: `P_src(__src) => P_dst(__src)`
        let mut q = self.new_smt_query();
        for v in &smt_int_vars {
            if !tmp_reals.contains(v) {
                q.declare_int(v.clone());
            }
        }
        for rv in &tmp_reals {
            q.declare_real(rv.clone());
        }
        if self.is_float_ty(&d_base) {
            q.declare_real("__src");
        } else {
            q.declare_int("__src");
        }
        for (p, s) in &smt_premises {
            let _ = q.add_premise_expr(p, s);
        }
        let mut subst = BTreeMap::new();
        subst.insert("self".into(), "__src".into());
        if q.set_goal_expr(&pred, &subst).is_ok() && q.solve() == SmtOutcome::Proved {
            return CastVerdict::Infallible;
        }
        // 3. L1 Z3 disjointness: `P_src(__src) => !P_dst(__src)`
        let neg_pred = Expr {
            kind: ExprKind::Unary {
                op: UnOp::Not,
                expr: Box::new(pred),
            },
            span: Span::default(),
        };
        if q.set_goal_expr(&neg_pred, &subst).is_ok() && q.solve() == SmtOutcome::Proved {
            return CastVerdict::Disjoint(format!(
                "Z3 proved `{}` and `{}` have empty intersection",
                sn, dn
            ));
        }
        CastVerdict::Fallible
    }

    fn assume_type_facts_readonly(
        &self,
        var_name: &str,
        ty: &TypeExpr,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        real_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        if let TypeExpr::Fn { ret: Some(r), .. } = ty {
            env.fn_var_ret_tys.insert(var_name.to_string(), (**r).clone());
            return;
        }
        if let TypeExpr::Array { elem, len, span } = ty {
            if var_name != "_" {
                let lk = format!("__len__{}", var_name.replace('.', "__"));
                let n = *len as i64;
                env.set_int(lk.clone(), AbsInt::exact(n as i128));
                smt_int_vars.insert(lk.clone());
                smt_premises.push((
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Eq,
                            left: Box::new(Expr { kind: ExprKind::Ident(lk), span: *span }),
                            right: Box::new(Expr { kind: ExprKind::Int(n), span: *span }),
                        },
                        span: *span,
                    },
                    BTreeMap::new(),
                ));
            }
            if let Some(eabs) = self.compute_elem_abs_int(elem, env) {
                env.elem_ints.insert(var_name.to_string(), eabs);
                Self::push_elem_bounds_quantifier(var_name, eabs, *span, smt_premises);
            }
            return;
        }
        if let TypeExpr::Named { name, args, span, .. } = ty {
            if name == "List" && args.len() == 1 {
                if let Some(eabs) = self.compute_elem_abs_int(&args[0], env) {
                    env.elem_ints.insert(var_name.to_string(), eabs);
                    Self::push_elem_bounds_quantifier(var_name, eabs, *span, smt_premises);
                }
                return;
            }
            if let Some(sk) = ScalarKind::from_name(name) {
                if sk.is_int() {
                    smt_int_vars.insert(var_name.to_string());
                    if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                        if sk != ScalarKind::I64 {
                            env.set_int(
                                var_name,
                                AbsInt::top().refine_interval(Interval { min: lo, max: hi }),
                            );
                        }
                    }
                } else if sk.is_float() {
                    env.float_precisions.insert(var_name.to_string(), sk);
                    real_vars.insert(var_name.to_string());
                }
            } else if let Some(alias) = self.type_aliases.get(name) {
                self.assume_type_facts_readonly(var_name, &alias.base, env, smt_int_vars, real_vars, smt_premises);
                let ty_args: &[TypeExpr] = match ty {
                    TypeExpr::Named { args, .. } => args.as_slice(),
                    _ => &[],
                };
                if let Some(pred) = instantiate_alias_predicate(alias, ty_args) {
                    env.assume_expr(&pred, Some(var_name));
                    if self.is_float_ty(&alias.base) {
                        env.assume_float_expr(&pred, Some(var_name));
                    }
                    let mut subst = BTreeMap::new();
                    subst.insert("self".into(), var_name.to_string());
                    smt_premises.push((pred, subst));
                }
            }
        }
    }

    fn eval_refinement_cast(
        &self,
        inner: &Expr,
        dst_ty: &TypeExpr,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
    ) -> CastVerdict {
        let dst_pred = self.resolve_alias_predicate(dst_ty);
        let Some(pred) = dst_pred else {
            return CastVerdict::Infallible;
        };
        let mut check_env = env.clone();
        let abs = env.eval_abs_int(inner, None);
        check_env.set_int("__cast_v", abs);
        let dst_fsk = self.float_scalar_of_ty(dst_ty);
        if let Some(sk) = dst_fsk {
            check_env.float_precisions.insert("__cast_v".into(), sk);
        }
        if let Some((lo, hi)) = env.eval_abs_float_with_prec(inner, None, dst_fsk) {
            if dst_fsk == Some(ScalarKind::F32) {
                let lo32 = (lo as f32) as f64;
                let hi32 = (hi as f32) as f64;
                check_env.set_float("__cast_v", lo32, hi32);
            } else if dst_fsk == Some(ScalarKind::F64) {
                check_env.set_float("__cast_v", lo, hi);
            }
        }
        match check_env.check_predicate(&pred, Some("__cast_v")) {
            L0Result::Proved => return CastVerdict::Infallible,
            L0Result::Disproved(reason) => return CastVerdict::Disjoint(reason),
            L0Result::Unknown => {}
        }
        if !self.expr_smt_encodable(inner) {
            return CastVerdict::Fallible;
        }
        let mut q = self.new_smt_query();
        self.declare_query_vars(&mut q, smt_int_vars);
        if let Some(fsort) = self.float_sort_of_ty(dst_ty) {
            match fsort {
                crate::smt::SmtSort::Float32 => q.declare_f32("__cast_v"),
                _ => q.declare_f64("__cast_v"),
            }
        } else if self.is_bool_ty(dst_ty) {
            q.declare_bool("__cast_v");
        } else {
            q.declare_int("__cast_v");
        }
        for (p, s) in smt_premises {
            let _ = q.add_premise_expr(p, s);
        }
        if q.add_binding_eq("__cast_v", inner, &BTreeMap::new()).is_err() {
            return CastVerdict::Fallible;
        }
        let mut subst = BTreeMap::new();
        subst.insert("self".into(), "__cast_v".into());
        if q.set_goal_expr(&pred, &subst).is_ok() && q.solve() == SmtOutcome::Proved {
            return CastVerdict::Infallible;
        }
        let neg_pred = Expr {
            kind: ExprKind::Unary {
                op: UnOp::Not,
                expr: Box::new(pred),
            },
            span: inner.span,
        };
        if q.set_goal_expr(&neg_pred, &subst).is_ok() && q.solve() == SmtOutcome::Proved {
            return CastVerdict::Disjoint(format!(
                "Z3 proved value can never satisfy `{}` under current constraints",
                dst_ty.display_name()
            ));
        }
        CastVerdict::Fallible
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn track_let_list_length(
        &self,
        name: &str,
        value: &Expr,
        effective_ty: &TypeExpr,
        pre_list_filled_n: Option<AbsInt>,
        span: Span,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) {
        match &value.kind {
            ExprKind::List(elems) => {
                let lk = format!("__len__{}", name);
                let n = elems.len() as i64;
                env.set_int(lk.clone(), AbsInt::exact(n as i128));
                smt_int_vars.insert(lk.clone());
                smt_premises.push((
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Eq,
                            left: Box::new(Expr { kind: ExprKind::Ident(lk), span }),
                            right: Box::new(Expr { kind: ExprKind::Int(n), span }),
                        },
                        span,
                    },
                    BTreeMap::new(),
                ));
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "bytes_new")
                    && args.is_empty() =>
            {
                let lk = format!("__len__{}", name);
                env.set_int(lk.clone(), AbsInt::exact(0));
                smt_int_vars.insert(lk.clone());
                smt_premises.push((
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Eq,
                            left: Box::new(Expr { kind: ExprKind::Ident(lk), span }),
                            right: Box::new(Expr { kind: ExprKind::Int(0), span }),
                        },
                        span,
                    },
                    BTreeMap::new(),
                ));
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "list_filled" || fnm == "bytes_filled")
                    && args.len() == 2 =>
            {
                let lk = format!("__len__{}", name);
                let n_abs = pre_list_filled_n.unwrap_or_else(AbsInt::top);
                let non_neg_iv = Interval {
                    min: n_abs.interval.min.max(0),
                    max: n_abs.interval.max.max(0),
                };
                env.set_int(lk.clone(), AbsInt::top().refine_interval(non_neg_iv));
                smt_int_vars.insert(lk.clone());
                if n_abs.interval.min >= 0 {
                    if let ExprKind::Ident(nvar) = &args[0].value.kind {
                        env.diffs.insert((lk.clone(), nvar.clone()), 0);
                        env.diffs.insert((nvar.clone(), lk.clone()), 0);
                        if let Some(prods) = env.product_lbs.get(nvar).cloned() {
                            for (a, b) in prods {
                                env.record_product_lb(lk.clone(), a, b);
                            }
                        }
                    } else if let ExprKind::Binary {
                        op: BinOp::Mul,
                        left: ma,
                        right: mb,
                    } = &args[0].value.kind
                    {
                        if let (Some(a), Some(b)) = (expr_simple_path(ma), expr_simple_path(mb)) {
                            env.record_product_lb(lk.clone(), a, b);
                        }
                    }
                    if self.expr_smt_encodable(&args[0].value) {
                        smt_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr { kind: ExprKind::Ident(lk), span }),
                                    right: Box::new(args[0].value.clone()),
                                },
                                span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                    let fill_elem_ty = self.infer_expr_type(&args[1].value, var_types);
                    if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "list_filled")
                        && self.is_int_ty(&fill_elem_ty)
                        && self.expr_smt_encodable(&args[1].value)
                    {
                        let ak = format!("__arr__{}", name);
                        smt_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr { kind: ExprKind::Ident(ak), span }),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident("__smt_const_array".into()),
                                                span,
                                            }),
                                            args: vec![CallArg {
                                                name: None,
                                                value: args[1].value.clone(),
                                            }],
                                        },
                                        span,
                                    }),
                                },
                                span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                }
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "push")
                    && args.len() == 2 =>
            {
                if let Some(sp_src) = expr_simple_path(&args[0].value) {
                    if sp_src != name {
                        let lk = format!("__len__{}", name);
                        let slk = format!("__len__{}", sp_src.replace('.', "__"));
                        let sl_abs = env.get_int(&slk);
                        env.set_int(
                            lk.clone(),
                            AbsInt::top().refine_interval(sl_abs.interval.add(Interval::exact(1))),
                        );
                        smt_int_vars.insert(lk.clone());
                        smt_int_vars.insert(slk.clone());
                        smt_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr { kind: ExprKind::Ident(lk), span }),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Add,
                                            left: Box::new(Expr { kind: ExprKind::Ident(slk), span }),
                                            right: Box::new(Expr { kind: ExprKind::Int(1), span }),
                                        },
                                        span,
                                    }),
                                },
                                span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                }
            }
            _ => {
                if let Some(sp_src) = expr_simple_path(value) {
                    let eff_name = effective_ty.display_name();
                    if sp_src != name
                        && (eff_name.starts_with("List[") || eff_name == "Text" || eff_name == "Bytes")
                    {
                        let lk = format!("__len__{}", name);
                        let slk = format!("__len__{}", sp_src.replace('.', "__"));
                        env.set_int(lk.clone(), env.get_int(&slk));
                        env.diffs.insert((lk.clone(), slk.clone()), 0);
                        env.diffs.insert((slk.clone(), lk.clone()), 0);
                        if let Some(prods) = env.product_lbs.get(&slk).cloned() {
                            for (a, b) in prods {
                                env.record_product_lb(lk.clone(), a, b);
                            }
                        }
                        smt_int_vars.insert(lk.clone());
                        smt_int_vars.insert(slk.clone());
                        smt_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr { kind: ExprKind::Ident(lk), span }),
                                    right: Box::new(Expr { kind: ExprKind::Ident(slk), span }),
                                },
                                span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                }
            }
        }
    }

    fn transfer_call_ret_sym(
        &mut self,
        call_ret: &str,
        target: &str,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        if call_ret == target {
            return;
        }
        env.rename_symbol(call_ret, target);
        rename_ident_in_premises(smt_premises, call_ret, target);
        let int_moves: Vec<(String, String)> = smt_int_vars
            .iter()
            .filter_map(|k| crate::l0::rename_key_var(k, call_ret, target).map(|nk| (k.clone(), nk)))
            .collect();
        for (ok, nk) in int_moves {
            smt_int_vars.remove(&ok);
            smt_int_vars.insert(nk);
        }
        let float_moves: Vec<(String, String, crate::smt::SmtSort)> = self
            .cur_float_sorts
            .iter()
            .filter_map(|(k, &fs)| {
                crate::l0::rename_key_var(k, call_ret, target).map(|nk| (k.clone(), nk, fs))
            })
            .collect();
        for (ok, nk, fs) in float_moves {
            self.cur_float_sorts.remove(&ok);
            self.cur_float_sorts.entry(nk).or_insert(fs);
        }
        let bool_moves: Vec<(String, String)> = self
            .cur_bool_vars
            .iter()
            .filter_map(|k| crate::l0::rename_key_var(k, call_ret, target).map(|nk| (k.clone(), nk)))
            .collect();
        for (ok, nk) in bool_moves {
            self.cur_bool_vars.remove(&ok);
            self.cur_bool_vars.insert(nk);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_call_postconditions(
        &mut self,
        label: &str,
        fdecl: &FnDecl,
        ret_ty: Option<&TypeExpr>,
        arity_ok: bool,
        inout_param_names: &BTreeSet<String>,
        mutated_inout_targets: &[(String, TypeExpr)],
        param_arg_map: &BTreeMap<String, Expr>,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        span: Span,
    ) {
        let mut inout_prev_map: BTreeMap<String, String> = BTreeMap::new();
        for (v, pty) in mutated_inout_targets {
            // Wipe ALL pre-call L0 facts (`ints`, `bools`, `floats`, `finite_floats`,
            // `nonzero_floats`, `diffs`, `__len__*`, `proved_calls`, dotted fields `v.*`).
            env.remove_var_and_fields(v);
            let is_scalar = self.is_int_ty(pty) || self.is_float_ty(pty) || self.is_bool_ty(pty);
            if is_scalar {
                let prev = self.fresh_internal_name(&format!("__ssa_{}", v.replace('.', "_")));
                if let Some(fsort) = self.float_sort_of_ty(pty) {
                    self.cur_float_sorts.insert(prev.clone(), fsort);
                } else if self.is_bool_ty(pty) {
                    self.cur_bool_vars.insert(prev.clone());
                } else {
                    smt_int_vars.insert(prev.clone());
                }
                rename_ident_in_premises(smt_premises, v, &prev);
                inout_prev_map.insert(v.clone(), prev);
            } else {
                // For records, preserve scalar field pre-states for `old(r.field)` before dropping
                // any remaining stale premises mentioning `v`, `v.*`, `__len__*`, `__arr__*`.
                if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(pty) {
                    if let Some(rec) = self.records.get(&rname).cloned() {
                        for fld in &rec.fields {
                            let fk = format!("{}.{}", v, fld.name);
                            if self.is_int_ty(&fld.ty) || self.is_float_ty(&fld.ty) || self.is_bool_ty(&fld.ty) {
                                let prev_fk = self.fresh_internal_name(&format!(
                                    "__ssa_{}_{}",
                                    v.replace('.', "_"),
                                    fld.name
                                ));
                                if let Some(fsort) = self.float_sort_of_ty(&fld.ty) {
                                    self.cur_float_sorts.insert(prev_fk.clone(), fsort);
                                } else if self.is_bool_ty(&fld.ty) {
                                    self.cur_bool_vars.insert(prev_fk.clone());
                                } else {
                                    smt_int_vars.insert(prev_fk.clone());
                                }
                                rename_ident_in_premises(smt_premises, &fk, &prev_fk);
                                inout_prev_map.insert(fk, prev_fk);
                            }
                        }
                    }
                }
                smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, v));
            }
            self.assume_type_facts(v, pty, env, smt_int_vars, smt_premises);
        }
        // Unified single-point postcondition instantiation for ALL verified calls:
        // - Allocates an isolated fresh per-call return symbol `__call_ret_*`
        // - Binds `"result"` LAST so a callee parameter named `result` can NEVER overwrite it
        // - Rewrites `old(...)` to this call's pre-call SSA snapshots and drops any unresolved `old(...)`
        //   (so caller entry `old__x` is NEVER conflated with callee `old(x)`)!
        let ret_has_refinement = ret_ty.is_some_and(|rt| {
            matches!(rt, TypeExpr::Named { name, .. } if self.type_aliases.get(name).is_some_and(|a| a.predicate.is_some()))
        });
        if arity_ok && (!fdecl.ensures.is_empty() || ret_has_refinement) {
            let call_ret = self.fresh_internal_name("__call_ret");
            if let Some(rt) = ret_ty {
                self.assume_type_facts(&call_ret, rt, env, smt_int_vars, smt_premises);
            }
            let mut ens_map: BTreeMap<String, Expr> = BTreeMap::new();
            for (pname, arg_expr) in param_arg_map {
                let mut val = arg_expr.clone();
                if !inout_param_names.contains(pname) && !inout_prev_map.is_empty() {
                    for (mut_t, prev_sym) in &inout_prev_map {
                        let _ = rename_ident_in_expr_checked(&mut val, mut_t, prev_sym);
                    }
                }
                ens_map.insert(pname.clone(), val);
            }
            ens_map.insert(
                "result".to_string(),
                Expr {
                    kind: ExprKind::Ident(call_ret.clone()),
                    span,
                },
            );
            for ens in &fdecl.ensures {
                let mut inst = substitute_expr_idents(ens, &ens_map);
                if !inout_prev_map.is_empty() {
                    rewrite_old_to_prev_in_expr(&mut inst, &inout_prev_map);
                }
                if expr_contains_old(&inst) {
                    continue;
                }
                env.assume_expr(&inst, None);
                env.assume_float_expr(&inst, None);
                smt_premises.push((inst, BTreeMap::new()));
                if fdecl.is_ghost {
                    self.proofs.push(ProofRecord {
                        obligation: format!("lemma `{}` postcondition applied", label),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                }
            }
            self.cur_call_ret_syms
                .insert((span.start, span.end), call_ret);
        }
    }

    fn resolve_target_type(&self, target: &str, var_types: &BTreeMap<String, TypeExpr>) -> Option<TypeExpr> {
        if let Some(ty) = var_types.get(target) {
            return Some(ty.clone());
        }
        if let Some((base, field)) = target.split_once('.') {
            if let Some(bty) = var_types.get(base) {
                if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(bty) {
                    if let Some(rec) = self.records.get(&rname) {
                        if let Some(fld) = rec.fields.iter().find(|f| f.name == field) {
                            return Some(fld.ty.clone());
                        }
                    }
                }
            }
        }
        None
    }

    fn assume_target_type_facts(
        &mut self,
        target: &str,
        var_types: &BTreeMap<String, TypeExpr>,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        if let Some(ty) = self.resolve_target_type(target, var_types) {
            self.assume_type_facts(target, &ty, env, smt_int_vars, smt_premises);
        }
    }

    fn widen_mutated_targets(
        &mut self,
        mutated: &BTreeSet<String>,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) {
        for mv in mutated {
            env.remove_var_and_fields(mv);
            smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, mv));
            self.assume_target_type_facts(mv, var_types, env, smt_int_vars, smt_premises);
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Renames every pre-branch scalar variable in `expr` using `pre_ssa`, failing closed (`None`)
    /// if `expr` mutates any state, is not SMT-encodable, or references any target in `forbidden`.
    fn rename_expr_with_pre_ssa(
        &self,
        expr: &Expr,
        pre_ssa: &BTreeMap<String, String>,
        forbidden: &BTreeSet<String>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<Expr> {
        let mut expr_muts = BTreeSet::new();
        self.collect_mutated_targets_in_expr(expr, var_types, &mut expr_muts);
        if !expr_muts.is_empty() || !self.expr_smt_encodable(expr) {
            return None;
        }
        let mut refs = BTreeSet::new();
        collect_expr_var_refs(expr, &BTreeMap::new(), &mut refs);
        for fb in forbidden {
            if refs.iter().any(|r| paths_overlap(r, fb)) {
                return None;
            }
        }
        let mut cloned = expr.clone();
        for (orig, prev) in pre_ssa {
            if !rename_ident_in_expr_checked(&mut cloned, orig, prev) {
                return None;
            }
        }
        Some(cloned)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_scalar_phi_from_if(
        &self,
        cond_e: &Expr,
        then_blk: &Block,
        else_opt: Option<&Expr>,
        target_path: &str,
        prev_name: &str,
        pre_ssa: &BTreeMap<String, String>,
        forbidden: &BTreeSet<String>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<Expr> {
        let cond_ren = self.rename_expr_with_pre_ssa(cond_e, pre_ssa, forbidden, var_types)?;
        let then_val = self.extract_scalar_phi_from_block(
            then_blk,
            target_path,
            prev_name,
            pre_ssa,
            forbidden,
            var_types,
        )?;
        let else_val = match else_opt {
            None => Expr {
                kind: ExprKind::Ident(prev_name.to_string()),
                span: cond_e.span,
            },
            Some(eb) => self.extract_scalar_phi_from_expr(
                eb,
                target_path,
                prev_name,
                pre_ssa,
                forbidden,
                var_types,
            )?,
        };
        Some(Expr {
            kind: ExprKind::If {
                cond: Box::new(cond_ren),
                then_block: Block {
                    stmts: Vec::new(),
                    tail: Some(Box::new(then_val)),
                    span: then_blk.span,
                },
                else_branch: Some(Box::new(else_val)),
            },
            span: cond_e.span,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_scalar_phi_from_expr(
        &self,
        expr: &Expr,
        target_path: &str,
        prev_name: &str,
        pre_ssa: &BTreeMap<String, String>,
        forbidden: &BTreeSet<String>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<Expr> {
        let mut muts = BTreeSet::new();
        self.collect_mutated_targets_in_expr(expr, var_types, &mut muts);
        if !muts.iter().any(|m| paths_overlap(m, target_path)) {
            return Some(Expr {
                kind: ExprKind::Ident(prev_name.to_string()),
                span: expr.span,
            });
        }
        match &expr.kind {
            ExprKind::Block(blk) => self.extract_scalar_phi_from_block(
                blk,
                target_path,
                prev_name,
                pre_ssa,
                forbidden,
                var_types,
            ),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => self.extract_scalar_phi_from_if(
                cond,
                then_block,
                else_branch.as_deref(),
                target_path,
                prev_name,
                pre_ssa,
                forbidden,
                var_types,
            ),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_scalar_phi_from_block(
        &self,
        blk: &Block,
        target_path: &str,
        prev_name: &str,
        pre_ssa: &BTreeMap<String, String>,
        base_forbidden: &BTreeSet<String>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<Expr> {
        let mut blk_muts = BTreeSet::new();
        self.collect_mutated_targets_in_block(blk, var_types, &mut blk_muts);
        if !blk_muts.iter().any(|m| paths_overlap(m, target_path)) {
            return Some(Expr {
                kind: ExprKind::Ident(prev_name.to_string()),
                span: blk.span,
            });
        }
        if blk.tail.is_some() || blk.stmts.is_empty() {
            return None;
        }
        let mut written_so_far = base_forbidden.clone();
        let mut found: Option<Expr> = None;
        for stmt in &blk.stmts {
            match stmt {
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => {
                    let tpath = expr_simple_path(target)?;
                    if tpath == target_path {
                        if found.is_some() {
                            return None;
                        }
                        let rhs = match assign_op_to_binop(*op) {
                            None => value.clone(),
                            Some(bop) => Expr {
                                kind: ExprKind::Binary {
                                    op: bop,
                                    left: Box::new(target.clone()),
                                    right: Box::new(value.clone()),
                                },
                                span: *span,
                            },
                        };
                        let rhs_ren = self.rename_expr_with_pre_ssa(
                            &rhs,
                            pre_ssa,
                            &written_so_far,
                            var_types,
                        )?;
                        found = Some(rhs_ren);
                        written_so_far.insert(tpath);
                    } else if paths_overlap(&tpath, target_path) {
                        return None;
                    } else {
                        written_so_far.insert(tpath);
                    }
                }
                Stmt::Expr { expr, .. } => {
                    let mut emuts = BTreeSet::new();
                    self.collect_mutated_targets_in_expr(expr, var_types, &mut emuts);
                    if emuts.iter().any(|m| paths_overlap(m, target_path)) {
                        if found.is_some() {
                            return None;
                        }
                        let nested = self.extract_scalar_phi_from_expr(
                            expr,
                            target_path,
                            prev_name,
                            pre_ssa,
                            &written_so_far,
                            var_types,
                        )?;
                        found = Some(nested);
                    }
                    written_so_far.extend(emuts);
                }
                _ => return None,
            }
        }
        found.or_else(|| {
            Some(Expr {
                kind: ExprKind::Ident(prev_name.to_string()),
                span: blk.span,
            })
        })
    }

    fn merge_mutated_targets_after_branches(
        &mut self,
        mutated: &BTreeSet<String>,
        branch_envs: &[L0Env],
        if_phi: Option<(&Expr, &Block, Option<&Expr>)>,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) {
        if branch_envs.is_empty() {
            self.widen_mutated_targets(mutated, env, smt_int_vars, smt_premises, var_types);
            return;
        }
        let first = &branch_envs[0];
        let rest = &branch_envs[1..];
        // Pre-pass: SSA-detach every active scalar mutated target BEFORE emitting any phi-node,
        // so conditions & RHS expressions referencing sibling mutated variables (e.g. `pos == 0 && cash >= px`)
        // consistently bind to pre-branch SSA symbols rather than post-branch mutated values.
        let mut active_mutated: Vec<String> = Vec::new();
        let mut pre_ssa: BTreeMap<String, String> = BTreeMap::new();
        let mut non_scalar_mutated: BTreeSet<String> = BTreeSet::new();
        for mv in mutated {
            if mutated
                .iter()
                .any(|other| other != mv && crate::l0::key_matches_var(mv, other))
            {
                continue;
            }
            active_mutated.push(mv.clone());
            let target_ty = self.resolve_target_type(mv, var_types);
            let is_scalar = target_ty.as_ref().is_some_and(|t| {
                self.is_int_ty(t) || self.is_float_ty(t) || self.is_bool_ty(t)
            });
            if is_scalar {
                let prev = self.fresh_internal_name(&format!("__ssa_{}", mv.replace('.', "_")));
                if let Some(fsort) = target_ty.as_ref().and_then(|t| self.float_sort_of_ty(t)) {
                    self.cur_float_sorts.insert(prev.clone(), fsort);
                } else if target_ty.as_ref().is_some_and(|t| self.is_bool_ty(t)) {
                    self.cur_bool_vars.insert(prev.clone());
                } else {
                    smt_int_vars.insert(prev.clone());
                }
                rename_ident_in_premises(smt_premises, mv, &prev);
                pre_ssa.insert(mv.clone(), prev);
            } else {
                non_scalar_mutated.insert(mv.clone());
            }
        }

        for mv in &active_mutated {
            // 1. Collect candidate keys from branch 0 matching `mv` (including `mv.*` and `__len__<mv_flat>*`)
            let mut cand_keys = BTreeSet::new();
            for k in first
                .ints
                .keys()
                .chain(first.bools.keys())
                .chain(first.floats.keys())
                .chain(first.finite_floats.iter())
                .chain(first.nonzero_floats.iter())
                .chain(first.float_precisions.keys())
            {
                if crate::l0::key_matches_var(k, mv) {
                    cand_keys.insert(k.clone());
                }
            }
            let mut joined_ints: Vec<(String, AbsInt)> = Vec::new();
            let mut joined_bools: Vec<(String, bool)> = Vec::new();
            let mut joined_floats: Vec<(String, (f64, f64))> = Vec::new();
            let mut joined_finites: Vec<String> = Vec::new();
            let mut joined_nonzeros: Vec<String> = Vec::new();
            let mut joined_precs: Vec<(String, ScalarKind)> = Vec::new();
            for k in &cand_keys {
                if let Some(&iv0) = first.ints.get(k) {
                    if rest.iter().all(|b| b.ints.contains_key(k)) {
                        let mut acc = iv0;
                        for b in rest {
                            acc = acc.join(b.ints[k]);
                        }
                        joined_ints.push((k.clone(), acc));
                    }
                }
                if let Some(&b0) = first.bools.get(k) {
                    if rest.iter().all(|b| b.bools.get(k) == Some(&b0)) {
                        joined_bools.push((k.clone(), b0));
                    }
                }
                if first.finite_floats.contains(k)
                    && rest.iter().all(|b| b.finite_floats.contains(k))
                {
                    joined_finites.push(k.clone());
                }
                if first.nonzero_floats.contains(k)
                    && rest.iter().all(|b| b.nonzero_floats.contains(k))
                {
                    joined_nonzeros.push(k.clone());
                }
                if let Some(&(lo0, hi0)) = first.floats.get(k) {
                    if rest.iter().all(|b| b.floats.contains_key(k)) {
                        let mut lo = lo0;
                        let mut hi = hi0;
                        for b in rest {
                            let (bl, bh) = b.floats[k];
                            lo = lo.min(bl);
                            hi = hi.max(bh);
                        }
                        if !lo.is_nan() && !hi.is_nan() && lo <= hi {
                            joined_floats.push((k.clone(), (lo, hi)));
                        }
                    }
                }
                if let Some(&sk0) = first.float_precisions.get(k) {
                    if rest.iter().all(|b| b.float_precisions.get(k) == Some(&sk0)) {
                        joined_precs.push((k.clone(), sk0));
                    }
                }
            }

            // 2. Wipe pre-branch L0 facts for `mv` (and `mv.*`, `__len__*`, `__arr__*`).
            env.remove_var_and_fields(mv);

            // 3. Emit sound SSA phi-node for scalar targets (including multi-var `if`/`else if`/nested `if`),
            //    or invalidate pre-branch SMT premises for non-scalar targets.
            let target_ty = self.resolve_target_type(mv, var_types);
            let mut emitted_phi = false;
            if let Some(prev) = pre_ssa.get(mv) {
                if let Some((cond_e, then_blk, else_opt)) = if_phi
                    && !mutated
                        .iter()
                        .any(|other| other != mv && paths_overlap(other, mv))
                {
                    if let Some(phi_expr) = self.extract_scalar_phi_from_if(
                        cond_e,
                        then_blk,
                        else_opt,
                        mv,
                        prev,
                        &pre_ssa,
                        &non_scalar_mutated,
                        var_types,
                    ) {
                        smt_premises.push((
                            Self::make_bind_eq(mv.clone(), phi_expr, cond_e.span),
                            BTreeMap::new(),
                        ));
                        emitted_phi = true;
                    }
                }
            } else {
                smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, mv));
            }

            // 4. Restore declared type facts (`Pos`, `Fin`, `float_precisions`, etc.).
            self.assume_target_type_facts(mv, var_types, env, smt_int_vars, smt_premises);

            // 5. Merge sound branch-joined L0 facts back into `env` (and integer bounds into SMT).
            for (k, sk) in joined_precs {
                env.float_precisions.insert(k, sk);
            }
            for k in joined_finites {
                env.finite_floats.insert(k);
            }
            for k in joined_nonzeros {
                env.nonzero_floats.insert(k);
            }
            for (k, (lo, hi)) in joined_floats {
                if lo.is_finite() && hi.is_finite() {
                    env.set_float(k, lo, hi);
                } else {
                    env.floats.insert(k, (lo, hi));
                }
            }
            for (k, b) in joined_bools {
                env.bools.insert(k, b);
            }
            for (k, abs) in joined_ints {
                let existing = env.get_int(&k);
                let combined = AbsInt {
                    interval: existing.interval.intersect(abs.interval),
                    cong: existing.cong.meet(abs.cong),
                    non_zero: existing.non_zero || abs.non_zero,
                };
                env.set_int(k.clone(), combined);
                if !emitted_phi
                    && k == *mv
                    && target_ty.as_ref().is_some_and(|t| self.is_int_ty(t))
                {
                    let dummy_span = Span { start: 0, end: 0, line: 0, col: 0, file_id: 0 };
                    if combined.interval.min > (i64::MIN as i128) / 2
                        && combined.interval.min <= i64::MAX as i128
                    {
                        smt_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Ge,
                                    left: Box::new(Expr { kind: ExprKind::Ident(k.clone()), span: dummy_span }),
                                    right: Box::new(Expr { kind: ExprKind::Int(combined.interval.min as i64), span: dummy_span }),
                                },
                                span: dummy_span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                    if combined.interval.max < (i64::MAX as i128) / 2
                        && combined.interval.max >= i64::MIN as i128
                    {
                        smt_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Le,
                                    left: Box::new(Expr { kind: ExprKind::Ident(k.clone()), span: dummy_span }),
                                    right: Box::new(Expr { kind: ExprKind::Int(combined.interval.max as i64), span: dummy_span }),
                                },
                                span: dummy_span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                }
            }
        }
    }

    fn collect_mutated_targets_in_block(
        &self,
        blk: &Block,
        var_types: &BTreeMap<String, TypeExpr>,
        out: &mut BTreeSet<String>,
    ) {
        self.collect_mutated_targets_in_block_opt(blk, Some(var_types), out);
    }

    fn collect_mutated_targets_in_expr(
        &self,
        expr: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
        out: &mut BTreeSet<String>,
    ) {
        self.collect_mutated_targets_in_expr_opt(expr, Some(var_types), out);
    }

    fn collect_mutated_targets_in_block_opt(
        &self,
        blk: &Block,
        var_types: Option<&BTreeMap<String, TypeExpr>>,
        out: &mut BTreeSet<String>,
    ) {
        let mut local_vt: Option<BTreeMap<String, TypeExpr>> = var_types.cloned();
        for stmt in &blk.stmts {
            match stmt {
                Stmt::Let {
                    name, ty, value, ..
                } => {
                    self.collect_mutated_targets_in_expr_opt(value, local_vt.as_ref(), out);
                    if let Some(vt) = local_vt.as_mut() {
                        if name != "_" {
                            let eff_ty = ty
                                .clone()
                                .unwrap_or_else(|| self.infer_expr_type(value, vt));
                            vt.insert(name.clone(), eff_ty);
                        }
                    }
                }
                Stmt::LetTuple {
                    names, ty, value, ..
                } => {
                    self.collect_mutated_targets_in_expr_opt(value, local_vt.as_ref(), out);
                    if let Some(vt) = local_vt.as_mut() {
                        let eff_ty = ty
                            .clone()
                            .unwrap_or_else(|| self.infer_expr_type(value, vt));
                        if let TypeExpr::Tuple(elems, _) = self.resolve_base_type(&eff_ty) {
                            for (n, ety) in names.iter().zip(elems.into_iter()) {
                                if n != "_" {
                                    vt.insert(n.clone(), ety);
                                }
                            }
                        }
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    self.collect_mutated_targets_in_expr_opt(value, local_vt.as_ref(), out);
                    match &target.kind {
                        ExprKind::Ident(s) => {
                            out.insert(s.clone());
                        }
                        ExprKind::Field { target: obj, field } => {
                            if let ExprKind::Ident(s) = &obj.kind {
                                out.insert(format!("{}.{}", s, field));
                            } else if let Some(root) = extract_access_path(obj).and_then(|p| p.into_iter().next()) {
                                out.insert(root);
                            }
                        }
                        ExprKind::Index { target: list_expr, index } => {
                            self.collect_mutated_targets_in_expr_opt(index, local_vt.as_ref(), out);
                            if let Some(lp) = expr_simple_path(list_expr) {
                                out.insert(format!("__arr__{}", lp.replace('.', "__")));
                            } else if let Some(root) = extract_access_path(list_expr).and_then(|p| p.into_iter().next()) {
                                out.insert(root);
                            }
                        }
                        _ => {}
                    }
                }
                Stmt::Mutate { target, body, .. } => {
                    out.insert(target.clone());
                    self.collect_mutated_targets_in_block_opt(body, local_vt.as_ref(), out);
                }
                Stmt::While { cond, body, .. } => {
                    self.collect_mutated_targets_in_expr_opt(cond, local_vt.as_ref(), out);
                    self.collect_mutated_targets_in_block_opt(body, local_vt.as_ref(), out);
                }
                Stmt::For {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    self.collect_mutated_targets_in_expr_opt(iter, local_vt.as_ref(), out);
                    let for_vt = local_vt.as_ref().map(|vt| {
                        let mut fvt = vt.clone();
                        let iter_ty = self.resolve_base_type(&self.infer_expr_type(iter, vt));
                        match (&iter_ty, binding) {
                            (TypeExpr::Named { name, .. }, ForBinding::Ident(v))
                                if name == "Range" && v != "_" =>
                            {
                                fvt.insert(v.clone(), named_ty("Int"));
                            }
                            (TypeExpr::Array { elem, .. }, ForBinding::Ident(v)) if v != "_" => {
                                fvt.insert(v.clone(), (**elem).clone());
                            }
                            (TypeExpr::Named { name, args, .. }, ForBinding::Ident(v))
                                if name == "List" && args.len() == 1 && v != "_" =>
                            {
                                fvt.insert(v.clone(), args[0].clone());
                            }
                            _ => {
                                if let Some(elem_ty) = self.resolve_iterator_elem_ty(&iter_ty) {
                                    match binding {
                                        ForBinding::Ident(v) if v != "_" => {
                                            fvt.insert(v.clone(), elem_ty);
                                        }
                                        ForBinding::Tuple(names) => {
                                            if let TypeExpr::Tuple(elems, _) = self.resolve_base_type(&elem_ty) {
                                                for (i, n) in names.iter().enumerate() {
                                                    if n != "_" {
                                                        if let Some(et) = elems.get(i) {
                                                            fvt.insert(n.clone(), et.clone());
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        fvt
                    });
                    self.collect_mutated_targets_in_block_opt(body, for_vt.as_ref(), out);
                }
                Stmt::Return { value: Some(e), .. }
                | Stmt::Assert { cond: e, .. }
                | Stmt::Expr { expr: e, .. } => {
                    self.collect_mutated_targets_in_expr_opt(e, local_vt.as_ref(), out);
                }
                Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                    self.collect_mutated_targets_in_block_opt(body, local_vt.as_ref(), out);
                }
                Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_mutated_targets_in_expr_opt(tail, local_vt.as_ref(), out);
        }
    }

    fn collect_mutated_targets_in_expr_opt(
        &self,
        expr: &Expr,
        var_types: Option<&BTreeMap<String, TypeExpr>>,
        out: &mut BTreeSet<String>,
    ) {
        match &expr.kind {
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index { target: left, index: right }
            | ExprKind::Range { start: left, end: right } => {
                self.collect_mutated_targets_in_expr_opt(left, var_types, out);
                self.collect_mutated_targets_in_expr_opt(right, var_types, out);
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::TryCast { expr: inner, .. }
            | ExprKind::Try(inner)
            | ExprKind::Await(inner)
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. }
            | ExprKind::ArrayRepeat { value: inner, .. }
            | ExprKind::GenericInst { expr: inner, .. } => {
                self.collect_mutated_targets_in_expr_opt(inner, var_types, out);
            }
            ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
                for e in es {
                    self.collect_mutated_targets_in_expr_opt(e, var_types, out);
                }
            }
            ExprKind::RecordLit { fields, .. } => {
                for (_, e) in fields {
                    self.collect_mutated_targets_in_expr_opt(e, var_types, out);
                }
            }
            ExprKind::Call { callee, args } => {
                self.collect_mutated_targets_in_expr_opt(callee, var_types, out);
                for a in args {
                    self.collect_mutated_targets_in_expr_opt(&a.value, var_types, out);
                }
                let record_target = |e: &Expr, out: &mut BTreeSet<String>| {
                    if let Some(tp) = expr_simple_path(e) {
                        out.insert(tp);
                    } else if let Some(root) = extract_access_path(e).and_then(|ap| ap.into_iter().next()) {
                        out.insert(root);
                    }
                };
                match &callee.kind {
                    ExprKind::Ident(fname) => {
                        if let Some(cands) = self.fn_overloads.get(fname) {
                            let resolved_fd = var_types.and_then(|vt| {
                                self.select_overload(fname, cands, false, &[], args, vt, Span::default()).ok()
                            });
                            if let Some(fd) = resolved_fd {
                                for (p, a) in fd.params.iter().zip(args.iter()) {
                                    if p.is_inout {
                                        record_target(&a.value, out);
                                    }
                                }
                            } else {
                                for fd in cands {
                                    for (p, a) in fd.params.iter().zip(args.iter()) {
                                        if p.is_inout {
                                            record_target(&a.value, out);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ExprKind::GenericInst { expr: inner, type_args } => {
                        if let ExprKind::Ident(fname) = &inner.kind {
                            if let Some(cands) = self.fn_overloads.get(fname) {
                                let resolved_fd = var_types.and_then(|vt| {
                                    self.select_overload(fname, cands, false, type_args, args, vt, Span::default()).ok()
                                });
                                if let Some(fd) = resolved_fd {
                                    for (p, a) in fd.params.iter().zip(args.iter()) {
                                        if p.is_inout {
                                            record_target(&a.value, out);
                                        }
                                    }
                                } else {
                                    for fd in cands {
                                        for (p, a) in fd.params.iter().zip(args.iter()) {
                                            if p.is_inout {
                                                record_target(&a.value, out);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ExprKind::Field { target, field } => {
                        let mut resolved_mdecl: Option<FnDecl> = None;
                        if let Some(vt) = var_types {
                            if let ExprKind::Ident(tname) = &target.kind {
                                if !vt.contains_key(tname) && self.is_known_type_name(tname) {
                                    resolved_mdecl = self.resolve_assoc_method_overload_best(tname, field, &[], args, vt);
                                }
                            } else if let ExprKind::GenericInst { expr: inner, .. } = &target.kind {
                                if let ExprKind::Ident(tname) = &inner.kind {
                                    resolved_mdecl = self.resolve_assoc_method_overload_best(tname, field, &[], args, vt);
                                }
                            }
                            if resolved_mdecl.is_none() {
                                let recv_ty = self.infer_expr_type(target, vt);
                                resolved_mdecl = self.resolve_method_overload_best(&recv_ty, field, &[], args, vt);
                            }
                        }
                        if let Some(mdecl) = resolved_mdecl {
                            let has_self = mdecl.params.first().is_some_and(|p| p.name == "self");
                            if has_self && mdecl.params[0].is_inout {
                                record_target(target, out);
                            }
                            let exp_params = if has_self { &mdecl.params[1..] } else { &mdecl.params[..] };
                            for (p, a) in exp_params.iter().zip(args.iter()) {
                                if p.is_inout {
                                    record_target(&a.value, out);
                                }
                            }
                        } else {
                            // Conservative fallback whenever receiver type is unknown/unresolved:
                            // inspect ALL methods named `field` across inherent methods, impl methods,
                            // and interfaces for BOTH `inout self` AND explicit `inout` arguments!
                            let mut candidates: Vec<&[_]> = Vec::new();
                            for ((_, mn), fds) in self.inherent_methods.iter() {
                                if mn == field {
                                    for fd in fds {
                                        candidates.push(&fd.params);
                                    }
                                }
                            }
                            for ((_, mn), fds) in self.impl_methods.iter() {
                                if mn == field {
                                    for (_, fd) in fds {
                                        candidates.push(&fd.params);
                                    }
                                }
                            }
                            for iface in self.interfaces.values() {
                                for m in &iface.methods {
                                    if &m.name == field {
                                        candidates.push(&m.params);
                                    }
                                }
                            }
                            for params in candidates {
                                let has_self = params.first().is_some_and(|p| p.name == "self");
                                if has_self && params[0].is_inout {
                                    record_target(target, out);
                                }
                                let exp_params = if has_self { &params[1..] } else { params };
                                for (p, a) in exp_params.iter().zip(args.iter()) {
                                    if p.is_inout {
                                        record_target(&a.value, out);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            }
            | ExprKind::ComptimeIf {
                cond,
                then_block,
                else_branch,
            } => {
                self.collect_mutated_targets_in_expr_opt(cond, var_types, out);
                self.collect_mutated_targets_in_block_opt(then_block, var_types, out);
                if let Some(eb) = else_branch {
                    self.collect_mutated_targets_in_expr_opt(eb, var_types, out);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_mutated_targets_in_expr_opt(scrutinee, var_types, out);
                let scrut_ty = var_types.map(|vt| self.infer_expr_type(scrutinee, vt));
                for a in arms {
                    let arm_vt = var_types.map(|vt| {
                        let mut avt = vt.clone();
                        if let Some(ref st) = scrut_ty {
                            self.bind_match_arm_types(st, a, &mut avt);
                        }
                        avt
                    });
                    if let Some(g) = &a.guard {
                        self.collect_mutated_targets_in_expr_opt(g, arm_vt.as_ref(), out);
                    }
                    self.collect_mutated_targets_in_expr_opt(&a.body, arm_vt.as_ref(), out);
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                self.collect_mutated_targets_in_block_opt(b, var_types, out);
            }
            ExprKind::ComptimeFor { iter, body, .. } => {
                self.collect_mutated_targets_in_expr_opt(iter, var_types, out);
                self.collect_mutated_targets_in_block_opt(body, var_types, out);
            }
            _ => {}
        }
    }
}

fn paths_overlap(a: &str, b: &str) -> bool {
    crate::l0::key_matches_var(a, b) || crate::l0::key_matches_var(b, a)
}

fn rename_ident_in_premises(
    premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    old_name: &str,
    new_name: &str,
) {
    premises.retain_mut(|(p, subst)| {
        let mut subst_has_key = false;
        for (k, v) in subst.iter_mut() {
            if k == old_name {
                subst_has_key = true;
            }
            if v == old_name {
                *v = new_name.to_string();
            } else if let Some(nv) = crate::l0::rename_key_var(v, old_name, new_name) {
                *v = nv;
            }
        }
        let ok = if subst_has_key {
            true
        } else {
            rename_ident_in_expr_checked(p, old_name, new_name)
        };
        if !ok {
            return false;
        }
        // Fail-Closed: if the premise still references `old_name` after rewriting, drop it!
        !premise_mentions_target(p, subst, old_name)
    });
}

fn rename_ident_in_expr(expr: &mut Expr, old_name: &str, new_name: &str) {
    let _ = rename_ident_in_expr_checked(expr, old_name, new_name);
}

fn rename_ident_in_block_checked(blk: &mut Block, old_name: &str, new_name: &str) -> bool {
    let mut shadowed = false;
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                if !shadowed && !rename_ident_in_expr_checked(value, old_name, new_name) {
                    return false;
                }
                if name == new_name {
                    return false;
                }
                if crate::l0::key_matches_var(old_name, name) {
                    shadowed = true;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                if !shadowed && !rename_ident_in_expr_checked(value, old_name, new_name) {
                    return false;
                }
                if names.iter().any(|n| n == new_name) {
                    return false;
                }
                if names
                    .iter()
                    .any(|n| crate::l0::key_matches_var(old_name, n))
                {
                    shadowed = true;
                }
            }
            Stmt::Expr { expr: e, .. }
            | Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. } => {
                if !shadowed && !rename_ident_in_expr_checked(e, old_name, new_name) {
                    return false;
                }
            }
            Stmt::Return { value: None, .. }
            | Stmt::Break { .. }
            | Stmt::Continue { .. } => {}
            Stmt::Assign { .. }
            | Stmt::Mutate { .. }
            | Stmt::While { .. }
            | Stmt::For { .. }
            | Stmt::Defer { .. }
            | Stmt::Ghost { .. } => return false,
        }
    }
    if let Some(tail) = &mut blk.tail {
        if !shadowed && !rename_ident_in_expr_checked(tail, old_name, new_name) {
            return false;
        }
    }
    true
}

fn rename_ident_in_expr_checked(expr: &mut Expr, old_name: &str, new_name: &str) -> bool {
    match &mut expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::UnitValue { .. } => true,
        ExprKind::Ident(s) => {
            if s == old_name {
                *s = new_name.to_string();
            } else if !old_name.contains('.')
                && !old_name.starts_with("__len__")
                && !old_name.starts_with("__arr__")
                && !old_name.starts_with("__set__")
            {
                if let Some(nv) = crate::l0::rename_key_var(s, old_name, new_name) {
                    *s = nv;
                }
            }
            true
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                if format!("{}.{}", base, field) == old_name {
                    expr.kind = ExprKind::Ident(new_name.to_string());
                    return true;
                }
            }
            rename_ident_in_expr_checked(target, old_name, new_name)
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        } => {
            rename_ident_in_expr_checked(left, old_name, new_name)
                && rename_ident_in_expr_checked(right, old_name, new_name)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            rename_ident_in_expr_checked(inner, old_name, new_name)
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => es
            .iter_mut()
            .all(|e| rename_ident_in_expr_checked(e, old_name, new_name)),
        ExprKind::RecordLit { fields, .. } => fields
            .iter_mut()
            .all(|(_, e)| rename_ident_in_expr_checked(e, old_name, new_name)),
        // Do NOT rename inside `old(...)` — `old(x)` stays pinned to `old__x`!
        ExprKind::Old(_) => true,
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "len" && args.len() == 1 {
                    if let Some(lpath) = expr_simple_path(&args[0].value) {
                        if format!("__len__{}", lpath.replace('.', "__")) == old_name {
                            expr.kind = ExprKind::Ident(new_name.to_string());
                            return true;
                        }
                    }
                }
            } else if !rename_ident_in_expr_checked(callee, old_name, new_name) {
                return false;
            }
            args.iter_mut()
                .all(|a| rename_ident_in_expr_checked(&mut a.value, old_name, new_name))
        }
        ExprKind::Index { target, index } => {
            if !rename_ident_in_expr_checked(index, old_name, new_name) {
                return false;
            }
            if let Some(lpath) = expr_simple_path(target) {
                let ak = if lpath.starts_with("__arr__") {
                    lpath.clone()
                } else {
                    format!("__arr__{}", lpath.replace('.', "__"))
                };
                if ak == old_name {
                    if lpath.starts_with("__arr__") {
                        target.kind = ExprKind::Ident(new_name.to_string());
                    } else {
                        // Preserve runtime OOB bounds check (`0 <= idx < __len__<lpath>`) explicitly
                        // via `__smt_list_get(prev_arr, __len__<lpath>, idx)` across array SSA steps!
                        let lk = format!("__len__{}", lpath.replace('.', "__"));
                        let idx_val = (**index).clone();
                        let sp = expr.span;
                        expr.kind = ExprKind::Call {
                            callee: Box::new(Expr {
                                kind: ExprKind::Ident("__smt_list_get".into()),
                                span: sp,
                            }),
                            args: vec![
                                CallArg {
                                    name: None,
                                    value: Expr {
                                        kind: ExprKind::Ident(new_name.to_string()),
                                        span: sp,
                                    },
                                },
                                CallArg {
                                    name: None,
                                    value: Expr {
                                        kind: ExprKind::Ident(lk),
                                        span: sp,
                                    },
                                },
                                CallArg {
                                    name: None,
                                    value: idx_val,
                                },
                            ],
                        };
                    }
                    return true;
                }
            }
            rename_ident_in_expr_checked(target, old_name, new_name)
        }
        ExprKind::Quantifier {
            var,
            lo,
            hi,
            body,
            ..
        } => {
            if !rename_ident_in_expr_checked(lo, old_name, new_name)
                || !rename_ident_in_expr_checked(hi, old_name, new_name)
            {
                return false;
            }
            if var == new_name {
                return false;
            }
            if !crate::l0::key_matches_var(old_name, var) {
                rename_ident_in_expr_checked(body, old_name, new_name)
            } else {
                true
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if !rename_ident_in_expr_checked(cond, old_name, new_name) {
                return false;
            }
            if !rename_ident_in_block_checked(then_block, old_name, new_name) {
                return false;
            }
            if let Some(eb) = else_branch {
                if !rename_ident_in_expr_checked(eb, old_name, new_name) {
                    return false;
                }
            }
            true
        }
        ExprKind::Block(blk) => rename_ident_in_block_checked(blk, old_name, new_name),
        ExprKind::Match { scrutinee, arms } => {
            if !rename_ident_in_expr_checked(scrutinee, old_name, new_name) {
                return false;
            }
            for arm in arms {
                let mut bound = BTreeSet::new();
                for p in &arm.patterns {
                    collect_pattern_bindings(p, &mut bound);
                }
                if bound.contains(new_name) {
                    return false;
                }
                if !bound
                    .iter()
                    .any(|b| crate::l0::key_matches_var(old_name, b))
                {
                    if let Some(g) = &mut arm.guard {
                        if !rename_ident_in_expr_checked(g, old_name, new_name) {
                            return false;
                        }
                    }
                    if !rename_ident_in_expr_checked(&mut arm.body, old_name, new_name) {
                        return false;
                    }
                }
            }
            true
        }
        ExprKind::Lambda { .. }
        | ExprKind::Unsafe(_)
        | ExprKind::Comptime(_)
        | ExprKind::ComptimeIf { .. }
        | ExprKind::ComptimeFor { .. }
        | ExprKind::MacroCall { .. }
        | ExprKind::QuoteExpr(_)
        | ExprKind::QuoteItems(_) => false,
    }
}

fn rewrite_old_to_prev_in_block(blk: &mut Block, old_map: &BTreeMap<String, String>) {
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                rewrite_old_to_prev_in_expr(value, old_map);
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_old_to_prev_in_expr(target, old_map);
                rewrite_old_to_prev_in_expr(value, old_map);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => rewrite_old_to_prev_in_expr(e, old_map),
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        rewrite_old_to_prev_in_expr(t, old_map);
    }
}

fn rewrite_old_to_prev_in_expr(expr: &mut Expr, old_map: &BTreeMap<String, String>) {
    match &mut expr.kind {
        ExprKind::Old(inner) => {
            if let Some(p) = expr_simple_path(inner) {
                if let Some(prev) = old_map.get(&p) {
                    expr.kind = ExprKind::Ident(prev.clone());
                }
            }
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index {
            target: left,
            index: right,
        }
        | ExprKind::Range {
            start: left,
            end: right,
        } => {
            rewrite_old_to_prev_in_expr(left, old_map);
            rewrite_old_to_prev_in_expr(right, old_map);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            rewrite_old_to_prev_in_expr(inner, old_map);
        }
        ExprKind::Call { callee, args } => {
            rewrite_old_to_prev_in_expr(callee, old_map);
            for a in args {
                rewrite_old_to_prev_in_expr(&mut a.value, old_map);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                rewrite_old_to_prev_in_expr(e, old_map);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, e) in fields {
                rewrite_old_to_prev_in_expr(e, old_map);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            rewrite_old_to_prev_in_expr(cond, old_map);
            rewrite_old_to_prev_in_block(then_block, old_map);
            if let Some(eb) = else_branch {
                rewrite_old_to_prev_in_expr(eb, old_map);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_old_to_prev_in_expr(scrutinee, old_map);
            for a in arms {
                if let Some(g) = &mut a.guard {
                    rewrite_old_to_prev_in_expr(g, old_map);
                }
                rewrite_old_to_prev_in_expr(&mut a.body, old_map);
            }
        }
        ExprKind::Block(b) => rewrite_old_to_prev_in_block(b, old_map),
        ExprKind::Quantifier { lo, hi, body, .. } => {
            rewrite_old_to_prev_in_expr(lo, old_map);
            rewrite_old_to_prev_in_expr(hi, old_map);
            rewrite_old_to_prev_in_expr(body, old_map);
        }
        _ => {}
    }
}

fn block_contains_old(blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => expr_contains_old(value),
        Stmt::Assign { target, value, .. } => {
            expr_contains_old(target) || expr_contains_old(value)
        }
        Stmt::Return { value: Some(e), .. }
        | Stmt::Assert { cond: e, .. }
        | Stmt::Expr { expr: e, .. } => expr_contains_old(e),
        Stmt::While { cond, body, .. } => expr_contains_old(cond) || block_contains_old(body),
        Stmt::For { iter, body, .. } => expr_contains_old(iter) || block_contains_old(body),
        Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
            block_contains_old(body)
        }
        _ => false,
    }) || blk.tail.as_deref().is_some_and(expr_contains_old)
}

fn expr_contains_old(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Old(_) => true,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index {
            target: left,
            index: right,
        }
        | ExprKind::Range {
            start: left,
            end: right,
        } => expr_contains_old(left) || expr_contains_old(right),
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => expr_contains_old(inner),
        ExprKind::Call { callee, args } => {
            expr_contains_old(callee) || args.iter().any(|a| expr_contains_old(&a.value))
        }
        ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
            es.iter().any(expr_contains_old)
        }
        ExprKind::RecordLit { fields, .. } => fields.iter().any(|(_, e)| expr_contains_old(e)),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        }
        | ExprKind::ComptimeIf {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_old(cond)
                || block_contains_old(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_old)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_old(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_contains_old)
                        || expr_contains_old(&a.body)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => block_contains_old(b),
        ExprKind::ComptimeFor { iter, body, .. } => {
            expr_contains_old(iter) || block_contains_old(body)
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            expr_contains_old(lo) || expr_contains_old(hi) || expr_contains_old(body)
        }
        ExprKind::Lambda { body, .. } => expr_contains_old(body),
        _ => false,
    }
}

fn block_contains_break(blk: &Block) -> bool {
    for s in &blk.stmts {
        match s {
            Stmt::Break { .. } => return true,
            Stmt::Expr { expr, .. } => {
                if expr_contains_break(expr) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(expr_contains_break)
}

fn expr_contains_break(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { then_block, else_branch, .. } => {
            block_contains_break(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_break)
        }
        ExprKind::Match { arms, .. } => arms.iter().any(|a| expr_contains_break(&a.body)),
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_contains_break(b),
        _ => false,
    }
}

fn assign_op_to_binop(op: AssignOp) -> Option<BinOp> {
    match op {
        AssignOp::Set => None,
        AssignOp::AddSet => Some(BinOp::Add),
        AssignOp::SubSet => Some(BinOp::Sub),
        AssignOp::MulSet => Some(BinOp::Mul),
        AssignOp::DivSet => Some(BinOp::Div),
        AssignOp::BitAndSet => Some(BinOp::BitAnd),
        AssignOp::BitOrSet => Some(BinOp::BitOr),
        AssignOp::BitXorSet => Some(BinOp::BitXor),
        AssignOp::ShlSet => Some(BinOp::Shl),
        AssignOp::ShrSet => Some(BinOp::Shr),
    }
}

fn pattern_is_irrefutable(pat: &Pattern) -> bool {
    match pat {
        Pattern::Wildcard(_) | Pattern::Ident(_, _) => true,
        Pattern::Tuple(pats, _) => pats.iter().all(pattern_is_irrefutable),
        _ => false,
    }
}

fn collect_pattern_bindings(pat: &Pattern, out: &mut BTreeSet<String>) {
    crate::l0::collect_pattern_bindings(pat, out);
}

fn block_always_diverges(blk: &Block) -> bool {
    if blk.stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. }
        )
    }) {
        return true;
    }
    if let Some(tail) = &blk.tail {
        if let ExprKind::If {
            then_block,
            else_branch: Some(eb),
            ..
        } = &tail.kind
        {
            return block_always_diverges(then_block) && expr_always_diverges(eb);
        }
    }
    false
}

fn expr_always_diverges(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Block(b) => block_always_diverges(b),
        ExprKind::If {
            then_block,
            else_branch: Some(eb),
            ..
        } => block_always_diverges(then_block) && expr_always_diverges(eb),
        _ => false,
    }
}

fn expr_mentions_ident(expr: &Expr, ident: &str) -> bool {
    let prefix = format!("{}.", ident);
    match &expr.kind {
        ExprKind::Ident(s) => s == ident || s.starts_with(&prefix),
        ExprKind::Field { target, .. } => expr_mentions_ident(target, ident),
        ExprKind::Index { target, index } => {
            let arr_match = matches!(&target.kind, ExprKind::Ident(s) if format!("__arr__{}", s) == ident || s == ident);
            arr_match || expr_mentions_ident(target, ident) || expr_mentions_ident(index, ident)
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            expr_mentions_ident(lo, ident)
                || expr_mentions_ident(hi, ident)
                || (var != ident && expr_mentions_ident(body, ident))
        }
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_ident(left, ident) || expr_mentions_ident(right, ident)
        }
        ExprKind::Unary { expr: inner, .. } => expr_mentions_ident(inner, ident),
        ExprKind::Call { args, .. } => args.iter().any(|a| expr_mentions_ident(&a.value, ident)),
        _ => false,
    }
}

fn substitute_expr_idents(expr: &Expr, map: &BTreeMap<String, Expr>) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Ident(s) => {
            if let Some(repl) = map.get(s) {
                return repl.clone();
            }
            expr.kind.clone()
        }
        ExprKind::Field { target, field } => ExprKind::Field {
            target: Box::new(substitute_expr_idents(target, map)),
            field: field.clone(),
        },
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(substitute_expr_idents(left, map)),
            right: Box::new(substitute_expr_idents(right, map)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_expr_idents(inner, map)),
        },
        ExprKind::Old(inner) => ExprKind::Old(Box::new(substitute_expr_idents(inner, map))),
        ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
            expr: Box::new(substitute_expr_idents(inner, map)),
            ty: ty.clone(),
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(substitute_expr_idents(target, map)),
            index: Box::new(substitute_expr_idents(index, map)),
        },
        ExprKind::Quantifier {
            is_forall,
            var,
            lo,
            hi,
            body,
        } => {
            let mut inner_map = map.clone();
            inner_map.remove(var);
            ExprKind::Quantifier {
                is_forall: *is_forall,
                var: var.clone(),
                lo: Box::new(substitute_expr_idents(lo, map)),
                hi: Box::new(substitute_expr_idents(hi, map)),
                body: Box::new(substitute_expr_idents(body, &inner_map)),
            }
        }
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: callee.clone(),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: substitute_expr_idents(&a.value, map),
                })
                .collect(),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

fn substitute_field_idents(expr: &Expr, fields: &[FieldDecl], prefix: &str) -> Expr {
    let field_set: BTreeSet<&str> = fields.iter().map(|f| f.name.as_str()).collect();
    fn rewrite(e: &Expr, fields: &BTreeSet<&str>, prefix: &str) -> Expr {
        let kind = match &e.kind {
            ExprKind::Ident(s) if fields.contains(s.as_str()) => ExprKind::Field {
                target: Box::new(Expr {
                    kind: ExprKind::Ident(prefix.to_string()),
                    span: e.span,
                }),
                field: s.clone(),
            },
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(rewrite(left, fields, prefix)),
                right: Box::new(rewrite(right, fields, prefix)),
            },
            ExprKind::Unary { op, expr } => ExprKind::Unary {
                op: *op,
                expr: Box::new(rewrite(expr, fields, prefix)),
            },
            ExprKind::Call { callee, args } => ExprKind::Call {
                callee: callee.clone(),
                args: args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: rewrite(&a.value, fields, prefix),
                    })
                    .collect(),
            },
            other => other.clone(),
        };
        Expr { kind, span: e.span }
    }
    rewrite(expr, &field_set, prefix)
}

fn substitute_self_fields(expr: &Expr) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(s) = &target.kind {
                if s == "self" {
                    return Expr {
                        kind: ExprKind::Ident(field.clone()),
                        span: expr.span,
                    };
                }
            }
            expr.kind.clone()
        }
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(substitute_self_fields(left)),
            right: Box::new(substitute_self_fields(right)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_self_fields(inner)),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

fn collect_expr_float_refs(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                out.insert(format!("{}.{}", base, field));
            }
        }
        ExprKind::Old(inner) => collect_expr_float_refs(inner, out),
        ExprKind::Unary { expr: inner, .. } | ExprKind::Cast { expr: inner, .. } => {
            collect_expr_float_refs(inner, out);
        }
        ExprKind::Binary { left, right, .. } => {
            collect_expr_float_refs(left, out);
            collect_expr_float_refs(right, out);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                collect_expr_float_refs(&a.value, out);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            collect_expr_float_refs(cond, out);
            if let Some(t) = &then_block.tail {
                collect_expr_float_refs(t, out);
            }
            if let Some(e) = else_branch {
                collect_expr_float_refs(e, out);
            }
        }
        ExprKind::Block(b) => {
            if let Some(t) = &b.tail {
                collect_expr_float_refs(t, out);
            }
        }
        _ => {}
    }
}

fn expr_contains_quantifier(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Quantifier { .. } => true,
        ExprKind::Binary { left, right, .. } => {
            expr_contains_quantifier(left) || expr_contains_quantifier(right)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::Old(inner) => expr_contains_quantifier(inner),
        ExprKind::Field { target, .. } => expr_contains_quantifier(target),
        ExprKind::Index { target, index } => {
            expr_contains_quantifier(target) || expr_contains_quantifier(index)
        }
        ExprKind::Call { callee, args } => {
            expr_contains_quantifier(callee)
                || args.iter().any(|a| expr_contains_quantifier(&a.value))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_quantifier(cond)
                || block_contains_quantifier(then_block)
                || else_branch
                    .as_deref()
                    .is_some_and(expr_contains_quantifier)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_quantifier(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_contains_quantifier)
                        || expr_contains_quantifier(&a.body)
                })
        }
        ExprKind::Block(b) => block_contains_quantifier(b),
        _ => false,
    }
}

fn block_contains_quantifier(blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } => expr_contains_quantifier(value),
        Stmt::Return { value: Some(e), .. } | Stmt::Expr { expr: e, .. } => {
            expr_contains_quantifier(e)
        }
        _ => false,
    }) || blk.tail.as_deref().is_some_and(expr_contains_quantifier)
}

fn apply_mutate_block_symbolic(
    var: &str,
    blk: &Block,
    sym_fields: &mut BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    mutated_any: &mut bool,
) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Assign {
                target, op, value, ..
            } => {
                if let ExprKind::Field { target: obj, field } = &target.kind {
                    if matches!(&obj.kind, ExprKind::Ident(s) if s == var) {
                        let mut subst = BTreeMap::new();
                        for (k, v) in sym_fields.iter() {
                            subst.insert(format!("{}.{}", var, k), v.clone());
                            subst.insert(k.clone(), v.clone());
                        }
                        if let Ok(rhs) = crate::smt::encode_expr_with_reals(value, &subst, real_vars) {
                            let cur = sym_fields
                                .get(field)
                                .cloned()
                                .unwrap_or_else(|| crate::smt::smt_ident(&format!("{}.{}", var, field)));
                            let is_real_field = real_vars.contains(&format!("{}.{}", var, field))
                                || real_vars.contains(&crate::smt::smt_ident(&format!("{}.{}", var, field)));
                            let updated = match op {
                                AssignOp::Set => rhs,
                                AssignOp::AddSet => format!("(+ {} {})", cur, rhs),
                                AssignOp::SubSet => format!("(- {} {})", cur, rhs),
                                AssignOp::MulSet => format!("(* {} {})", cur, rhs),
                                AssignOp::DivSet => {
                                    if is_real_field {
                                        format!("(/ {} {})", cur, rhs)
                                    } else {
                                        crate::smt::encode_smt_tdiv(&cur, &rhs)
                                    }
                                }
                                AssignOp::BitAndSet
                                | AssignOp::BitOrSet
                                | AssignOp::BitXorSet
                                | AssignOp::ShlSet
                                | AssignOp::ShrSet => cur,
                            };
                            sym_fields.insert(field.clone(), updated);
                            *mutated_any = true;
                        }
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                apply_mutate_expr_symbolic(var, expr, sym_fields, real_vars, mutated_any);
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        apply_mutate_expr_symbolic(var, tail, sym_fields, real_vars, mutated_any);
    }
}

fn apply_mutate_expr_symbolic(
    var: &str,
    expr: &Expr,
    sym_fields: &mut BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    mutated_any: &mut bool,
) {
    match &expr.kind {
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let mut subst = BTreeMap::new();
            for (k, v) in sym_fields.iter() {
                subst.insert(format!("{}.{}", var, k), v.clone());
                subst.insert(k.clone(), v.clone());
            }
            let Ok(cond_smt) = crate::smt::encode_expr_with_reals(cond, &subst, real_vars) else {
                return;
            };
            let mut then_fields = sym_fields.clone();
            let mut else_fields = sym_fields.clone();
            let mut m1 = false;
            let mut m2 = false;
            apply_mutate_block_symbolic(var, then_block, &mut then_fields, real_vars, &mut m1);
            if let Some(eb) = else_branch {
                apply_mutate_expr_symbolic(var, eb, &mut else_fields, real_vars, &mut m2);
            }
            if m1 || m2 {
                *mutated_any = true;
                let keys: Vec<String> = sym_fields.keys().cloned().collect();
                for k in keys {
                    let t = &then_fields[&k];
                    let e = &else_fields[&k];
                    if t != e {
                        sym_fields.insert(k, format!("(ite {} {} {})", cond_smt, t, e));
                    }
                }
            }
        }
        ExprKind::Block(b) => {
            apply_mutate_block_symbolic(var, b, sym_fields, real_vars, mutated_any)
        }
        _ => {}
    }
}

fn eval_const_int(
    expr: &Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    layout: &LayoutEngine,
) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Ident(s) => consts.get(s).and_then(|(_, iv, _)| *iv),
        ExprKind::Cast { expr: inner, ty } => {
            let v = eval_const_int(inner, consts, layout)?;
            if let TypeExpr::Named { name, .. } = layout.resolve_alias(ty) {
                if let Some(sk) = ScalarKind::from_name(&name) {
                    return Some(match sk {
                        ScalarKind::I8 => (v as i8) as i64,
                        ScalarKind::I16 => (v as i16) as i64,
                        ScalarKind::I32 => (v as i32) as i64,
                        ScalarKind::U8 => (v as u8) as i64,
                        ScalarKind::U16 => (v as u16) as i64,
                        ScalarKind::U32 => (v as u32) as i64,
                        _ => v,
                    });
                }
            }
            Some(v)
        }
        ExprKind::Unary { op, expr: inner } => {
            let v = eval_const_int(inner, consts, layout)?;
            match op {
                UnOp::Neg => Some(v.wrapping_neg()),
                UnOp::BitNot => Some(!v),
                UnOp::Not => None,
            }
        }
        ExprKind::Binary { op, left, right } => {
            let l = eval_const_int(left, consts, layout)?;
            let r = eval_const_int(right, consts, layout)?;
            match op {
                BinOp::Add => Some(l.wrapping_add(r)),
                BinOp::Sub => Some(l.wrapping_sub(r)),
                BinOp::Mul => Some(l.wrapping_mul(r)),
                BinOp::Div if r != 0 => Some(l.wrapping_div(r)),
                BinOp::Mod if r != 0 => Some(l.wrapping_rem(r)),
                BinOp::BitAnd => Some(l & r),
                BinOp::BitOr => Some(l | r),
                BinOp::BitXor => Some(l ^ r),
                BinOp::Shl => Some(l.wrapping_shl(r as u32)),
                BinOp::Shr => Some(l.wrapping_shr(r as u32)),
                _ => None,
            }
        }
        ExprKind::Call { callee, args } => match &callee.kind {
            ExprKind::GenericInst { expr: inner, type_args } if args.is_empty() => {
                if let ExprKind::Ident(fn_name) = &inner.kind {
                    if let Some(ta) = type_args.first() {
                        if fn_name == "size_of" {
                            return Some(layout.size_and_align(ta).0 as i64);
                        }
                        if fn_name == "align_of" {
                            return Some(layout.size_and_align(ta).1 as i64);
                        }
                    }
                }
                None
            }
            ExprKind::Ident(fn_name) if fn_name == "offset_of" && args.len() == 2 => {
                if let (ExprKind::Ident(tname), ExprKind::Str(fname)) =
                    (&args[0].value.kind, &args[1].value.kind)
                {
                    return layout.offset_of(tname, fname).map(|o| o as i64);
                }
                None
            }
            _ => None,
        },
        _ => None,
    }
}

fn eval_const_float(
    expr: &Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
) -> Option<f64> {
    let no_shadow = BTreeSet::new();
    eval_const_float_for_scalar(expr, consts, &no_shadow, Some(ScalarKind::F64))
}

fn eval_const_float_for_scalar(
    expr: &Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    shadowed_consts: &BTreeSet<String>,
    scalar: Option<ScalarKind>,
) -> Option<f64> {
    match scalar {
        Some(ScalarKind::F64) | None => match &expr.kind {
            ExprKind::Float(f) => Some(*f),
            ExprKind::Ident(s) => {
                if shadowed_consts.contains(s) {
                    None
                } else {
                    consts.get(s).and_then(|(_, _, fv)| *fv)
                }
            }
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                eval_const_float_for_scalar(inner, consts, shadowed_consts, Some(ScalarKind::F64))
                    .map(|v| -v)
            }
            ExprKind::Binary { op, left, right } => {
                let l = eval_const_float_for_scalar(
                    left,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F64),
                )?;
                let r = eval_const_float_for_scalar(
                    right,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F64),
                )?;
                match op {
                    BinOp::Add => Some(l + r),
                    BinOp::Sub => Some(l - r),
                    BinOp::Mul => Some(l * r),
                    BinOp::Div => Some(l / r),
                    _ => None,
                }
            }
            _ => None,
        },
        Some(ScalarKind::F32) => match &expr.kind {
            ExprKind::Float(f) => Some((*f as f32) as f64),
            ExprKind::Ident(s) => {
                if shadowed_consts.contains(s) {
                    None
                } else {
                    consts
                        .get(s)
                        .and_then(|(_, _, fv)| fv.map(|v| (v as f32) as f64))
                }
            }
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                eval_const_float_for_scalar(inner, consts, shadowed_consts, Some(ScalarKind::F32))
                    .map(|v| (-(v as f32)) as f64)
            }
            ExprKind::Binary { op, left, right } => {
                let l = eval_const_float_for_scalar(
                    left,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F32),
                )? as f32;
                let r = eval_const_float_for_scalar(
                    right,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F32),
                )? as f32;
                let res = match op {
                    BinOp::Add => l + r,
                    BinOp::Sub => l - r,
                    BinOp::Mul => l * r,
                    BinOp::Div => l / r,
                    _ => return None,
                };
                Some(res as f64)
            }
            _ => None,
        },
        // `Float16` / `BFloat16`: never fabricate an `f64` constant result!
        _ => None,
    }
}

fn eval_float_term(expr: &Expr, self_val: f64) -> Option<f64> {
    match &expr.kind {
        ExprKind::Float(f) => Some(*f),
        ExprKind::Int(n) => Some(*n as f64),
        ExprKind::Ident(s) if s == "self" => Some(self_val),
        ExprKind::Unary { op: UnOp::Neg, expr: inner } => eval_float_term(inner, self_val).map(|v| -v),
        ExprKind::Binary { op, left, right } => {
            let l = eval_float_term(left, self_val)?;
            let r = eval_float_term(right, self_val)?;
            match op {
                BinOp::Add => Some(l + r),
                BinOp::Sub => Some(l - r),
                BinOp::Mul => Some(l * r),
                BinOp::Div => Some(l / r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn check_float_refinement_l0(pred: &Expr, self_val: f64) -> Option<bool> {
    match &pred.kind {
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => Some(
                check_float_refinement_l0(left, self_val)?
                    && check_float_refinement_l0(right, self_val)?,
            ),
            BinOp::Or => Some(
                check_float_refinement_l0(left, self_val)?
                    || check_float_refinement_l0(right, self_val)?,
            ),
            BinOp::Lt => Some(eval_float_term(left, self_val)? < eval_float_term(right, self_val)?),
            BinOp::Le => Some(eval_float_term(left, self_val)? <= eval_float_term(right, self_val)?),
            BinOp::Gt => Some(eval_float_term(left, self_val)? > eval_float_term(right, self_val)?),
            BinOp::Ge => Some(eval_float_term(left, self_val)? >= eval_float_term(right, self_val)?),
            BinOp::Eq => Some(eval_float_term(left, self_val)? == eval_float_term(right, self_val)?),
            BinOp::Ne => Some(eval_float_term(left, self_val)? != eval_float_term(right, self_val)?),
            _ => None,
        },
        ExprKind::Unary { op: UnOp::Not, expr: inner } => {
            check_float_refinement_l0(inner, self_val).map(|b| !b)
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite") && args.len() == 1 =>
        {
            Some(eval_float_term(&args[0].value, self_val)?.is_finite())
        }
        _ => None,
    }
}

/// Strictly sound float interval predicate check for `self in [lo, hi]` (with finite `lo <= hi`).
/// Unlike naive endpoint evaluation (which is unsound for non-convex predicates like `self != 0.0`
/// on `[-1.0, 1.0]`), this only returns `Some(true)` when EVERY `x in [lo, hi]` satisfies `pred`.
fn check_float_interval_l0(pred: &Expr, lo: f64, hi: f64) -> Option<bool> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return None;
    }
    fn const_float(e: &Expr) -> Option<f64> {
        match &e.kind {
            ExprKind::Float(x) if x.is_finite() => Some(*x),
            ExprKind::Int(n) => Some(*n as f64),
            ExprKind::Unary { op: UnOp::Neg, expr } => const_float(expr).map(|v| -v),
            _ => None,
        }
    }
    let is_self = |e: &Expr| matches!(&e.kind, ExprKind::Ident(s) if s == "self");
    match &pred.kind {
        ExprKind::Binary { op: BinOp::And, left, right } => Some(
            check_float_interval_l0(left, lo, hi)? && check_float_interval_l0(right, lo, hi)?,
        ),
        ExprKind::Binary { op: BinOp::Or, left, right } => {
            if check_float_interval_l0(left, lo, hi) == Some(true)
                || check_float_interval_l0(right, lo, hi) == Some(true)
            {
                Some(true)
            } else {
                None
            }
        }
        ExprKind::Binary { op, left, right } => {
            let (norm_op, c) = if is_self(left) {
                (*op, const_float(right)?)
            } else if is_self(right) {
                let flipped = match op {
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Le => BinOp::Ge,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::Ge => BinOp::Le,
                    BinOp::Eq => BinOp::Eq,
                    BinOp::Ne => BinOp::Ne,
                    _ => return None,
                };
                (flipped, const_float(left)?)
            } else {
                return None;
            };
            match norm_op {
                BinOp::Ge => Some(lo >= c),
                BinOp::Gt => Some(lo > c),
                BinOp::Le => Some(hi <= c),
                BinOp::Lt => Some(hi < c),
                BinOp::Eq => Some(lo == c && hi == c),
                BinOp::Ne => Some(hi < c || lo > c),
                _ => None,
            }
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite")
                && args.len() == 1
                && is_self(&args[0].value) =>
        {
            Some(true)
        }
        _ => None,
    }
}

fn is_reserved_verifier_local(name: &str) -> bool {
    matches!(name, "result" | "self") || name.contains("__")
}

fn collect_all_idents_pattern(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            out.insert(s.clone());
        }
        Pattern::Variant { binding: Some(b), .. } => {
            out.insert(b.clone());
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_all_idents_pattern(p, out);
            }
        }
        _ => {}
    }
}

fn collect_all_idents_block(blk: &Block, out: &mut BTreeSet<String>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                out.insert(name.clone());
                collect_all_idents_expr(value, out);
            }
            Stmt::LetTuple { names, value, .. } => {
                for n in names {
                    out.insert(n.clone());
                }
                collect_all_idents_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_all_idents_expr(target, out);
                collect_all_idents_expr(value, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => {
                collect_all_idents_expr(e, out);
            }
            Stmt::Mutate { target, body, .. } => {
                out.insert(target.clone());
                collect_all_idents_block(body, out);
            }
            Stmt::While {
                cond,
                invariants,
                decreases,
                body,
                ..
            } => {
                collect_all_idents_expr(cond, out);
                for inv in invariants {
                    collect_all_idents_expr(inv, out);
                }
                if let Some(dec) = decreases {
                    collect_all_idents_expr(dec, out);
                }
                collect_all_idents_block(body, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                match binding {
                    ForBinding::Ident(v) => {
                        out.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            out.insert(v.clone());
                        }
                    }
                }
                collect_all_idents_expr(iter, out);
                collect_all_idents_block(body, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_all_idents_block(body, out);
            }
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_all_idents_expr(tail, out);
    }
}

fn collect_all_idents_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            collect_all_idents_expr(left, out);
            collect_all_idents_expr(right, out);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            collect_all_idents_expr(inner, out);
        }
        ExprKind::Call { callee, args } => {
            collect_all_idents_expr(callee, out);
            for a in args {
                collect_all_idents_expr(&a.value, out);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            for p in params {
                out.insert(p.name.clone());
            }
            collect_all_idents_expr(body, out);
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, e) in fields {
                collect_all_idents_expr(e, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
            for e in es {
                collect_all_idents_expr(e, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_all_idents_expr(cond, out);
            collect_all_idents_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_all_idents_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_all_idents_expr(scrutinee, out);
            for a in arms {
                for p in &a.patterns {
                    collect_all_idents_pattern(p, out);
                }
                if let Some(g) = &a.guard {
                    collect_all_idents_expr(g, out);
                }
                collect_all_idents_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_all_idents_block(b, out);
        }
        ExprKind::ComptimeFor { binding, iter, body } => {
            out.insert(binding.clone());
            collect_all_idents_expr(iter, out);
            collect_all_idents_block(body, out);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            out.insert(var.clone());
            collect_all_idents_expr(lo, out);
            collect_all_idents_expr(hi, out);
            collect_all_idents_expr(body, out);
        }
        _ => {}
    }
}

fn premise_mentions_target(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    target: &str,
) -> bool {
    let mut pvars = BTreeSet::new();
    collect_expr_var_refs(expr, subst, &mut pvars);
    pvars.iter().any(|k| crate::l0::key_matches_var(k, target))
}

fn insert_var_and_root(v: &str, out: &mut BTreeSet<String>) {
    out.insert(v.to_string());
    if let Some((root, _)) = v.split_once('.') {
        out.insert(root.to_string());
    }
    for pfx in ["__len__", "__arr__", "__set__"] {
        if let Some(rest) = v.strip_prefix(pfx) {
            out.insert(rest.to_string());
            if let Some((root, _)) = rest.split_once("__") {
                if !root.is_empty() {
                    out.insert(root.to_string());
                }
            }
        }
    }
}

fn collect_expr_var_refs_block(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    out: &mut BTreeSet<String>,
) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_expr_var_refs(value, subst, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_expr_var_refs(target, subst, out);
                collect_expr_var_refs(value, subst, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => {
                collect_expr_var_refs(e, subst, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_var_refs(cond, subst, out);
                collect_expr_var_refs_block(body, subst, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_expr_var_refs(iter, subst, out);
                collect_expr_var_refs_block(body, subst, out);
            }
            Stmt::Mutate { target, body, .. } => {
                insert_var_and_root(target, out);
                collect_expr_var_refs_block(body, subst, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_expr_var_refs_block(body, subst, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_expr_var_refs(t, subst, out);
    }
}

fn collect_expr_var_refs(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if let Some(rep) = subst.get(s) {
                insert_var_and_root(rep, out);
            } else {
                insert_var_and_root(s, out);
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(b) = &target.kind {
                let base = subst.get(b).map(|s| s.as_str()).unwrap_or(b.as_str());
                insert_var_and_root(&format!("{}.{}", base, field), out);
                insert_var_and_root(base, out);
            } else {
                collect_expr_var_refs(target, subst, out);
            }
        }
        ExprKind::Old(inner) => {
            if let Some(p) = expr_simple_path(inner) {
                out.insert(format!("old__{}", p.replace('.', "__")));
            }
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            collect_expr_var_refs(inner, subst, out);
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        } => {
            collect_expr_var_refs(left, subst, out);
            collect_expr_var_refs(right, subst, out);
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, fexpr) in fields {
                collect_expr_var_refs(fexpr, subst, out);
            }
        }
        ExprKind::Tuple(elems) | ExprKind::List(elems) | ExprKind::MacroCall { args: elems, .. } => {
            for e in elems {
                collect_expr_var_refs(e, subst, out);
            }
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len") && args.len() == 1 {
                if let Some(lp) = expr_simple_path(&args[0].value) {
                    out.insert(format!("__len__{}", lp.replace('.', "__")));
                }
            } else if !matches!(&callee.kind, ExprKind::Ident(_)) {
                collect_expr_var_refs(callee, subst, out);
            }
            for a in args {
                collect_expr_var_refs(&a.value, subst, out);
            }
        }
        ExprKind::Index { target, index } => {
            if let Some(lp) = expr_simple_path(target) {
                let ak = if lp.starts_with("__arr__") {
                    lp
                } else {
                    format!("__arr__{}", lp.replace('.', "__"))
                };
                out.insert(ak);
            }
            collect_expr_var_refs(target, subst, out);
            collect_expr_var_refs(index, subst, out);
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        }
        | ExprKind::ComptimeIf {
            cond,
            then_block,
            else_branch,
        } => {
            collect_expr_var_refs(cond, subst, out);
            collect_expr_var_refs_block(then_block, subst, out);
            if let Some(eb) = else_branch {
                collect_expr_var_refs(eb, subst, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_var_refs(scrutinee, subst, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_expr_var_refs(g, subst, out);
                }
                collect_expr_var_refs(&a.body, subst, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_expr_var_refs_block(b, subst, out);
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            collect_expr_var_refs(iter, subst, out);
            collect_expr_var_refs_block(body, subst, out);
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            collect_expr_var_refs(lo, subst, out);
            collect_expr_var_refs(hi, subst, out);
            collect_expr_var_refs(body, subst, out);
        }
        ExprKind::Lambda { body, .. } => {
            collect_expr_var_refs(body, subst, out);
        }
        _ => {}
    }
}

fn is_untyped_int_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_) => true,
        ExprKind::Unary {
            op: UnOp::Neg | UnOp::BitNot,
            expr: inner,
        } => is_untyped_int_expr(inner),
        ExprKind::Binary { op, left, right }
            if matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
            ) =>
        {
            is_untyped_int_expr(left) && is_untyped_int_expr(right)
        }
        _ => false,
    }
}

fn is_untyped_float_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Float(_) => true,
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => is_untyped_float_expr(inner),
        _ => false,
    }
}

fn strip_pkg_prefix(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("__p") {
        if let Some(idx) = rest.find("__") {
            if idx > 0 && rest[..idx].bytes().all(|b| b.is_ascii_digit()) {
                return &rest[idx + 2..];
            }
        }
    }
    name
}

fn root_assign_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, .. }
        | ExprKind::Index { target, .. }
        | ExprKind::TupleIndex { target, .. } => root_assign_ident(target),
        _ => None,
    }
}

fn collect_mutated_captured_idents_expr(
    expr: &Expr,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Binary { left, right, .. } => {
            collect_mutated_captured_idents_expr(left, bound, out);
            collect_mutated_captured_idents_expr(right, bound, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => collect_mutated_captured_idents_expr(e, bound, out),
        ExprKind::Call { callee, args } => {
            collect_mutated_captured_idents_expr(callee, bound, out);
            for a in args {
                collect_mutated_captured_idents_expr(&a.value, bound, out);
            }
        }
        ExprKind::Index { target, index } => {
            collect_mutated_captured_idents_expr(target, bound, out);
            collect_mutated_captured_idents_expr(index, bound, out);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_mutated_captured_idents_expr(e, bound, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_mutated_captured_idents_expr(v, bound, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_mutated_captured_idents_expr(cond, bound, out);
            collect_mutated_captured_idents_block(then_block, bound, out);
            if let Some(eb) = else_branch {
                collect_mutated_captured_idents_expr(eb, bound, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            collect_mutated_captured_idents_block(b, bound, out);
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_mutated_captured_idents_expr(scrutinee, bound, out);
            for arm in arms {
                let mut arm_bound = bound.clone();
                for p in &arm.patterns {
                    collect_pattern_bindings(p, &mut arm_bound);
                }
                if let Some(g) = &arm.guard {
                    collect_mutated_captured_idents_expr(g, &mut arm_bound, out);
                }
                collect_mutated_captured_idents_expr(&arm.body, &mut arm_bound, out);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            let mut inner_bound = bound.clone();
            for p in params {
                inner_bound.insert(p.name.clone());
            }
            collect_mutated_captured_idents_expr(body, &mut inner_bound, out);
        }
        _ => {}
    }
}

fn collect_mutated_captured_idents_block(
    blk: &Block,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let saved = bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_mutated_captured_idents_expr(value, bound, out);
                bound.insert(name.clone());
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_mutated_captured_idents_expr(value, bound, out);
                for n in names {
                    bound.insert(n.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                if let Some(root) = root_assign_ident(target) {
                    if !bound.contains(&root) {
                        out.insert(root);
                    }
                }
                collect_mutated_captured_idents_expr(target, bound, out);
                collect_mutated_captured_idents_expr(value, bound, out);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Assert { cond: expr, .. }
            | Stmt::Return { value: Some(expr), .. } => {
                collect_mutated_captured_idents_expr(expr, bound, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_mutated_captured_idents_expr(cond, bound, out);
                collect_mutated_captured_idents_block(body, bound, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_mutated_captured_idents_expr(iter, bound, out);
                let mut fb = bound.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        fb.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            fb.insert(v.clone());
                        }
                    }
                }
                collect_mutated_captured_idents_block(body, &mut fb, out);
            }
            Stmt::Defer { body, .. } | Stmt::Mutate { body, .. } | Stmt::Ghost { body, .. } => {
                collect_mutated_captured_idents_block(body, bound, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_mutated_captured_idents_expr(t, bound, out);
    }
    *bound = saved;
}

fn collect_captured_idents_expr(
    expr: &Expr,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if !bound.contains(s) {
                out.insert(s.clone());
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_captured_idents_expr(left, bound, out);
            collect_captured_idents_expr(right, bound, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => collect_captured_idents_expr(e, bound, out),
        ExprKind::Call { callee, args } => {
            collect_captured_idents_expr(callee, bound, out);
            for a in args {
                collect_captured_idents_expr(&a.value, bound, out);
            }
        }
        ExprKind::Index { target, index } => {
            collect_captured_idents_expr(target, bound, out);
            collect_captured_idents_expr(index, bound, out);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_captured_idents_expr(e, bound, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_captured_idents_expr(v, bound, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_captured_idents_expr(cond, bound, out);
            collect_captured_idents_block(then_block, bound, out);
            if let Some(eb) = else_branch {
                collect_captured_idents_expr(eb, bound, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_captured_idents_block(b, bound, out),
        ExprKind::Match { scrutinee, arms } => {
            collect_captured_idents_expr(scrutinee, bound, out);
            for arm in arms {
                let mut arm_bound = bound.clone();
                for p in &arm.patterns {
                    collect_pattern_bindings(p, &mut arm_bound);
                }
                if let Some(g) = &arm.guard {
                    collect_captured_idents_expr(g, &mut arm_bound, out);
                }
                collect_captured_idents_expr(&arm.body, &mut arm_bound, out);
            }
        }
        _ => {}
    }
}

fn collect_captured_idents_block(
    blk: &Block,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let saved = bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_captured_idents_expr(value, bound, out);
                bound.insert(name.clone());
            }
            Stmt::Assign { target, value, .. } => {
                collect_captured_idents_expr(target, bound, out);
                collect_captured_idents_expr(value, bound, out);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Assert { cond: expr, .. }
            | Stmt::Return { value: Some(expr), .. } => {
                collect_captured_idents_expr(expr, bound, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_captured_idents_expr(cond, bound, out);
                collect_captured_idents_block(body, bound, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_captured_idents_expr(iter, bound, out);
                collect_captured_idents_block(body, bound, out);
            }
            Stmt::Defer { body, .. } | Stmt::Mutate { body, .. } | Stmt::Ghost { body, .. } => {
                collect_captured_idents_block(body, bound, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_captured_idents_expr(t, bound, out);
    }
    *bound = saved;
}

fn inline_int_consts_in_block(
    blk: &mut Block,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    bound: &BTreeSet<String>,
) {
    let mut local_bound = bound.clone();
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                inline_int_consts_in_expr(value, consts, &local_bound);
                if name != "_" {
                    local_bound.insert(name.clone());
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                inline_int_consts_in_expr(value, consts, &local_bound);
                for n in names {
                    if n != "_" {
                        local_bound.insert(n.clone());
                    }
                }
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Expr { expr: e, .. }
            | Stmt::Assert { cond: e, .. } => {
                inline_int_consts_in_expr(e, consts, &local_bound);
            }
            Stmt::Assign { value, .. } => {
                inline_int_consts_in_expr(value, consts, &local_bound);
            }
            Stmt::While {
                cond,
                invariants,
                decreases,
                body,
                ..
            } => {
                inline_int_consts_in_expr(cond, consts, &local_bound);
                for inv in invariants {
                    inline_int_consts_in_expr(inv, consts, &local_bound);
                }
                if let Some(dec) = decreases {
                    inline_int_consts_in_expr(dec, consts, &local_bound);
                }
                inline_int_consts_in_block(body, consts, &local_bound);
            }
            Stmt::For { binding, iter, body, .. } => {
                inline_int_consts_in_expr(iter, consts, &local_bound);
                let mut loop_bound = local_bound.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        if v != "_" {
                            loop_bound.insert(v.clone());
                        }
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            if v != "_" {
                                loop_bound.insert(v.clone());
                            }
                        }
                    }
                }
                inline_int_consts_in_block(body, consts, &loop_bound);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        inline_int_consts_in_expr(t, consts, &local_bound);
    }
}

fn inline_int_consts_in_expr(
    expr: &mut Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    bound: &BTreeSet<String>,
) {
    if let ExprKind::Ident(name) = &expr.kind {
        if !bound.contains(name) {
            if let Some((_, Some(iv), _)) = consts.get(name) {
                expr.kind = ExprKind::Int(*iv);
                return;
            }
        }
    }
    match &mut expr.kind {
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            inline_int_consts_in_expr(left, consts, bound);
            inline_int_consts_in_expr(right, consts, bound);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => inline_int_consts_in_expr(e, consts, bound),
        ExprKind::Call { args, .. } => {
            for a in args {
                inline_int_consts_in_expr(&mut a.value, consts, bound);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            inline_int_consts_in_expr(cond, consts, bound);
            inline_int_consts_in_block(then_block, consts, bound);
            if let Some(eb) = else_branch {
                inline_int_consts_in_expr(eb, consts, bound);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            inline_int_consts_in_expr(scrutinee, consts, bound);
            for a in arms {
                let mut arm_bound = bound.clone();
                for p in &a.patterns {
                    collect_pattern_bindings(p, &mut arm_bound);
                }
                if let Some(g) = &mut a.guard {
                    inline_int_consts_in_expr(g, consts, &arm_bound);
                }
                inline_int_consts_in_expr(&mut a.body, consts, &arm_bound);
            }
        }
        ExprKind::Block(b) => inline_int_consts_in_block(b, consts, bound),
        ExprKind::Lambda { params, body, .. } => {
            let mut lam_bound = bound.clone();
            for p in params {
                if p.name != "_" {
                    lam_bound.insert(p.name.clone());
                }
            }
            inline_int_consts_in_expr(body, consts, &lam_bound);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            inline_int_consts_in_expr(lo, consts, bound);
            inline_int_consts_in_expr(hi, consts, bound);
            let mut q_bound = bound.clone();
            q_bound.insert(var.clone());
            inline_int_consts_in_expr(body, consts, &q_bound);
        }
        _ => {}
    }
}

fn expr_simple_path(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let base = expr_simple_path(target)?;
            Some(format!("{}.{}", base, field))
        }
        _ => None,
    }
}

fn expr_mentions_self_field(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Field { target, .. } => {
            matches!(&target.kind, ExprKind::Ident(s) if s == "self") || expr_mentions_self_field(target)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_self_field(left) || expr_mentions_self_field(right)
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::Cast { expr: inner, .. } => {
            expr_mentions_self_field(inner)
        }
        ExprKind::Call { callee, args } => {
            expr_mentions_self_field(callee) || args.iter().any(|a| expr_mentions_self_field(&a.value))
        }
        ExprKind::Index { target, index } => {
            expr_mentions_self_field(target) || expr_mentions_self_field(index)
        }
        _ => false,
    }
}

fn substitute_self_fields_from_lit(expr: &Expr, fields: &[(String, Expr)]) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Field { target, field } => {
            if matches!(&target.kind, ExprKind::Ident(s) if s == "self") {
                if let Some((_, fval)) = fields.iter().find(|(k, _)| k == field) {
                    return fval.clone();
                }
            }
            ExprKind::Field {
                target: Box::new(substitute_self_fields_from_lit(target, fields)),
                field: field.clone(),
            }
        }
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(substitute_self_fields_from_lit(left, fields)),
            right: Box::new(substitute_self_fields_from_lit(right, fields)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_self_fields_from_lit(inner, fields)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(substitute_self_fields_from_lit(callee, fields)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: substitute_self_fields_from_lit(&a.value, fields),
                })
                .collect(),
        },
        _ => expr.kind.clone(),
    };
    Expr { kind, span: expr.span }
}

impl CheckerCtx {
    /// Soundly synthesizes canonical counting loop invariants (`0 <= i`, `i <= bound`)
    /// for loops like `var i = 0; while i < bound { ...; i += 1 }` when `i` is only incremented
    /// once per iteration by `+ 1` and never mutated via `inout`.
    fn synthesize_canonical_loop_invariants(
        &self,
        cond: &Expr,
        body: &Block,
        mutated: &BTreeSet<String>,
        pre_env: &L0Env,
    ) -> Vec<Expr> {
        let mut out = Vec::new();
        let mut pairs: Vec<(String, Expr, Span)> = Vec::new();
        collect_lt_loop_bounds(cond, &mut pairs);
        for (iv, bound_expr, sp) in pairs {
            if !mutated.contains(&iv) {
                continue;
            }
            if mutated.iter().any(|m| expr_mentions_ident(&bound_expr, m)) {
                continue;
            }
            let Some((inc_count, max_step)) = self.analyze_loop_counter_updates(body, &iv) else {
                continue;
            };
            if inc_count == 0 {
                continue;
            }
            let iv_expr = Expr {
                kind: ExprKind::Ident(iv.clone()),
                span: sp,
            };
            let init_abs = pre_env.eval_abs_int(&iv_expr, None);
            if init_abs.interval.min >= 0 && inc_count == 1 && max_step == 1 {
                out.push(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Ge,
                        left: Box::new(iv_expr.clone()),
                        right: Box::new(Expr {
                            kind: ExprKind::Int(0),
                            span: sp,
                        }),
                    },
                    span: sp,
                });
                let le_bound = Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Le,
                        left: Box::new(iv_expr.clone()),
                        right: Box::new(bound_expr),
                    },
                    span: sp,
                };
                if pre_env.check_predicate(&le_bound, None) == L0Result::Proved {
                    out.push(le_bound);
                }
                // H3 Auto-Invariant Synthesis for Accumulators:
                // For `var sum = s0; while i < bound { sum = sum + xs[i]; i += 1 }` where `xs` has
                // refined element bounds `[lo, hi]` (e.g. `List[Percentage]` -> `[0, 100]`), soundly
                // synthesize `s0 + lo * i <= sum` and `sum <= s0 + hi * i`!
                self.synthesize_accumulator_invariants(body, &iv, mutated, pre_env, sp, &mut out);
            }
        }
        // Masked ring-buffer / hash-probe loop invariant synthesis:
        // If every mutation of `v` inside `body` has the form `v = _ & mask` (with `mask`
        // unmodified in `body` and `mask >= 0` on entry) and `0 <= v <= mask` already holds on
        // entry, then `0 <= v && v <= mask` is a sound inductive loop invariant!
        for v in mutated {
            let mut found_mask: Option<Option<String>> = None;
            collect_masked_loop_var_updates(body, v, &mut found_mask);
            let Some(Some(mask_var)) = found_mask else {
                continue;
            };
            if mutated.contains(&mask_var) || mask_var == *v {
                continue;
            }
            let sp = cond.span;
            let v_expr = Expr {
                kind: ExprKind::Ident(v.clone()),
                span: sp,
            };
            let m_expr = Expr {
                kind: ExprKind::Ident(mask_var.clone()),
                span: sp,
            };
            let m_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(m_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span: sp }),
                },
                span: sp,
            };
            let v_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(v_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span: sp }),
                },
                span: sp,
            };
            let v_le_m = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(v_expr),
                    right: Box::new(m_expr),
                },
                span: sp,
            };
            if pre_env.check_predicate(&m_ge0, None) == L0Result::Proved
                && pre_env.check_predicate(&v_ge0, None) == L0Result::Proved
                && pre_env.check_predicate(&v_le_m, None) == L0Result::Proved
            {
                out.push(v_ge0);
                out.push(v_le_m);
            }
        }
        out
    }

    /// For `v = a & m` (or `m & a`) where `m >= 0` is provable in L0, soundly records
    /// `0 <= v && v <= m` in both `L0Env` and linear `smt_premises`.
    fn record_bitand_mask_bounds(
        &self,
        var_name: &str,
        rhs: &Expr,
        span: Span,
        env: &mut L0Env,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        let ExprKind::Binary {
            op: BinOp::BitAnd,
            left,
            right,
        } = &rhs.kind
        else {
            return;
        };
        let mut try_mask = |mask_expr: &Expr| -> bool {
            let m_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(mask_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span }),
                },
                span,
            };
            let m_nonneg = env.eval_abs_int(mask_expr, None).interval.min >= 0
                || env.check_predicate(&m_ge0, None) == L0Result::Proved;
            if !m_nonneg {
                return false;
            }
            let v_expr = Expr {
                kind: ExprKind::Ident(var_name.to_string()),
                span,
            };
            let v_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(v_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span }),
                },
                span,
            };
            let v_le_m = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(v_expr),
                    right: Box::new(mask_expr.clone()),
                },
                span,
            };
            env.assume_expr(&v_ge0, None);
            env.assume_expr(&v_le_m, None);
            smt_premises.push((v_ge0, BTreeMap::new()));
            if self.expr_smt_encodable(mask_expr) {
                smt_premises.push((v_le_m, BTreeMap::new()));
            }
            true
        };
        if !try_mask(right) {
            let _ = try_mask(left);
        }
    }

    fn synthesize_accumulator_invariants(
        &self,
        body: &Block,
        iv: &str,
        mutated: &BTreeSet<String>,
        pre_env: &L0Env,
        sp: Span,
        out: &mut Vec<Expr>,
    ) {
        let mut updates: BTreeMap<String, Vec<Expr>> = BTreeMap::new();
        for s in &body.stmts {
            if let Stmt::Assign { target, op, value, .. } = s {
                if let ExprKind::Ident(v) = &target.kind {
                    if v == iv {
                        continue;
                    }
                    let delta = match op {
                        AssignOp::AddSet => Some(value.clone()),
                        AssignOp::Set => match &value.kind {
                            ExprKind::Binary { op: BinOp::Add, left, right } => {
                                if matches!(&left.kind, ExprKind::Ident(a) if a == v) {
                                    Some((**right).clone())
                                } else if matches!(&right.kind, ExprKind::Ident(a) if a == v) {
                                    Some((**left).clone())
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(d) = delta {
                        updates.entry(v.clone()).or_default().push(d);
                    } else {
                        // Non-additive mutation disqualifies `v` as a simple accumulator
                        updates.insert(v.clone(), vec![]);
                    }
                }
            }
        }
        for (acc, deltas) in updates {
            if deltas.len() != 1 {
                continue;
            }
            // Ensure `acc` is not mutated elsewhere inside nested blocks/if/while
            if self.count_var_assignments_in_block(body, &acc) != 1 {
                continue;
            }
            let init_abs = pre_env.get_int(&acc);
            if init_abs.interval.min != init_abs.interval.max {
                continue;
            }
            let Ok(s0) = i64::try_from(init_abs.interval.min) else { continue };
            let delta = &deltas[0];
            // Determine sound per-iteration bounds `[lo, hi]` for `delta`
            let bounds: Option<(i64, i64)> = if let ExprKind::Index { target, index } = &delta.kind {
                if let ExprKind::Ident(arr) = &target.kind {
                    if !mutated.contains(arr) && matches!(&index.kind, ExprKind::Ident(idx) if idx == iv) {
                        pre_env.elem_ints.get(arr).and_then(|eabs| {
                            let lo = i64::try_from(eabs.interval.min).ok()?;
                            let hi = i64::try_from(eabs.interval.max).ok()?;
                            if lo > i64::MIN / 2 && hi < i64::MAX / 2 { Some((lo, hi)) } else { None }
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if !mutated.iter().any(|m| expr_mentions_ident(delta, m)) {
                let dabs = pre_env.eval_abs_int(delta, None);
                let lo = i64::try_from(dabs.interval.min).ok();
                let hi = i64::try_from(dabs.interval.max).ok();
                match (lo, hi) {
                    (Some(l), Some(h)) if l > i64::MIN / 2 && h < i64::MAX / 2 => Some((l, h)),
                    _ => None,
                }
            } else {
                None
            };
            let Some((lo, hi)) = bounds else { continue };
            let acc_e = Expr { kind: ExprKind::Ident(acc.clone()), span: sp };
            let iv_e = Expr { kind: ExprKind::Ident(iv.to_string()), span: sp };
            let make_lin = |base: i64, coeff: i64| -> Expr {
                let mul = if coeff == 0 {
                    Expr { kind: ExprKind::Int(0), span: sp }
                } else if coeff == 1 {
                    iv_e.clone()
                } else {
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Mul,
                            left: Box::new(Expr { kind: ExprKind::Int(coeff), span: sp }),
                            right: Box::new(iv_e.clone()),
                        },
                        span: sp,
                    }
                };
                if base == 0 {
                    mul
                } else if coeff == 0 {
                    Expr { kind: ExprKind::Int(base), span: sp }
                } else {
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(Expr { kind: ExprKind::Int(base), span: sp }),
                            right: Box::new(mul),
                        },
                        span: sp,
                    }
                }
            };
            out.push(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(make_lin(s0, lo)),
                    right: Box::new(acc_e.clone()),
                },
                span: sp,
            });
            out.push(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(acc_e),
                    right: Box::new(make_lin(s0, hi)),
                },
                span: sp,
            });
        }
    }

    fn count_var_assignments_in_block(&self, blk: &Block, var: &str) -> usize {
        let mut n = 0;
        for s in &blk.stmts {
            match s {
                Stmt::Assign { target, .. } => {
                    if matches!(&target.kind, ExprKind::Ident(v) if v == var) {
                        n += 1;
                    }
                }
                Stmt::While { body, .. } | Stmt::For { body, .. } | Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } => {
                    n += self.count_var_assignments_in_block(body, var);
                }
                Stmt::Expr { expr, .. } => {
                    if let ExprKind::If { then_block, else_branch, .. } = &expr.kind {
                        n += self.count_var_assignments_in_block(then_block, var);
                        if let Some(eb) = else_branch {
                            if let ExprKind::Block(b) = &eb.kind {
                                n += self.count_var_assignments_in_block(b, var);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        n
    }

    fn analyze_loop_counter_updates(&self, blk: &Block, iv: &str) -> Option<(usize, i64)> {
        let mut count = 0usize;
        let mut max_step = 0i64;
        for s in &blk.stmts {
            match s {
                Stmt::Assign { target, op, value, .. } => {
                    if let ExprKind::Ident(v) = &target.kind {
                        if v == iv {
                            let step = match op {
                                AssignOp::AddSet => match &value.kind {
                                    ExprKind::Int(k) if *k >= 1 => Some(*k),
                                    _ => None,
                                },
                                AssignOp::Set => match &value.kind {
                                    ExprKind::Binary {
                                        op: BinOp::Add,
                                        left,
                                        right,
                                    } => match (&left.kind, &right.kind) {
                                        (ExprKind::Ident(a), ExprKind::Int(k))
                                            if a == iv && *k >= 1 =>
                                        {
                                            Some(*k)
                                        }
                                        (ExprKind::Int(k), ExprKind::Ident(a))
                                            if a == iv && *k >= 1 =>
                                        {
                                            Some(*k)
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                },
                                _ => None,
                            }?;
                            count += 1;
                            max_step = max_step.max(step);
                        }
                    }
                    if self.expr_mutates_via_inout(value, iv) {
                        return None;
                    }
                }
                Stmt::Mutate { target, body, .. } => {
                    if target == iv {
                        return None;
                    }
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::Let { value, .. }
                | Stmt::LetTuple { value, .. }
                | Stmt::Expr { expr: value, .. }
                | Stmt::Assert { cond: value, .. }
                | Stmt::Return { value: Some(value), .. } => {
                    let (c, m) = self.analyze_loop_counter_updates_expr(value, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::While { cond, body, .. } => {
                    if self.expr_mutates_via_inout(cond, iv) {
                        return None;
                    }
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::For { iter, body, .. } => {
                    if self.expr_mutates_via_inout(iter, iv) {
                        return None;
                    }
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::Defer { body, .. } => {
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                _ => {}
            }
        }
        if let Some(t) = &blk.tail {
            let (c, m) = self.analyze_loop_counter_updates_expr(t, iv)?;
            count += c;
            max_step = max_step.max(m);
        }
        Some((count, max_step))
    }

    fn analyze_loop_counter_updates_expr(&self, expr: &Expr, iv: &str) -> Option<(usize, i64)> {
        if self.expr_mutates_via_inout(expr, iv) {
            return None;
        }
        match &expr.kind {
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                let (ct, mt) = self.analyze_loop_counter_updates(then_block, iv)?;
                let (ce, me) = if let Some(eb) = else_branch {
                    self.analyze_loop_counter_updates_expr(eb, iv)?
                } else {
                    (0, 0)
                };
                // Sound upper bound: at most max(then, else) updates execute along any path.
                Some((ct.max(ce), mt.max(me)))
            }
            ExprKind::Match { arms, .. } => {
                let mut mc = 0usize;
                let mut ms = 0i64;
                for a in arms {
                    let (c, s) = self.analyze_loop_counter_updates_expr(&a.body, iv)?;
                    mc = mc.max(c);
                    ms = ms.max(s);
                }
                Some((mc, ms))
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => self.analyze_loop_counter_updates(b, iv),
            _ => Some((0, 0)),
        }
    }

    fn expr_mutates_via_inout(&self, expr: &Expr, iv: &str) -> bool {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fnm) = &callee.kind {
                    if let Some(fd) = self.all_fns.get(fnm) {
                        for (i, a) in args.iter().enumerate() {
                            if fd.params.get(i).is_some_and(|p| p.is_inout)
                                && matches!(&a.value.kind, ExprKind::Ident(v) if v == iv)
                            {
                                return true;
                            }
                        }
                    }
                }
                self.expr_mutates_via_inout(callee, iv)
                    || args.iter().any(|a| self.expr_mutates_via_inout(&a.value, iv))
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr_mutates_via_inout(left, iv) || self.expr_mutates_via_inout(right, iv)
            }
            ExprKind::Unary { expr: e, .. }
            | ExprKind::Try(e)
            | ExprKind::Await(e)
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::TryCast { expr: e, .. }
            | ExprKind::Field { target: e, .. }
            | ExprKind::TupleIndex { target: e, .. } => self.expr_mutates_via_inout(e, iv),
            ExprKind::Index { target, index } => {
                self.expr_mutates_via_inout(target, iv) || self.expr_mutates_via_inout(index, iv)
            }
            ExprKind::List(es) | ExprKind::Tuple(es) => {
                es.iter().any(|e| self.expr_mutates_via_inout(e, iv))
            }
            ExprKind::RecordLit { fields, .. } => {
                fields.iter().any(|(_, e)| self.expr_mutates_via_inout(e, iv))
            }
            _ => false,
        }
    }
}

fn collect_lt_loop_bounds(expr: &Expr, out: &mut Vec<(String, Expr, Span)>) {
    match &expr.kind {
        ExprKind::Binary {
            op: BinOp::And,
            left,
            right,
        } => {
            collect_lt_loop_bounds(left, out);
            collect_lt_loop_bounds(right, out);
        }
        ExprKind::Binary {
            op: BinOp::Lt,
            left,
            right,
        } => {
            if let ExprKind::Ident(iv) = &left.kind {
                out.push((iv.clone(), (**right).clone(), expr.span));
            }
        }
        ExprKind::Binary {
            op: BinOp::Gt,
            left,
            right,
        } => {
            if let ExprKind::Ident(iv) = &right.kind {
                out.push((iv.clone(), (**left).clone(), expr.span));
            }
        }
        _ => {}
    }
}

/// Branch-sensitive L0 integer interval evaluator used by I4 interprocedural pure summary inference:
/// refines `if cond { t } else { e }` with branch-assumed environments so `clamp(x)` infers `[0, 100]`!
fn eval_abs_int_branch_sensitive(env: &L0Env, expr: &Expr) -> AbsInt {
    match &expr.kind {
        ExprKind::If {
            cond,
            then_block,
            else_branch: Some(eb),
        } => {
            if then_block.stmts.is_empty() {
                if let Some(then_e) = &then_block.tail {
                    let mut then_env = env.clone();
                    then_env.assume_expr(cond, None);
                    let t_abs = eval_abs_int_branch_sensitive(&then_env, then_e);

                    let mut else_env = env.clone();
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    else_env.assume_expr(&neg_cond, None);
                    let e_abs = eval_abs_int_branch_sensitive(&else_env, eb);
                    return t_abs.join(e_abs);
                }
            }
            env.eval_abs_int(expr, None)
        }
        ExprKind::Block(b) if b.stmts.is_empty() => {
            if let Some(t) = &b.tail {
                eval_abs_int_branch_sensitive(env, t)
            } else {
                AbsInt::top()
            }
        }
        _ => env.eval_abs_int(expr, None),
    }
}

/// Removes `is_finite(...)` conjuncts from a float predicate once finiteness is already proved in L0,
/// so Z3's `Real` theory (where all reals are finite) can cleanly prove inequalities like `self > 0.0`.
fn strip_is_finite_conjuncts(expr: &Expr) -> Option<Expr> {
    fn is_finite_call(e: &Expr) -> bool {
        matches!(
            &e.kind,
            ExprKind::Call { callee, args }
                if args.len() == 1
                    && matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite")
        )
    }
    match &expr.kind {
        _ if is_finite_call(expr) => Some(Expr { kind: ExprKind::Bool(true), span: expr.span }),
        ExprKind::Binary { op: BinOp::And, left, right } => {
            let l = strip_is_finite_conjuncts(left);
            let r = strip_is_finite_conjuncts(right);
            if is_finite_call(left) {
                return Some(r.unwrap_or_else(|| (**right).clone()));
            }
            if is_finite_call(right) {
                return Some(l.unwrap_or_else(|| (**left).clone()));
            }
            if l.is_some() || r.is_some() {
                Some(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::And,
                        left: Box::new(l.unwrap_or_else(|| (**left).clone())),
                        right: Box::new(r.unwrap_or_else(|| (**right).clone())),
                    },
                    span: expr.span,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Inspects all mutations of `var_name` inside `blk`.
/// Sets `*found = Some(Some(mask_ident))` iff every assignment to `var_name` in `blk` has the
/// form `var_name = _ & mask_ident` (or `mask_ident & _`) with the same `mask_ident` and
/// `var_name` is never mutated via any other assignment or call.
fn collect_masked_loop_var_updates(blk: &Block, var_name: &str, found: &mut Option<Option<String>>) {
    fn invalidate(found: &mut Option<Option<String>>) {
        *found = Some(None);
    }
    fn record_mask(found: &mut Option<Option<String>>, mask: String) {
        match found {
            None => *found = Some(Some(mask)),
            Some(Some(prev)) if *prev == mask => {}
            _ => *found = Some(None),
        }
    }
    fn visit_expr(e: &Expr, var_name: &str, found: &mut Option<Option<String>>) {
        if matches!(found, Some(None)) {
            return;
        }
        match &e.kind {
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                visit_expr(cond, var_name, found);
                collect_masked_loop_var_updates(then_block, var_name, found);
                if let Some(eb) = else_branch {
                    visit_expr(eb, var_name, found);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                visit_expr(scrutinee, var_name, found);
                for a in arms {
                    if let Some(g) = &a.guard {
                        visit_expr(g, var_name, found);
                    }
                    visit_expr(&a.body, var_name, found);
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                collect_masked_loop_var_updates(b, var_name, found);
            }
            ExprKind::Call { callee, args } => {
                visit_expr(callee, var_name, found);
                for a in args {
                    if matches!(&a.value.kind, ExprKind::Ident(s) if s == var_name) {
                        invalidate(found);
                        return;
                    }
                    visit_expr(&a.value, var_name, found);
                }
            }
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index {
                target: left,
                index: right,
            } => {
                visit_expr(left, var_name, found);
                visit_expr(right, var_name, found);
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. }
            | ExprKind::Cast { expr: inner, .. } => visit_expr(inner, var_name, found),
            ExprKind::List(es) | ExprKind::Tuple(es) => {
                for x in es {
                    visit_expr(x, var_name, found);
                }
            }
            ExprKind::RecordLit { fields, .. } => {
                for (_, x) in fields {
                    visit_expr(x, var_name, found);
                }
            }
            _ => {}
        }
    }
    for s in &blk.stmts {
        if matches!(found, Some(None)) {
            return;
        }
        match s {
            Stmt::Let { name, value, .. } => {
                visit_expr(value, var_name, found);
                if name == var_name {
                    invalidate(found);
                    return;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                visit_expr(value, var_name, found);
                if names.iter().any(|n| n == var_name) {
                    invalidate(found);
                    return;
                }
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                visit_expr(value, var_name, found);
                if matches!(&target.kind, ExprKind::Ident(s) if s == var_name) {
                    if *op == AssignOp::Set {
                        if let ExprKind::Binary {
                            op: BinOp::BitAnd,
                            left,
                            right,
                        } = &value.kind
                        {
                            if let ExprKind::Ident(m) = &right.kind {
                                record_mask(found, m.clone());
                            } else if let ExprKind::Ident(m) = &left.kind {
                                record_mask(found, m.clone());
                            } else {
                                invalidate(found);
                            }
                        } else {
                            invalidate(found);
                        }
                    } else if *op == AssignOp::BitAndSet {
                        if let ExprKind::Ident(m) = &value.kind {
                            record_mask(found, m.clone());
                        } else {
                            invalidate(found);
                        }
                    } else {
                        invalidate(found);
                    }
                } else {
                    visit_expr(target, var_name, found);
                }
            }
            Stmt::While { cond, body, .. } => {
                visit_expr(cond, var_name, found);
                collect_masked_loop_var_updates(body, var_name, found);
            }
            Stmt::For { .. } => {
                invalidate(found);
                return;
            }
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_masked_loop_var_updates(body, var_name, found);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => visit_expr(e, var_name, found),
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        visit_expr(t, var_name, found);
    }
}

fn assign_target_root_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, .. }
        | ExprKind::TupleIndex { target, .. }
        | ExprKind::Index { target, .. } => assign_target_root_ident(target),
        _ => None,
    }
}

fn collect_assigned_idents_block(blk: &Block, local_bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    let mut bound = local_bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_assigned_idents_expr(value, &bound, out);
                bound.insert(name.clone());
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_assigned_idents_expr(value, &bound, out);
                for n in names {
                    bound.insert(n.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                if let Some(root) = assign_target_root_ident(target) {
                    if !bound.contains(&root) {
                        out.insert(root);
                    }
                }
                collect_assigned_idents_expr(target, &bound, out);
                collect_assigned_idents_expr(value, &bound, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_assigned_idents_expr(cond, &bound, out);
                collect_assigned_idents_block(body, &bound, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_assigned_idents_expr(iter, &bound, out);
                let mut fb = bound.clone();
                match binding {
                    ForBinding::Ident(v) => { fb.insert(v.clone()); }
                    ForBinding::Tuple(vs) => { for v in vs { fb.insert(v.clone()); } }
                }
                collect_assigned_idents_block(body, &fb, out);
            }
            Stmt::Mutate { target, body, .. } => {
                if !bound.contains(target) {
                    out.insert(target.clone());
                }
                collect_assigned_idents_block(body, &bound, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_assigned_idents_block(body, &bound, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_assigned_idents_expr(e, &bound, out),
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_assigned_idents_expr(t, &bound, out);
    }
}

fn collect_assigned_idents_expr(expr: &Expr, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_assigned_idents_block(b, bound, out);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_assigned_idents_expr(cond, bound, out);
            collect_assigned_idents_block(then_block, bound, out);
            if let Some(eb) = else_branch {
                collect_assigned_idents_expr(eb, bound, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_assigned_idents_expr(scrutinee, bound, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_assigned_idents_expr(g, bound, out);
                }
                collect_assigned_idents_expr(&a.body, bound, out);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            let mut lb = bound.clone();
            for p in params {
                lb.insert(p.name.clone());
            }
            collect_assigned_idents_expr(body, &lb, out);
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_assigned_idents_expr(left, bound, out);
            collect_assigned_idents_expr(right, bound, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::Old(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. } => collect_assigned_idents_expr(e, bound, out),
        ExprKind::Index { target, index } => {
            collect_assigned_idents_expr(target, bound, out);
            collect_assigned_idents_expr(index, bound, out);
        }
        ExprKind::Call { callee, args } => {
            collect_assigned_idents_expr(callee, bound, out);
            for a in args {
                collect_assigned_idents_expr(&a.value, bound, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_assigned_idents_expr(v, bound, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_assigned_idents_expr(e, bound, out);
            }
        }
        _ => {}
    }
}

fn collect_lambda_mutated_vars_block(blk: &Block, out: &mut BTreeSet<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_lambda_mutated_vars_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_lambda_mutated_vars_expr(target, out);
                collect_lambda_mutated_vars_expr(value, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_lambda_mutated_vars_expr(cond, out);
                collect_lambda_mutated_vars_block(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_lambda_mutated_vars_expr(iter, out);
                collect_lambda_mutated_vars_block(body, out);
            }
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_lambda_mutated_vars_block(body, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_lambda_mutated_vars_expr(e, out),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_lambda_mutated_vars_expr(t, out);
    }
}

fn collect_lambda_mutated_vars_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Lambda { params, body, .. } => {
            let bound: BTreeSet<String> = params.iter().map(|p| p.name.clone()).collect();
            collect_assigned_idents_expr(body, &bound, out);
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_lambda_mutated_vars_block(b, out);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_lambda_mutated_vars_expr(cond, out);
            collect_lambda_mutated_vars_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_lambda_mutated_vars_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_lambda_mutated_vars_expr(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_lambda_mutated_vars_expr(g, out);
                }
                collect_lambda_mutated_vars_expr(&a.body, out);
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_lambda_mutated_vars_expr(left, out);
            collect_lambda_mutated_vars_expr(right, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::Old(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. } => collect_lambda_mutated_vars_expr(e, out),
        ExprKind::Index { target, index } => {
            collect_lambda_mutated_vars_expr(target, out);
            collect_lambda_mutated_vars_expr(index, out);
        }
        ExprKind::Call { callee, args } => {
            collect_lambda_mutated_vars_expr(callee, out);
            for a in args {
                collect_lambda_mutated_vars_expr(&a.value, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_lambda_mutated_vars_expr(v, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_lambda_mutated_vars_expr(e, out);
            }
        }
        _ => {}
    }
}
