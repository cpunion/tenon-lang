mod contracts;
mod exprs;
mod fn_check;
mod helpers;
mod types;

use helpers::*;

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

pub use taut_prove::diag::{CastVerdict, Diagnostic, ProofRecord, ProofTier};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScopedVarTypes {
    pub file_id: u32,
    pub start: usize,
    pub end: usize,
    pub vars: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScopedBindingDef {
    pub file_id: u32,
    pub scope_start: usize,
    pub scope_end: usize,
    pub name: String,
    pub def_span: Span,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SemanticIndex {
    /// Keyed by `((file_id as u64) << 32) | (span.start as u32 as u64)` -> authoritative
    /// compiler-inferred display type for `let`/`var` bindings.
    #[serde(default)]
    pub local_types: BTreeMap<u64, String>,
    /// Lexically scoped variable/parameter type tables (`file_id`, `[start..=end]` byte range ->
    /// `name -> TypeDisplay`) emitted directly by the typechecker for authoritative LSP hover,
    /// go-to-definition, and `.` member completion.
    #[serde(default)]
    pub scopes: Vec<ScopedVarTypes>,
    /// Keyed by `((file_id as u64) << 32) | (expr.span.end as u32 as u64)` -> authoritative
    /// compiler-inferred display type for receiver expressions preceding `.` (enabling chained
    /// hover, go-to-definition, and `.` completion like `wrap(21).describe()` or `a.b().`).
    #[serde(default)]
    pub expr_end_types: BTreeMap<u64, String>,
    /// Lexically scoped local/parameter binding definition spans for scoped LSP go-to-definition,
    /// references, and rename.
    #[serde(default)]
    pub binding_defs: Vec<ScopedBindingDef>,
}

impl SemanticIndex {
    #[inline]
    pub fn span_key(file_id: u32, byte_start: usize) -> u64 {
        ((file_id as u64) << 32) | ((byte_start as u32) as u64)
    }

    pub fn insert_local(&mut self, span: Span, ty_display: String) {
        self.local_types
            .insert(Self::span_key(span.file_id, span.start), ty_display);
    }

    pub fn local_type(&self, file_id: u32, byte_start: usize) -> Option<&str> {
        self.local_types
            .get(&Self::span_key(file_id, byte_start))
            .map(|s| s.as_str())
    }

    /// Look up the authoritative compiler-inferred type of `name` at `(file_id, byte_offset)`,
    /// preferring the tightest enclosing lexical scope that binds `name`.
    pub fn lookup_var_type(&self, file_id: u32, byte_offset: usize, name: &str) -> Option<&str> {
        self.scopes
            .iter()
            .filter(|s| {
                s.file_id == file_id
                    && s.start <= byte_offset
                    && byte_offset <= s.end
                    && s.vars.contains_key(name)
            })
            .min_by_key(|s| s.end.saturating_sub(s.start))
            .and_then(|s| s.vars.get(name).map(|ty| ty.as_str()))
    }

    /// Look up the authoritative compiler-inferred type of a receiver expression ending at
    /// `(file_id, byte_end)` (typically immediately before a `.` token).
    pub fn lookup_expr_type_ending_at(&self, file_id: u32, byte_end: usize) -> Option<&str> {
        self.expr_end_types
            .get(&Self::span_key(file_id, byte_end))
            .map(|s| s.as_str())
    }

    /// Look up the tightest enclosing lexical binding definition for `name` at `(file_id, byte_offset)`.
    pub fn lookup_binding_def(
        &self,
        file_id: u32,
        byte_offset: usize,
        name: &str,
    ) -> Option<&ScopedBindingDef> {
        self.binding_defs
            .iter()
            .filter(|d| {
                d.file_id == file_id
                    && d.scope_start <= byte_offset
                    && byte_offset <= d.scope_end
                    && d.name == name
            })
            .min_by_key(|d| d.scope_end.saturating_sub(d.scope_start))
    }
}

pub(super) fn unshadow_semantic_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("__sh_") {
        if let Some((stem, suffix)) = rest.rsplit_once('_') {
            if !stem.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()) {
                return Some(stem.to_string());
            }
        }
        return None;
    }
    if name.is_empty() || name == "_" || name.starts_with("__") {
        return None;
    }
    Some(name.to_string())
}

pub(super) fn semantic_display_type(ty: &TypeExpr) -> Option<String> {
    let disp = ty.display_name();
    if disp.is_empty() || matches!(disp.as_str(), "Unknown" | "?" | "_") {
        None
    } else {
        Some(disp)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VerificationSummary {
    /// Total formal obligations recorded in `proofs` (`l0_fast_proofs + l1_smt_proofs`).
    pub total_proofs: usize,
    /// Obligations discharged instantaneously by L0 abstract interpretation (0 SMT calls).
    pub l0_fast_proofs: usize,
    /// Obligations discharged by L1 Z3 SMT solver.
    pub l1_smt_proofs: usize,
    /// Automatic safety facts proved on ordinary code with ZERO user annotations
    /// (`bounds_checks_elided + overflow_free_ops + nonzero_divs_proved + infallible_casts`).
    pub zero_annotation_proofs: usize,
    /// Explicit contract/type/invariant/protocol proof obligations discharged.
    pub contract_proofs: usize,
    /// `target[index]` reads & writes statically proved in bounds (`0 <= i < len(target)`).
    pub bounds_checks_elided: usize,
    /// Integer arithmetic ops (`+`, `-`, `*`, `+=`, `-=`, `*=`) statically proved overflow-free (`nsw`).
    pub overflow_free_ops: usize,
    /// Integer divisions/modulos statically proved NonZero denominator.
    pub nonzero_divs_proved: usize,
    /// Refinement casts statically proved infallible.
    pub infallible_casts: usize,
    /// Safety obligations independently audited in-process by the minimal-TCB `FarkasUnsat` kernel
    /// (array/list bounds, `nsw` overflow freedom, and NonZero division denominators).
    pub farkas_kernel_audited: usize,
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
    /// Authoritative compiler-resolved semantic index for LSP inlay hints, hover, and tooling.
    #[serde(default)]
    pub semantic: SemanticIndex,
    /// Structured verification metrics separating zero-annotation automatic proofs from explicit contracts.
    #[serde(default)]
    pub summary: VerificationSummary,
    /// Concrete `FarkasUnsat` / algebraic kernel witnesses captured when proof recording is active (`--emit-proofs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_witnesses: Vec<(String, taut_prove::proof_kernel::KernelRule)>,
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

    let l0_fast_proofs = ctx.proofs.iter().filter(|p| p.tier == ProofTier::L0Fast).count();
    let l1_smt_proofs = ctx.proofs.iter().filter(|p| p.tier == ProofTier::L1Smt).count();
    let bounds_checks_elided = ctx.proved_safe_indices.len();
    let overflow_free_ops = ctx.proved_no_overflow.len();
    let nonzero_divs_proved = ctx.proved_nonzero_divs.len();
    let infallible_casts_count = ctx.infallible_casts.len();
    let contract_proofs = ctx
        .proofs
        .iter()
        .filter(|p| {
            !p.obligation.contains("in bounds")
                && !p.obligation.contains("in-bounds")
                && !p.obligation.contains("division denominator")
        })
        .count();
    let summary = VerificationSummary {
        total_proofs: ctx.proofs.len(),
        l0_fast_proofs,
        l1_smt_proofs,
        zero_annotation_proofs: bounds_checks_elided
            + overflow_free_ops
            + nonzero_divs_proved
            + infallible_casts_count,
        contract_proofs,
        bounds_checks_elided,
        overflow_free_ops,
        nonzero_divs_proved,
        infallible_casts: infallible_casts_count,
        farkas_kernel_audited: ctx.farkas_kernel_audited,
    };

    CheckReport {
        ok: ctx.diagnostics.is_empty(),
        proofs: ctx.proofs,
        diagnostics: ctx.diagnostics,
        manifest,
        proved_safe_indices: ctx.proved_safe_indices,
        infallible_casts: ctx.infallible_casts,
        refine_cast_types,
        mir,
        semantic: SemanticIndex {
            local_types: ctx.semantic_local_types,
            scopes: ctx.semantic_scopes,
            expr_end_types: ctx.semantic_expr_end_types,
            binding_defs: ctx.semantic_binding_defs,
        },
        summary,
        kernel_witnesses: ctx.kernel_witnesses,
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
pub struct FrontendTypeOracle {
    ctx: CheckerCtx,
}

impl FrontendTypeOracle {
    pub fn new(program: &Program) -> Self {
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
    pub fn audit_static_diagnostics(&mut self, program: &Program) -> Vec<Diagnostic> {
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
    pub fn infer_expr_type(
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
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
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
    #[serde(default)]
    pub farkas_kernel_audited: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_witnesses: Vec<(String, taut_prove::proof_kernel::KernelRule)>,
    pub infallible_casts: BTreeSet<usize>,
    pub refine_cast_types: BTreeMap<usize, TypeExpr>,
    #[serde(default)]
    pub semantic_local_types: BTreeMap<u64, String>,
    #[serde(default)]
    pub semantic_scopes: Vec<ScopedVarTypes>,
    #[serde(default)]
    pub semantic_expr_end_types: BTreeMap<u64, String>,
    #[serde(default)]
    pub semantic_binding_defs: Vec<ScopedBindingDef>,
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
    cur_io_caps: Option<BTreeSet<String>>,
    active_phases: Vec<String>,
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
    farkas_kernel_audited: usize,
    record_kernel_witnesses: bool,
    kernel_witnesses: Vec<(String, taut_prove::proof_kernel::KernelRule)>,
    infallible_casts: BTreeSet<usize>,
    refine_cast_types: BTreeMap<usize, TypeExpr>,
    semantic_local_types: BTreeMap<u64, String>,
    semantic_scopes: Vec<ScopedVarTypes>,
    semantic_expr_end_types: BTreeMap<u64, String>,
    semantic_binding_defs: Vec<ScopedBindingDef>,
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
            cur_io_caps: None,
            active_phases: Vec::new(),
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
            farkas_kernel_audited: 0,
            record_kernel_witnesses: crate::smt::is_proof_recording(),
            kernel_witnesses: Vec::new(),
            infallible_casts: BTreeSet::new(),
            refine_cast_types: BTreeMap::new(),
            semantic_local_types: BTreeMap::new(),
            semantic_scopes: Vec::new(),
            semantic_expr_end_types: BTreeMap::new(),
            semantic_binding_defs: Vec::new(),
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
            cur_io_caps: None,
            active_phases: Vec::new(),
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
            farkas_kernel_audited: 0,
            record_kernel_witnesses: self.record_kernel_witnesses,
            kernel_witnesses: Vec::new(),
            infallible_casts: BTreeSet::new(),
            refine_cast_types: BTreeMap::new(),
            semantic_local_types: BTreeMap::new(),
            semantic_scopes: Vec::new(),
            semantic_expr_end_types: BTreeMap::new(),
            semantic_binding_defs: Vec::new(),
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
            farkas_kernel_audited: std::mem::take(&mut self.farkas_kernel_audited),
            kernel_witnesses: std::mem::take(&mut self.kernel_witnesses),
            infallible_casts: std::mem::take(&mut self.infallible_casts),
            refine_cast_types: std::mem::take(&mut self.refine_cast_types),
            semantic_local_types: std::mem::take(&mut self.semantic_local_types),
            semantic_scopes: std::mem::take(&mut self.semantic_scopes),
            semantic_expr_end_types: std::mem::take(&mut self.semantic_expr_end_types),
            semantic_binding_defs: std::mem::take(&mut self.semantic_binding_defs),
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
        self.farkas_kernel_audited += d.farkas_kernel_audited;
        self.kernel_witnesses.extend(d.kernel_witnesses);
        self.infallible_casts.extend(d.infallible_casts);
        self.refine_cast_types.extend(d.refine_cast_types);
        self.semantic_local_types.extend(d.semantic_local_types);
        self.semantic_scopes.extend(d.semantic_scopes);
        self.semantic_expr_end_types.extend(d.semantic_expr_end_types);
        self.semantic_binding_defs.extend(d.semantic_binding_defs);
        self.non_escaping_vars.extend(d.non_escaping_vars);
        self.stack_promotable_vars.extend(d.stack_promotable_vars);
        self.gpu_graphs.extend(d.gpu_graphs);
        self.bf16_shader_items.extend(d.bf16_shader_items);
        self.fn_summaries.extend(d.fn_summaries);
        self.proofs.extend(d.proofs);
        self.diagnostics.extend(d.diagnostics);
    }

    pub(super) fn push_semantic_scope(&mut self, span: Span, vars: BTreeMap<String, String>) {
        if span.end > span.start && !vars.is_empty() {
            self.semantic_scopes.push(ScopedVarTypes {
                file_id: span.file_id,
                start: span.start,
                end: span.end,
                vars,
            });
        }
    }

    pub(super) fn push_semantic_binding_def(&mut self, scope_span: Span, name: String, def_span: Span) {
        if scope_span.end > scope_span.start && def_span.line > 0 {
            self.semantic_binding_defs.push(ScopedBindingDef {
                file_id: scope_span.file_id,
                scope_start: scope_span.start,
                scope_end: scope_span.end,
                name,
                def_span,
            });
        }
    }

    pub(super) fn record_semantic_expr_end_type(&mut self, span: Span, ty: &TypeExpr) {
        if span.end > 0 {
            if let Some(disp) = semantic_display_type(ty) {
                self.semantic_expr_end_types
                    .insert(SemanticIndex::span_key(span.file_id, span.end), disp);
            }
        }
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
                    for f in &r.fields {
                        self.check_type_bounds(&f.ty, f.span);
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
                        for f in &v.fields {
                            self.check_type_bounds(&f.ty, f.span);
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
        let env_index = if use_fn_cache {
            Some(crate::db::compute_fn_env_index(program, &self.all_fns))
        } else {
            None
        };

        let mut results: Vec<Option<(Option<String>, ItemCheckDelta)>> =
            (0..phase2_items.len()).map(|_| None).collect();
        let mut misses: Vec<(usize, Option<String>, &Item)> = Vec::new();

        for (idx, item) in phase2_items.iter().enumerate() {
            if let Some(ref env_idx) = env_index {
                let key = crate::db::compute_fn_item_key(env_idx, item, program);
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
            ExprKind::Block(b) => {
                b.stmts.is_empty() && b.tail.as_deref().is_some_and(|t| self.expr_smt_encodable(t))
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch: Some(eb),
            } => {
                then_block.stmts.is_empty()
                    && self.expr_smt_encodable(cond)
                    && then_block
                        .tail
                        .as_deref()
                        .is_some_and(|t| self.expr_smt_encodable(t))
                    && self.expr_smt_encodable(eb)
            }
            ExprKind::Call { callee, args } => {
                let ExprKind::Ident(fname) = &callee.kind else {
                    return false;
                };
                if fname == "len"
                    && args.len() == 1
                    && (matches!(&args[0].value.kind, ExprKind::Ident(_))
                        || matches!(
                            &args[0].value.kind,
                            ExprKind::Field { target, .. } if matches!(&target.kind, ExprKind::Ident(_))
                        ))
                {
                    return true;
                }
                (self.smt_pure_fns.contains_key(fname) || self.smt_pure_overloads.contains_key(fname))
                    && args.iter().all(|a| self.expr_smt_encodable(&a.value))
            }
            _ => false,
        }
    }

}
