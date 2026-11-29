//! Parallel MIR-Based Control-Flow Verifier (Milestone 1).
//!
//! Consumes pure base MIR (`tenon_mir::lower_program_to_mir`) — with zero dependency on the
//! legacy AST verifier — enforces a strict pre-lowering AST subset check, validates IR
//! well-formedness via `verify_mir_fn`, and verifies function contracts (`requires`/`ensures`
//! plus parameter & return-type refinement aliases) over acyclic CFGs with MLIR-style block
//! arguments, short-circuit `&&`/`||`/`=>`, local `var` mutations, compound assignments, and
//! early `return`.
//!
//! Integer semantics match `eval_mir_fn` / Cranelift JIT / LLVM AOT (`Int` = signed 64-bit
//! two's-complement):
//! - All `Int` parameters are bounded to `[i64::MIN, i64::MAX]`.
//! - `Add`, `Sub`, and unary `Neg` are encoded with exact 64-bit two's-complement wrapping
//!   in linear integer arithmetic (QF_LIA), eliminating any soundness gap at `i64::MIN`/`i64::MAX`.
//! - `Mul` must be proved overflow-free (`[i64::MIN, i64::MAX]`) on every reachable path; if
//!   overflow is reachable or solver returns `unknown`, verification fails closed (`Unknown`).
//! - `Div` and `Mod` must prove BOTH `rhs != 0` AND `!(lhs == i64::MIN && rhs == -1)`.
//!
//! Outcomes are strictly Fail-Closed:
//! - `Proved`: all safety obligations and contract clauses proved `unsat` by Z3.
//! - `Refuted`: Z3 found a concrete counterexample violating a contract or division safety check.
//! - `Unsupported(reason)`: function uses constructs outside Milestone 1's exact subset (e.g.
//!   `match`, casts, narrow int widths, loops, floats, lists, records, calls, `inout`) —
//!   explicitly reported as undetermined, NEVER passed!
//! - `Unknown(reason)`: Z3 returned `unknown` / timeout / overflow-unguarded `Mul`.
//! - `IrInvalid(errors)`: static MIR IR Verifier rejected the CFG.

use crate::smt::{SmtOutcome, SmtSort, encode_smt_tdiv, encode_smt_tmod, smt_ident, solve_raw_smtlib};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use tenon_mir::{
    BlockId, MirFunction, MirInst, MirProgram, MirTerminator, MirType, MirVal, lower_program_to_mir,
    verify::terminator_edges, verify_mir_fn,
};
use tenon_syntax::*;

const I64_MIN_SMT: &str = "(- 9223372036854775808)";
const I64_MAX_SMT: &str = "9223372036854775807";
const I64_MOD_SMT: &str = "18446744073709551616";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirVerifyOutcome {
    Proved,
    Refuted {
        clause: String,
        counterexample: BTreeMap<String, String>,
    },
    Unsupported(String),
    Unknown(String),
    IrInvalid(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct MirFnVerifyResult {
    pub fn_name: String,
    pub outcome: MirVerifyOutcome,
}

#[derive(Debug, Clone)]
pub struct MirVerifyReport {
    pub results: Vec<MirFnVerifyResult>,
}

impl MirVerifyReport {
    pub fn outcome_of(&self, fn_name: &str) -> Option<&MirVerifyOutcome> {
        self.results
            .iter()
            .find(|r| r.fn_name == fn_name)
            .map(|r| &r.outcome)
    }
}

/// Resolved scalar base type and collected refinement predicates (`self`-based) for a `TypeExpr`.
struct ResolvedScalarType {
    smt_ty: &'static str,
    sort: SmtSort,
    predicates: Vec<Expr>,
}

/// Resolves `ty` through `type_aliases`, returning its base `Int`/`Int64`/`Bool` sort and all
/// alias refinement predicates along the chain. Rejects narrower int widths (`Int8`, `UInt8`,
/// `Int32`, etc.), floats, generic/const-parameterized aliases, and non-scalar types.
fn resolve_milestone1_scalar_type(
    ty: &TypeExpr,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<ResolvedScalarType, String> {
    let mut cur = ty;
    let mut predicates = Vec::new();
    let mut seen = BTreeSet::new();
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, args, .. } => {
                if !args.is_empty() {
                    return Err(format!(
                        "parameterized/const-generic type `{}` not supported in Milestone-1 MIR verifier",
                        ty.display_name()
                    ));
                }
                match name.as_str() {
                    "Int" | "Int64" => {
                        return Ok(ResolvedScalarType {
                            smt_ty: "Int",
                            sort: SmtSort::Int,
                            predicates,
                        });
                    }
                    "Bool" => {
                        return Ok(ResolvedScalarType {
                            smt_ty: "Bool",
                            sort: SmtSort::Bool,
                            predicates,
                        });
                    }
                    other => {
                        if !seen.insert(other.to_string()) {
                            return Err(format!("cyclic type alias `{}`", other));
                        }
                        if let Some(ta) = type_aliases.get(other) {
                            if !ta.type_params.is_empty() || ta.variadic_param.is_some() {
                                return Err(format!(
                                    "generic/const-parameterized type alias `{}` not supported in Milestone-1 MIR verifier",
                                    other
                                ));
                            }
                            if let Some(pred) = &ta.predicate {
                                predicates.push(pred.clone());
                            }
                            cur = &ta.base;
                        } else {
                            return Err(format!(
                                "type `{}` is outside Milestone-1 Int/Int64/Bool subset",
                                other
                            ));
                        }
                    }
                }
            }
            other => {
                return Err(format!(
                    "type `{}` is outside Milestone-1 Int/Int64/Bool subset",
                    other.display_name()
                ));
            }
        }
    }
    Err(format!("type alias chain too deep for `{}`", ty.display_name()))
}

fn has_return_refinement(
    fdecl: &FnDecl,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> bool {
    let Some(rt) = &fdecl.ret_ty else {
        return false;
    };
    if let Ok(resolved) = resolve_milestone1_scalar_type(rt, type_aliases) {
        return !resolved.predicates.is_empty();
    }
    false
}

/// Pre-lowering AST guard ensuring no semantic information can be lost during MIR lowering.
fn check_ast_milestone1_subset(
    fdecl: &FnDecl,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<(), String> {
    if !fdecl.type_params.is_empty() {
        return Err(format!(
            "generic function `{}` not supported in Milestone-1 MIR verifier",
            fdecl.name
        ));
    }
    for p in &fdecl.params {
        if p.is_inout {
            return Err(format!(
                "`inout` parameter `{}` not supported in Milestone-1 MIR verifier",
                p.name
            ));
        }
        let _ = resolve_milestone1_scalar_type(&p.ty, type_aliases)?;
    }
    let Some(ret_ty) = &fdecl.ret_ty else {
        return Err("unit-returning function not supported in Milestone-1 MIR verifier".into());
    };
    let _ = resolve_milestone1_scalar_type(ret_ty, type_aliases)?;
    check_block_milestone1_subset(&fdecl.body, type_aliases)
}

fn check_block_milestone1_subset(
    blk: &Block,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<(), String> {
    for st in &blk.stmts {
        match st {
            Stmt::Let { ty, value, .. } => {
                if let Some(t) = ty {
                    let resolved = resolve_milestone1_scalar_type(t, type_aliases)?;
                    if !resolved.predicates.is_empty() {
                        return Err(format!(
                            "refined local type annotation `{}` not yet checked in Milestone-1 MIR verifier",
                            t.display_name()
                        ));
                    }
                }
                check_expr_milestone1_subset(value, type_aliases)?;
            }
            Stmt::Assign { target, op, value, .. } => {
                if !matches!(&target.kind, ExprKind::Ident(_)) {
                    return Err("non-local assignment target not supported in Milestone-1 MIR verifier".into());
                }
                if !matches!(
                    op,
                    AssignOp::Set | AssignOp::AddSet | AssignOp::SubSet | AssignOp::MulSet | AssignOp::DivSet
                ) {
                    return Err(format!(
                        "assignment op `{:?}` not supported in Milestone-1 MIR verifier",
                        op
                    ));
                }
                check_expr_milestone1_subset(value, type_aliases)?;
            }
            Stmt::Return { value, .. } => {
                let Some(v) = value else {
                    return Err("bare `return` without value not supported in Milestone-1 MIR verifier".into());
                };
                check_expr_milestone1_subset(v, type_aliases)?;
            }
            Stmt::Expr { expr, .. } => {
                check_expr_milestone1_subset(expr, type_aliases)?;
            }
            other => {
                return Err(format!(
                    "statement `{:?}` not supported in Milestone-1 MIR verifier",
                    std::mem::discriminant(other)
                ));
            }
        }
    }
    if let Some(t) = &blk.tail {
        check_expr_milestone1_subset(t, type_aliases)?;
    }
    Ok(())
}

fn check_expr_milestone1_subset(
    expr: &Expr,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<(), String> {
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Bool(_) | ExprKind::Ident(_) => Ok(()),
        ExprKind::Unary { op, expr: inner } => {
            if !matches!(op, UnOp::Neg | UnOp::Not) {
                return Err(format!(
                    "unary op `{:?}` not supported in Milestone-1 MIR verifier",
                    op
                ));
            }
            check_expr_milestone1_subset(inner, type_aliases)
        }
        ExprKind::Binary { op, left, right } => {
            if !matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::And
                    | BinOp::Or
                    | BinOp::Implies
            ) {
                return Err(format!(
                    "binary op `{:?}` not supported in Milestone-1 MIR verifier",
                    op
                ));
            }
            check_expr_milestone1_subset(left, type_aliases)?;
            check_expr_milestone1_subset(right, type_aliases)
        }
        ExprKind::If { cond, then_block, else_branch } => {
            check_expr_milestone1_subset(cond, type_aliases)?;
            check_block_milestone1_subset(then_block, type_aliases)?;
            if let Some(eb) = else_branch {
                check_expr_milestone1_subset(eb, type_aliases)?;
            }
            Ok(())
        }
        ExprKind::Block(b) => check_block_milestone1_subset(b, type_aliases),
        ExprKind::Match { .. } => {
            Err("`match` expression not supported in Milestone-1 MIR verifier".into())
        }
        ExprKind::Cast { ty, .. } | ExprKind::TryCast { ty, .. } => Err(format!(
            "cast to `{}` not supported in Milestone-1 MIR verifier",
            ty.display_name()
        )),
        ExprKind::Call { .. } => {
            Err("function call not supported in Milestone-1 MIR verifier".into())
        }
        ExprKind::Float(_) => {
            Err("floating-point expression not supported in Milestone-1 MIR verifier".into())
        }
        _ => Err("expression outside Milestone-1 Int/Bool control-flow subset".into()),
    }
}

/// Verifies all eligible functions in `program` via the base-MIR CFG pipeline.
pub fn verify_program_via_mir(program: &Program) -> MirVerifyReport {
    let mir: MirProgram = lower_program_to_mir(program);
    let mut decl_map: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut type_aliases: BTreeMap<String, &TypeAliasDecl> = BTreeMap::new();
    for item in &program.items {
        match item {
            Item::Fn(f) => {
                decl_map.insert(f.name.clone(), f);
            }
            Item::TypeAlias(ta) => {
                type_aliases.insert(ta.name.clone(), ta);
            }
            _ => {}
        }
    }
    let mut results = Vec::new();
    for mf in &mir.functions {
        let Some(fdecl) = decl_map.get(&mf.name).copied() else {
            continue;
        };
        if fdecl.ensures.is_empty() && !has_return_refinement(fdecl, &type_aliases) {
            continue;
        }
        let outcome = verify_single_fn_via_mir(fdecl, mf, &type_aliases);
        results.push(MirFnVerifyResult {
            fn_name: mf.name.clone(),
            outcome,
        });
    }
    MirVerifyReport { results }
}

fn mir_ty_to_smt_sort(ty: MirType) -> Result<(&'static str, SmtSort), String> {
    match ty {
        MirType::Int => Ok(("Int", SmtSort::Int)),
        MirType::Bool => Ok(("Bool", SmtSort::Bool)),
        other => Err(format!(
            "MIR type `{:?}` is outside Milestone-1 Int/Bool control-flow subset",
            other
        )),
    }
}

/// Computes topological order of reachable blocks; returns `Err` if CFG has a cycle (loop).
fn topological_order(mf: &MirFunction) -> Result<Vec<usize>, String> {
    let n = mf.blocks.len();
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, bb) in mf.blocks.iter().enumerate() {
        for (target, _) in terminator_edges(&bb.term) {
            let ti = target.0 as usize;
            if ti < n {
                adj[bi].push(ti);
                indeg[ti] += 1;
            }
        }
    }
    let mut q = VecDeque::new();
    for (bi, &d) in indeg.iter().enumerate() {
        if d == 0 {
            q.push_back(bi);
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if order.len() != n {
        return Err("cyclic CFG (loops) not yet supported in Milestone-1 MIR verifier".into());
    }
    Ok(order)
}

fn encode_wrap64_add(lv: &str, rv: &str) -> String {
    format!(
        "(let ((__wraw (+ {lv} {rv}))) (ite (> __wraw {max}) (- __wraw {modv}) (ite (< __wraw {min}) (+ __wraw {modv}) __wraw)))",
        lv = lv,
        rv = rv,
        min = I64_MIN_SMT,
        max = I64_MAX_SMT,
        modv = I64_MOD_SMT
    )
}

fn encode_wrap64_sub(lv: &str, rv: &str) -> String {
    format!(
        "(let ((__wraw (- {lv} {rv}))) (ite (> __wraw {max}) (- __wraw {modv}) (ite (< __wraw {min}) (+ __wraw {modv}) __wraw)))",
        lv = lv,
        rv = rv,
        min = I64_MIN_SMT,
        max = I64_MAX_SMT,
        modv = I64_MOD_SMT
    )
}

fn encode_wrap64_neg(ov: &str) -> String {
    format!(
        "(ite (= {ov} {min}) {min} (- {ov}))",
        ov = ov,
        min = I64_MIN_SMT
    )
}

fn encode_contract_expr(
    e: &Expr,
    param_sorts: &BTreeMap<String, SmtSort>,
    ret_sort: SmtSort,
    allow_result: bool,
    self_sym: Option<&str>,
) -> Result<String, String> {
    match &e.kind {
        ExprKind::Int(n) => {
            if *n < 0 {
                Ok(format!("(- {})", -(*n as i128)))
            } else {
                Ok(n.to_string())
            }
        }
        ExprKind::Bool(b) => Ok(if *b { "true".into() } else { "false".into() }),
        ExprKind::Ident(s) => {
            if s == "self" {
                if let Some(ss) = self_sym {
                    return Ok(ss.to_string());
                }
                return Err("`self` not bound in this contract context".into());
            }
            if s == "result" && allow_result {
                let _ = ret_sort;
                Ok("__mir_result".into())
            } else if param_sorts.contains_key(s) {
                Ok(format!("__mir_param_{}", smt_ident(s)))
            } else {
                Err(format!(
                    "contract references unsupported/unknown identifier `{}`",
                    s
                ))
            }
        }
        ExprKind::Unary { op, expr: inner } => {
            let s = encode_contract_expr(inner, param_sorts, ret_sort, allow_result, self_sym)?;
            match op {
                UnOp::Neg => Ok(format!("(- {})", s)),
                UnOp::Not => Ok(format!("(not {})", s)),
                UnOp::BitNot => Err("bitwise not not supported in Milestone-1 MIR verifier".into()),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let l = encode_contract_expr(left, param_sorts, ret_sort, allow_result, self_sym)?;
            let r = encode_contract_expr(right, param_sorts, ret_sort, allow_result, self_sym)?;
            match op {
                BinOp::Add => Ok(format!("(+ {} {})", l, r)),
                BinOp::Sub => Ok(format!("(- {} {})", l, r)),
                BinOp::Mul => Ok(format!("(* {} {})", l, r)),
                BinOp::Div => Ok(encode_smt_tdiv(&l, &r)),
                BinOp::Mod => Ok(encode_smt_tmod(&l, &r)),
                BinOp::Eq => Ok(format!("(= {} {})", l, r)),
                BinOp::Ne => Ok(format!("(not (= {} {}))", l, r)),
                BinOp::Lt => Ok(format!("(< {} {})", l, r)),
                BinOp::Le => Ok(format!("(<= {} {})", l, r)),
                BinOp::Gt => Ok(format!("(> {} {})", l, r)),
                BinOp::Ge => Ok(format!("(>= {} {})", l, r)),
                BinOp::And => Ok(format!("(and {} {})", l, r)),
                BinOp::Or => Ok(format!("(or {} {})", l, r)),
                BinOp::Implies => Ok(format!("(=> {} {})", l, r)),
                other => Err(format!(
                    "binary op `{:?}` not supported in Milestone-1 MIR verifier",
                    other
                )),
            }
        }
        other => Err(format!(
            "contract expr `{:?}` not supported in Milestone-1 MIR verifier",
            other
        )),
    }
}

struct IncomingEdge {
    edge_cond: String,
    args: Vec<String>,
    locals: BTreeMap<String, String>,
}

fn build_ite_chain(edges: &[(&str, &str)]) -> String {
    debug_assert!(!edges.is_empty());
    if edges.len() == 1 {
        return edges[0].1.to_string();
    }
    let mut acc = edges.last().unwrap().1.to_string();
    for &(cond, val) in edges[..edges.len() - 1].iter().rev() {
        acc = format!("(ite {} {} {})", cond, val, acc);
    }
    acc
}

fn verify_single_fn_via_mir(
    fdecl: &FnDecl,
    mf: &MirFunction,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> MirVerifyOutcome {
    // 0. Pre-lowering AST subset check (Fail-Closed BEFORE any semantic detail can be lost!).
    if let Err(reason) = check_ast_milestone1_subset(fdecl, type_aliases) {
        return MirVerifyOutcome::Unsupported(reason);
    }

    // 1. Static MIR IR verification (Fail-Closed).
    if let Err(errs) = verify_mir_fn(mf) {
        return MirVerifyOutcome::IrInvalid(errs.into_iter().map(|e| e.to_string()).collect());
    }

    // 2. Resolve parameter & return types + collect refinement predicates from type aliases.
    let Some(ret_ty_ast) = &fdecl.ret_ty else {
        return MirVerifyOutcome::Unsupported("missing return type".into());
    };
    let resolved_ret = match resolve_milestone1_scalar_type(ret_ty_ast, type_aliases) {
        Ok(r) => r,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };
    let (ret_smt_ty, ret_sort) = (resolved_ret.smt_ty, resolved_ret.sort);

    let topo = match topological_order(mf) {
        Ok(o) => o,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };

    // 3. Build shared SMT header, i64 parameter bounds, alias/inline param refinements, and `requires`.
    let mut decls: Vec<String> = Vec::new();
    let mut assertions: Vec<String> = Vec::new();
    let mut model_vars: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut param_sorts: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut init_locals: BTreeMap<String, String> = BTreeMap::new();
    let mut local_sorts: BTreeMap<String, (&'static str, SmtSort)> = BTreeMap::new();
    let mut param_predicates: Vec<(String, Expr)> = Vec::new();

    for p in &fdecl.params {
        let resolved_p = match resolve_milestone1_scalar_type(&p.ty, type_aliases) {
            Ok(r) => r,
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        };
        let sym = format!("__mir_param_{}", smt_ident(&p.name));
        decls.push(format!("(declare-const {} {})", sym, resolved_p.smt_ty));
        if resolved_p.sort == SmtSort::Int {
            assertions.push(format!(
                "(assert (and (>= {} {}) (<= {} {})))",
                sym, I64_MIN_SMT, sym, I64_MAX_SMT
            ));
        }
        model_vars.insert(sym.clone(), resolved_p.sort);
        param_sorts.insert(p.name.clone(), resolved_p.sort);
        init_locals.insert(p.name.clone(), sym.clone());
        local_sorts.insert(p.name.clone(), (resolved_p.smt_ty, resolved_p.sort));
        for pred in resolved_p.predicates {
            param_predicates.push((sym.clone(), pred));
        }
        if let Some(inline_pred) = &p.predicate {
            param_predicates.push((sym, inline_pred.clone()));
        }
    }

    for (slot, &lty) in &mf.local_types {
        if !local_sorts.contains_key(slot) {
            if let Ok(pair) = mir_ty_to_smt_sort(lty) {
                local_sorts.insert(slot.clone(), pair);
            }
        }
    }

    for (psym, pred) in &param_predicates {
        match encode_contract_expr(pred, &param_sorts, ret_sort, false, Some(psym.as_str())) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }

    for req in &fdecl.requires {
        match encode_contract_expr(req, &param_sorts, ret_sort, false, None) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }

    // 4. Symbolic execution in topological order across basic blocks with block arguments.
    let n = mf.blocks.len();
    let mut incoming: Vec<Vec<IncomingEdge>> = (0..n).map(|_| Vec::new()).collect();
    let mut val_smt: BTreeMap<MirVal, String> = BTreeMap::new();
    let mut val_sort_map: BTreeMap<MirVal, (&'static str, SmtSort)> = BTreeMap::new();
    let mut return_sites: Vec<(String, Option<String>)> = Vec::new();
    let mut div_checks: Vec<(String, String, String)> = Vec::new();
    let mut mul_overflow_checks: Vec<(String, String, String)> = Vec::new();
    let mut merge_sym_counter = 0usize;

    for &bi in &topo {
        let bb = &mf.blocks[bi];
        let (reach_cond, mut cur_locals) = if bi == 0 {
            ("true".to_string(), init_locals.clone())
        } else {
            let edges = &incoming[bi];
            if edges.is_empty() {
                continue;
            }
            let rc_sym = format!("__mir_rc_{}", bi);
            let rc_expr = if edges.len() == 1 {
                edges[0].edge_cond.clone()
            } else {
                let parts: Vec<&str> = edges.iter().map(|e| e.edge_cond.as_str()).collect();
                format!("(or {})", parts.join(" "))
            };
            decls.push(format!("(declare-const {} Bool)", rc_sym));
            assertions.push(format!("(assert (= {} {}))", rc_sym, rc_expr));

            // Bind each block parameter via linear `ite` over incoming edges.
            for (pi, bp) in bb.params.iter().enumerate() {
                let (smt_ty, sort) = match mir_ty_to_smt_sort(bp.ty) {
                    Ok(x) => x,
                    Err(e) => return MirVerifyOutcome::Unsupported(e),
                };
                let vsym = format!("__mir_v_{}", bp.val.0);
                decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                let pairs: Vec<(&str, &str)> = edges
                    .iter()
                    .map(|e| (e.edge_cond.as_str(), e.args[pi].as_str()))
                    .collect();
                let merged = build_ite_chain(&pairs);
                assertions.push(format!("(assert (=> {} (= {} {})))", rc_sym, vsym, merged));
                val_smt.insert(bp.val, vsym);
                val_sort_map.insert(bp.val, (smt_ty, sort));
            }

            // Merge live `LocalSlot` state across incoming edges.
            let mut common_slots: BTreeSet<String> = BTreeSet::new();
            for e in edges {
                for k in e.locals.keys() {
                    common_slots.insert(k.clone());
                }
            }
            let mut merged_locals = BTreeMap::new();
            for slot in common_slots {
                if !edges.iter().all(|e| e.locals.contains_key(&slot)) {
                    continue;
                }
                let first_val = &edges[0].locals[&slot];
                if edges.iter().all(|e| &e.locals[&slot] == first_val) {
                    merged_locals.insert(slot, first_val.clone());
                } else {
                    let Some(&(smt_ty, _)) = local_sorts.get(&slot) else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "local slot `{}` has unsupported MIR type",
                            slot
                        ));
                    };
                    let msym = format!("__mir_slot_{}_{}", bi, merge_sym_counter);
                    merge_sym_counter += 1;
                    decls.push(format!("(declare-const {} {})", msym, smt_ty));
                    let pairs: Vec<(&str, &str)> = edges
                        .iter()
                        .map(|e| (e.edge_cond.as_str(), e.locals[&slot].as_str()))
                        .collect();
                    let merged = build_ite_chain(&pairs);
                    assertions.push(format!("(assert (=> {} (= {} {})))", rc_sym, msym, merged));
                    merged_locals.insert(slot, msym);
                }
            }
            (rc_sym, merged_locals)
        };

        for inst in &bb.insts {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    let lit = if *val < 0 {
                        format!("(- {})", -(*val as i128))
                    } else {
                        val.to_string()
                    };
                    val_smt.insert(*dst, lit);
                    val_sort_map.insert(*dst, ("Int", SmtSort::Int));
                }
                MirInst::ConstBool { dst, val } => {
                    val_smt.insert(*dst, if *val { "true".into() } else { "false".into() });
                    val_sort_map.insert(*dst, ("Bool", SmtSort::Bool));
                }
                MirInst::ConstUnit { .. } | MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. } => {
                    return MirVerifyOutcome::Unsupported(reason.clone());
                }
                MirInst::LoadLocal { dst, name, ty, .. } => {
                    let Some(cur) = cur_locals.get(name).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "load of uninitialized/external local `{}`",
                            name
                        ));
                    };
                    let pair = match mir_ty_to_smt_sort(*ty) {
                        Ok(p) => p,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    val_smt.insert(*dst, cur);
                    val_sort_map.insert(*dst, pair);
                }
                MirInst::StoreLocal { name, val } => {
                    let Some(v) = val_smt.get(val).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "store of unsupported value %{}",
                            val.0
                        ));
                    };
                    if let Some(&pair) = val_sort_map.get(val) {
                        local_sorts.entry(name.clone()).or_insert(pair);
                    }
                    cur_locals.insert(name.clone(), v);
                }
                MirInst::UnaryOp { dst, op, operand, ty } => {
                    let Some(ov) = val_smt.get(operand) else {
                        return MirVerifyOutcome::Unsupported("missing unary operand".into());
                    };
                    let (smt_ty, sort) = match mir_ty_to_smt_sort(*ty) {
                        Ok(p) => p,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    let expr_s = match op.as_str() {
                        "Neg" => encode_wrap64_neg(ov),
                        "Not" => format!("(not {})", ov),
                        other => {
                            return MirVerifyOutcome::Unsupported(format!(
                                "unary op `{}` not supported in Milestone-1 MIR verifier",
                                other
                            ));
                        }
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                    assertions.push(format!("(assert (=> {} (= {} {})))", reach_cond, vsym, expr_s));
                    val_smt.insert(*dst, vsym);
                    val_sort_map.insert(*dst, (smt_ty, sort));
                }
                MirInst::BinOp { dst, op, lhs, rhs, ty, .. } => {
                    let (Some(lv), Some(rv)) = (val_smt.get(lhs), val_smt.get(rhs)) else {
                        return MirVerifyOutcome::Unsupported("missing binop operand".into());
                    };
                    let (smt_ty, sort) = match mir_ty_to_smt_sort(*ty) {
                        Ok(p) => p,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    let expr_s = match op.as_str() {
                        "Add" => encode_wrap64_add(lv, rv),
                        "Sub" => encode_wrap64_sub(lv, rv),
                        "Mul" => {
                            mul_overflow_checks.push((reach_cond.clone(), lv.clone(), rv.clone()));
                            format!("(* {} {})", lv, rv)
                        }
                        "Div" => {
                            div_checks.push((reach_cond.clone(), lv.clone(), rv.clone()));
                            encode_smt_tdiv(lv, rv)
                        }
                        "Mod" => {
                            div_checks.push((reach_cond.clone(), lv.clone(), rv.clone()));
                            encode_smt_tmod(lv, rv)
                        }
                        "Eq" => format!("(= {} {})", lv, rv),
                        "Ne" => format!("(not (= {} {}))", lv, rv),
                        "Lt" => format!("(< {} {})", lv, rv),
                        "Le" => format!("(<= {} {})", lv, rv),
                        "Gt" => format!("(> {} {})", lv, rv),
                        "Ge" => format!("(>= {} {})", lv, rv),
                        "And" => format!("(and {} {})", lv, rv),
                        "Or" => format!("(or {} {})", lv, rv),
                        "Implies" => format!("(=> {} {})", lv, rv),
                        other => {
                            return MirVerifyOutcome::Unsupported(format!(
                                "binary op `{}` not supported in Milestone-1 MIR verifier",
                                other
                            ));
                        }
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                    assertions.push(format!("(assert (=> {} (= {} {})))", reach_cond, vsym, expr_s));
                    val_smt.insert(*dst, vsym);
                    val_sort_map.insert(*dst, (smt_ty, sort));
                }
                other => {
                    return MirVerifyOutcome::Unsupported(format!(
                        "MIR instruction `{:?}` not yet supported in Milestone-1 MIR verifier",
                        other
                    ));
                }
            }
        }

        match &bb.term {
            MirTerminator::Jump { target, args } => {
                let mut eargs = Vec::with_capacity(args.len());
                for a in args {
                    let Some(s) = val_smt.get(a).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "jump arg %{} has unsupported value",
                            a.0
                        ));
                    };
                    eargs.push(s);
                }
                incoming[target.0 as usize].push(IncomingEdge {
                    edge_cond: reach_cond,
                    args: eargs,
                    locals: cur_locals,
                });
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let Some(cs) = val_smt.get(cond).cloned() else {
                    return MirVerifyOutcome::Unsupported("missing branch cond".into());
                };
                let mut targs = Vec::with_capacity(then_args.len());
                for a in then_args {
                    let Some(s) = val_smt.get(a).cloned() else {
                        return MirVerifyOutcome::Unsupported("missing then edge arg".into());
                    };
                    targs.push(s);
                }
                let mut eargs = Vec::with_capacity(else_args.len());
                for a in else_args {
                    let Some(s) = val_smt.get(a).cloned() else {
                        return MirVerifyOutcome::Unsupported("missing else edge arg".into());
                    };
                    eargs.push(s);
                }
                let then_cond = if reach_cond == "true" {
                    cs.clone()
                } else {
                    format!("(and {} {})", reach_cond, cs)
                };
                let else_cond = if reach_cond == "true" {
                    format!("(not {})", cs)
                } else {
                    format!("(and {} (not {}))", reach_cond, cs)
                };
                incoming[then_bb.0 as usize].push(IncomingEdge {
                    edge_cond: then_cond,
                    args: targs,
                    locals: cur_locals.clone(),
                });
                incoming[else_bb.0 as usize].push(IncomingEdge {
                    edge_cond: else_cond,
                    args: eargs,
                    locals: cur_locals,
                });
            }
            MirTerminator::Return(rv_opt) => {
                let rv_s = match rv_opt {
                    Some(v) => match val_smt.get(v).cloned() {
                        Some(s) => Some(s),
                        None => {
                            return MirVerifyOutcome::Unsupported(format!(
                                "return value %{} has unsupported type",
                                v.0
                            ));
                        }
                    },
                    None => None,
                };
                return_sites.push((reach_cond, rv_s));
            }
            MirTerminator::Unreachable => {}
        }
    }

    // 5. Discharge division safety (`rhs != 0` and `!(lhs == i64::MIN && rhs == -1)`) and
    //    64-bit signed multiplication no-overflow obligations BEFORE trusting arithmetic results.
    let base_prefix = {
        let mut s = String::from("(set-logic ALL)\n(set-option :rlimit 500000)\n(set-option :smt.random_seed 42)\n");
        for d in &decls {
            s.push_str(d);
            s.push('\n');
        }
        s.push_str(&format!("(declare-const __mir_result {})\n", ret_smt_ty));
        for a in &assertions {
            s.push_str(a);
            s.push('\n');
        }
        s
    };

    let clean_model = |raw: BTreeMap<String, String>| -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            if let Some(pname) = k.strip_prefix("__mir_param_") {
                out.insert(pname.to_string(), v);
            } else if k == "__mir_result" {
                out.insert("result".to_string(), v);
            }
        }
        out
    };

    for (rc, lhs, denom) in &div_checks {
        let mut script = base_prefix.clone();
        script.push_str(&format!(
            "(assert {})\n(assert (or (= {} 0) (and (= {} {}) (= {} (- 1)))))\n(check-sat)\n",
            rc, denom, lhs, I64_MIN_SMT, denom
        ));
        match solve_raw_smtlib(&script, &model_vars) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(m) => {
                return MirVerifyOutcome::Refuted {
                    clause: format!("division safety ({} != 0 && !({} == i64::MIN && {} == -1))", denom, lhs, denom),
                    counterexample: clean_model(m),
                };
            }
            SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
        }
    }

    for (rc, lv, rv) in &mul_overflow_checks {
        let mut script = base_prefix.clone();
        script.push_str(&format!(
            "(assert {})\n(assert (or (< (* {} {}) {}) (> (* {} {}) {})))\n(check-sat)\n",
            rc, lv, rv, I64_MIN_SMT, lv, rv, I64_MAX_SMT
        ));
        match solve_raw_smtlib(&script, &model_vars) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(_) => {
                return MirVerifyOutcome::Unknown(
                    "signed 64-bit multiplication may overflow (wrapping mul bitvector model not yet enabled; Fail-Closed)".into(),
                );
            }
            SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
        }
    }

    // 6. Discharge every `ensures` clause AND every return-type alias refinement across all reachable return sites!
    let mut query_vars = model_vars.clone();
    query_vars.insert("__mir_result".into(), ret_sort);

    let mut goal_obligations: Vec<(String, String)> = Vec::new();
    for ens in &fdecl.ensures {
        match encode_contract_expr(ens, &param_sorts, ret_sort, true, None) {
            Ok(s) => goal_obligations.push((format!("ensures (span {}..{})", ens.span.start, ens.span.end), s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }
    for rpred in &resolved_ret.predicates {
        match encode_contract_expr(rpred, &param_sorts, ret_sort, true, Some("__mir_result")) {
            Ok(s) => goal_obligations.push((format!("return type refinement `{}`", ret_ty_ast.display_name()), s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }

    for (label, goal_smt) in &goal_obligations {
        for (rc, rv_opt) in &return_sites {
            let mut script = base_prefix.clone();
            script.push_str(&format!("(assert {})\n", rc));
            if let Some(rv) = rv_opt {
                script.push_str(&format!("(assert (= __mir_result {}))\n", rv));
            }
            script.push_str(&format!("(assert (not {}))\n(check-sat)\n", goal_smt));
            match solve_raw_smtlib(&script, &query_vars) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(m) => {
                    return MirVerifyOutcome::Refuted {
                        clause: label.clone(),
                        counterexample: clean_model(m),
                    };
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }
    }

    MirVerifyOutcome::Proved
}

#[allow(dead_code)]
fn _keep_block_id(_: BlockId) {}
