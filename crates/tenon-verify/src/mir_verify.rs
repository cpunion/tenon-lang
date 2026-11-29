//! Parallel MIR-Based Control-Flow Verifier (Milestone 2).
//!
//! Consumes pure base MIR (`tenon_mir::lower_program_to_mir`) — with zero dependency on the
//! legacy AST verifier — enforces a strict pre-lowering AST subset check, validates IR
//! well-formedness via `verify_mir_fn`, and verifies function contracts (`requires`/`ensures`
//! plus declaration-scoped parameter & return-type refinement aliases) over CFGs with
//! MLIR-style block arguments, `if/else`, scalar `match` (literals, `|`, single `Ident`
//! bindings, and fallthrough `guard`s), short-circuit `&&`/`||`/`=>`, local `var` mutations,
//! compound assignments, early `return`, and structured non-nested `while` loops (including
//! `continue` and `break`) with explicit `decreases` termination measures and inductive
//! `invariant`s.
//!
//! **Unified Integer Semantics (Body, `requires`, `ensures`, `invariant`, `decreases`, and Refinement Predicates)**:
//! Every `Int` (`Int64`) value and every `Int` arithmetic expression across ALL positions
//! obeys identical 64-bit signed two's-complement semantics matching `eval_mir_fn`, Cranelift JIT,
//! and LLVM AOT:
//! - All `Int` parameters, havoc'd loop-modified `Int` locals, and literals are constrained to
//!   `[i64::MIN, i64::MAX]`.
//! - `Add`, `Sub`, and unary `Neg` use exact 64-bit two's-complement wrapping in linear integer
//!   arithmetic (QF_LIA), so `x + 1` means the exact same wrapping operation everywhere.
//! - `Mul` must be proved overflow-free (`[i64::MIN, i64::MAX]`) under its exact guard condition;
//!   if overflow is reachable or the solver returns `unknown`, verification fails closed (`Unknown`).
//! - `Div` and `Mod` must prove BOTH `rhs != 0` AND `!(lhs == i64::MIN && rhs == -1)` under
//!   their guard condition.
//!
//! **Lexical Binding Discipline**:
//! - Type-alias refinement predicates (`type A = Int where P(self)`) are resolved strictly at
//!   their declaration site (binding only `self` and top-level `Item::Const` declarations) and
//!   can NEVER be captured by a function parameter that happens to share a constant's name.
//! - Loop `invariant` and `decreases` clauses are resolved through the loop header's exact
//!   `entry_var_map` (`source name -> LocalSlot`), never by raw source spelling.
//! - Loop base-case invariants are verified BEFORE assuming `entry_rc => inv(iter_locals)`,
//!   guaranteeing conservative extension and preventing vacuous proofs from `invariant false`.
//!
//! Outcomes are strictly Fail-Closed:
//! - `Proved`: all safety obligations, loop induction/termination checks, and contract clauses proved `unsat` by Z3.
//! - `Refuted`: Z3 found a concrete counterexample violating a contract, loop obligation, or division safety check.
//! - `Unsupported(reason)`: function uses constructs outside Milestone 2's exact subset.
//! - `Unknown(reason)`: Z3 returned `unknown` / timeout / overflow-unguarded `Mul`.
//! - `IrInvalid(errors)`: static MIR IR Verifier rejected the CFG.

use crate::smt::{SmtOutcome, SmtSort, encode_smt_tdiv, encode_smt_tmod, smt_ident, solve_raw_smtlib};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use tenon_mir::{
    BlockId, MirFunction, MirInst, MirLoopInfo, MirProgram, MirTerminator, MirType, MirVal,
    eval::MirValue, lower_program_to_mir, verify::terminator_edges, verify_mir_fn,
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

/// Resolved scalar base type and collected declaration-scoped refinement predicates (`self`-based).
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
fn check_ast_milestone2_subset(
    fdecl: &FnDecl,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<(), String> {
    if !fdecl.type_params.is_empty() {
        return Err(format!(
            "generic function `{}` not supported in Milestone-2 MIR verifier",
            fdecl.name
        ));
    }
    for p in &fdecl.params {
        if p.is_inout {
            return Err(format!(
                "`inout` parameter `{}` not supported in Milestone-2 MIR verifier",
                p.name
            ));
        }
        let _ = resolve_milestone1_scalar_type(&p.ty, type_aliases)?;
    }
    let Some(ret_ty) = &fdecl.ret_ty else {
        return Err("unit-returning function not supported in Milestone-2 MIR verifier".into());
    };
    let _ = resolve_milestone1_scalar_type(ret_ty, type_aliases)?;
    check_block_milestone2_subset(&fdecl.body, type_aliases, false)
}

fn check_block_milestone2_subset(
    blk: &Block,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    in_loop: bool,
) -> Result<(), String> {
    for st in &blk.stmts {
        match st {
            Stmt::Let { ty, value, .. } => {
                if let Some(t) = ty {
                    let resolved = resolve_milestone1_scalar_type(t, type_aliases)?;
                    if !resolved.predicates.is_empty() {
                        return Err(format!(
                            "refined local type annotation `{}` not yet checked in Milestone-2 MIR verifier",
                            t.display_name()
                        ));
                    }
                }
                check_expr_milestone2_subset(value, type_aliases, in_loop)?;
            }
            Stmt::Assign { target, op, value, .. } => {
                if !matches!(&target.kind, ExprKind::Ident(_)) {
                    return Err("non-local assignment target not supported in Milestone-2 MIR verifier".into());
                }
                if !matches!(
                    op,
                    AssignOp::Set | AssignOp::AddSet | AssignOp::SubSet | AssignOp::MulSet | AssignOp::DivSet
                ) {
                    return Err(format!(
                        "assignment op `{:?}` not supported in Milestone-2 MIR verifier",
                        op
                    ));
                }
                check_expr_milestone2_subset(value, type_aliases, in_loop)?;
            }
            Stmt::Return { value, .. } => {
                let Some(v) = value else {
                    return Err("bare `return` without value not supported in Milestone-2 MIR verifier".into());
                };
                check_expr_milestone2_subset(v, type_aliases, in_loop)?;
            }
            Stmt::Expr { expr, .. } => {
                check_expr_milestone2_subset(expr, type_aliases, in_loop)?;
            }
            Stmt::While { cond, decreases, body, .. } => {
                if in_loop {
                    return Err("nested `while` loop not supported in Milestone-2 MIR verifier".into());
                }
                if decreases.is_none() {
                    return Err("`while` loop without explicit `decreases` clause not supported in Milestone-2 MIR verifier".into());
                }
                check_expr_milestone2_subset(cond, type_aliases, false)?;
                check_block_milestone2_subset(body, type_aliases, true)?;
            }
            Stmt::Continue { .. } => {
                if !in_loop {
                    return Err("`continue` outside loop not supported in Milestone-2 MIR verifier".into());
                }
            }
            Stmt::Break { .. } => {
                if !in_loop {
                    return Err("`break` outside loop not supported in Milestone-2 MIR verifier".into());
                }
            }
            other => {
                return Err(format!(
                    "statement `{:?}` not supported in Milestone-2 MIR verifier",
                    std::mem::discriminant(other)
                ));
            }
        }
    }
    if let Some(t) = &blk.tail {
        check_expr_milestone2_subset(t, type_aliases, in_loop)?;
    }
    Ok(())
}

fn check_expr_milestone2_subset(
    expr: &Expr,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    in_loop: bool,
) -> Result<(), String> {
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Bool(_) | ExprKind::Ident(_) => Ok(()),
        ExprKind::Unary { op, expr: inner } => {
            if !matches!(op, UnOp::Neg | UnOp::Not) {
                return Err(format!(
                    "unary op `{:?}` not supported in Milestone-2 MIR verifier",
                    op
                ));
            }
            check_expr_milestone2_subset(inner, type_aliases, in_loop)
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
                    "binary op `{:?}` not supported in Milestone-2 MIR verifier",
                    op
                ));
            }
            check_expr_milestone2_subset(left, type_aliases, in_loop)?;
            check_expr_milestone2_subset(right, type_aliases, in_loop)
        }
        ExprKind::If { cond, then_block, else_branch } => {
            check_expr_milestone2_subset(cond, type_aliases, in_loop)?;
            check_block_milestone2_subset(then_block, type_aliases, in_loop)?;
            if let Some(eb) = else_branch {
                check_expr_milestone2_subset(eb, type_aliases, in_loop)?;
            }
            Ok(())
        }
        ExprKind::Block(b) => check_block_milestone2_subset(b, type_aliases, in_loop),
        ExprKind::Match { scrutinee, arms } => {
            if arms.is_empty() {
                return Err("empty `match` expression not supported in Milestone-2 MIR verifier".into());
            }
            check_expr_milestone2_subset(scrutinee, type_aliases, in_loop)?;
            for arm in arms {
                if arm.patterns.is_empty() {
                    return Err("empty `match` arm pattern list not supported in Milestone-2 MIR verifier".into());
                }
                if arm.patterns.len() == 1 {
                    if !matches!(
                        &arm.patterns[0],
                        Pattern::Wildcard(_)
                            | Pattern::Int(_, _)
                            | Pattern::Bool(_, _)
                            | Pattern::Ident(_, _)
                    ) {
                        return Err("non-scalar `match` pattern not supported in Milestone-2 MIR verifier".into());
                    }
                } else {
                    for p in &arm.patterns {
                        if !matches!(p, Pattern::Wildcard(_) | Pattern::Int(_, _) | Pattern::Bool(_, _)) {
                            return Err("multi-pattern with binding or non-scalar pattern not supported in Milestone-2 MIR verifier".into());
                        }
                    }
                }
                if let Some(g) = &arm.guard {
                    check_expr_milestone2_subset(g, type_aliases, in_loop)?;
                }
                check_expr_milestone2_subset(&arm.body, type_aliases, in_loop)?;
            }
            Ok(())
        }
        ExprKind::Cast { ty, .. } | ExprKind::TryCast { ty, .. } => Err(format!(
            "cast to `{}` not supported in Milestone-2 MIR verifier",
            ty.display_name()
        )),
        ExprKind::Call { .. } => {
            Err("function call not supported in Milestone-2 MIR verifier".into())
        }
        ExprKind::Float(_) => {
            Err("floating-point expression not supported in Milestone-2 MIR verifier".into())
        }
        _ => Err("expression outside Milestone-2 Int/Bool control-flow subset".into()),
    }
}

fn expr_has_loop_spec(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
        | ExprKind::TypeImplements { .. }
        | ExprKind::UnitValue { .. } => false,
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => block_has_loop_spec(b),
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            expr_has_loop_spec(cond)
                || block_has_loop_spec(then_block)
                || else_branch.as_deref().is_some_and(expr_has_loop_spec)
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            expr_has_loop_spec(iter) || block_has_loop_spec(body)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_has_loop_spec(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_has_loop_spec) || expr_has_loop_spec(&a.body)
                })
        }
        ExprKind::Binary { left, right, .. } => {
            expr_has_loop_spec(left) || expr_has_loop_spec(right)
        }
        ExprKind::Unary { expr: operand, .. }
        | ExprKind::GenericInst { expr: operand, .. }
        | ExprKind::Field { target: operand, .. }
        | ExprKind::TupleIndex { target: operand, .. }
        | ExprKind::Try(operand)
        | ExprKind::ArrayRepeat { value: operand, .. }
        | ExprKind::Cast { expr: operand, .. }
        | ExprKind::TryCast { expr: operand, .. }
        | ExprKind::Await(operand)
        | ExprKind::Old(operand)
        | ExprKind::Lambda { body: operand, .. } => expr_has_loop_spec(operand),
        ExprKind::Call { callee, args } => {
            expr_has_loop_spec(callee) || args.iter().any(|a| expr_has_loop_spec(&a.value))
        }
        ExprKind::Index { target, index } => expr_has_loop_spec(target) || expr_has_loop_spec(index),
        ExprKind::Range { start, end } => expr_has_loop_spec(start) || expr_has_loop_spec(end),
        ExprKind::RecordLit { fields, .. } => fields.iter().any(|(_, e)| expr_has_loop_spec(e)),
        ExprKind::Tuple(elems) | ExprKind::List(elems) | ExprKind::MacroCall { args: elems, .. } => {
            elems.iter().any(expr_has_loop_spec)
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            expr_has_loop_spec(lo) || expr_has_loop_spec(hi) || expr_has_loop_spec(body)
        }
        ExprKind::Forall { guard, body, .. } => {
            guard.as_deref().is_some_and(expr_has_loop_spec) || expr_has_loop_spec(body)
        }
    }
}

fn block_has_loop_spec(blk: &Block) -> bool {
    for st in &blk.stmts {
        let hit = match st {
            Stmt::While { cond, invariants, decreases, body, .. } => {
                !invariants.is_empty()
                    || decreases.is_some()
                    || expr_has_loop_spec(cond)
                    || block_has_loop_spec(body)
            }
            Stmt::Let { value, .. }
            | Stmt::LetTuple { value, .. }
            | Stmt::Expr { expr: value, .. }
            | Stmt::Assert { cond: value, .. } => expr_has_loop_spec(value),
            Stmt::Assign { target, value, .. } => {
                expr_has_loop_spec(target) || expr_has_loop_spec(value)
            }
            Stmt::Return { value, .. } => value.as_ref().is_some_and(expr_has_loop_spec),
            Stmt::For { iter, body, .. } => expr_has_loop_spec(iter) || block_has_loop_spec(body),
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                block_has_loop_spec(body)
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => false,
        };
        if hit {
            return true;
        }
    }
    blk.tail.as_deref().is_some_and(expr_has_loop_spec)
}

/// Verifies all eligible functions in `program` via the base-MIR CFG pipeline.
pub fn verify_program_via_mir(program: &Program) -> MirVerifyReport {
    let mir: MirProgram = lower_program_to_mir(program);
    let mut decl_map: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut type_aliases: BTreeMap<String, &TypeAliasDecl> = BTreeMap::new();
    let mut global_consts: BTreeMap<String, &ConstDecl> = BTreeMap::new();
    for item in &program.items {
        match item {
            Item::Fn(f) => {
                decl_map.insert(f.name.clone(), f);
            }
            Item::TypeAlias(ta) => {
                type_aliases.insert(ta.name.clone(), ta);
            }
            Item::Const(c) => {
                global_consts.insert(c.name.clone(), c);
            }
            _ => {}
        }
    }
    let mut results = Vec::new();
    for mf in &mir.functions {
        let Some(fdecl) = decl_map.get(&mf.name).copied() else {
            continue;
        };
        if fdecl.ensures.is_empty()
            && !has_return_refinement(fdecl, &type_aliases)
            && !block_has_loop_spec(&fdecl.body)
            && !fdecl.requires.iter().any(expr_has_loop_spec)
            && !fdecl
                .params
                .iter()
                .any(|p| p.predicate.as_ref().is_some_and(expr_has_loop_spec))
        {
            continue;
        }
        let outcome = verify_single_fn_via_mir(fdecl, mf, &type_aliases, &global_consts);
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

fn is_declared_loop_backedge(
    mf: &MirFunction,
    loop_by_hdr: &BTreeMap<usize, usize>,
    from_bb: usize,
    to_bb: usize,
) -> Option<usize> {
    let &loop_idx = loop_by_hdr.get(&to_bb)?;
    if mf.loops[loop_idx]
        .loop_blocks
        .contains(&BlockId(from_bb as u32))
    {
        Some(loop_idx)
    } else {
        None
    }
}

/// Validates structured `while` loop metadata and computes a topological order of blocks after
/// removing declared loop backedges (`u ∈ loop_blocks -> loop.hdr_bb`). Rejects nested loops,
/// side-effecting loop conditions, missing `decreases`, and any unstructured CFG cycle.
fn topological_order_without_backedges(
    mf: &MirFunction,
) -> Result<(Vec<usize>, BTreeMap<usize, usize>), String> {
    let mut loop_by_hdr: BTreeMap<usize, usize> = BTreeMap::new();
    let mut all_loop_blocks: BTreeSet<BlockId> = BTreeSet::new();
    for (li, lp) in mf.loops.iter().enumerate() {
        if lp.has_nested_loop {
            return Err("nested `while` loop not supported in Milestone-2 MIR verifier".into());
        }
        if lp.cond_has_side_effect_or_exit {
            return Err("`while` condition with side effects or early exit not supported in Milestone-2 MIR verifier".into());
        }
        if lp.decreases.is_none() {
            return Err("`while` loop without explicit `decreases` clause not supported in Milestone-2 MIR verifier".into());
        }
        let hdr_idx = lp.hdr_bb.0 as usize;
        if loop_by_hdr.insert(hdr_idx, li).is_some() {
            return Err("duplicate loop header block in MIR".into());
        }
        for &b in &lp.loop_blocks {
            if !all_loop_blocks.insert(b) {
                return Err("overlapping loop blocks not supported in Milestone-2 MIR verifier".into());
            }
        }
    }

    let n = mf.blocks.len();
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, bb) in mf.blocks.iter().enumerate() {
        for (target, _) in terminator_edges(&bb.term) {
            let ti = target.0 as usize;
            if ti < n {
                if is_declared_loop_backedge(mf, &loop_by_hdr, bi, ti).is_some() {
                    continue;
                }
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
        return Err("unstructured cyclic CFG not supported in Milestone-2 MIR verifier".into());
    }
    Ok((order, loop_by_hdr))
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

fn conjoin_cond(a: &str, b: &str) -> String {
    if a == "true" {
        b.to_string()
    } else if b == "true" {
        a.to_string()
    } else {
        format!("(and {} {})", a, b)
    }
}

fn assert_under_cond(rc: &str, formula: &str) -> String {
    if rc == "true" {
        format!("(assert {})", formula)
    } else {
        format!("(assert (=> {} {}))", rc, formula)
    }
}

/// Lexical scope for contract/predicate encoding.
/// - `AliasDecl` NEVER sees function parameters, preventing capture of global constants in type aliases.
/// - `FnContract` resolves `requires`/`ensures` and inline parameter predicates against entry parameters.
/// - `LoopSpec` resolves `invariant`/`decreases` strictly by lexical `LocalSlot` identity via `entry_var_map`.
#[derive(Clone, Copy)]
enum ContractScope<'a> {
    AliasDecl {
        self_sym: Option<&'a str>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
    FnContract {
        param_sorts: &'a BTreeMap<String, SmtSort>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        allow_result: bool,
        self_sym: Option<&'a str>,
    },
    LoopSpec {
        entry_var_map: &'a BTreeMap<String, String>,
        locals: &'a BTreeMap<String, String>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
}

/// Identifies the exact obligation and expression/instruction site of a division/modulo check
/// so concrete-trace confirmation ONLY confirms a `Refuted` counterexample when the concrete
/// execution faults at the SAME source division site (never at a different loop/expression!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DivOrigin {
    EntryAliasPred(usize),
    EntryInlinePred(usize),
    EntryRequires(usize),
    LoopInvBase { loop_idx: usize, inv_idx: usize },
    LoopInvIter { loop_idx: usize, inv_idx: usize },
    LoopInvStep { loop_idx: usize, inv_idx: usize },
    LoopDecPre { loop_idx: usize },
    LoopDecPost { loop_idx: usize },
    MirInst { bb: usize, inst_idx: usize },
    Ensures,
    ReturnAliasPred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DivCheckSite {
    origin: DivOrigin,
    span_start: usize,
    span_end: usize,
}

struct TaggedDivCheck {
    guard: String,
    lhs: String,
    denom: String,
    site: DivCheckSite,
}

fn tag_contract_divs(
    raw: &[(String, String, String, usize, usize)],
    origin: DivOrigin,
) -> Vec<TaggedDivCheck> {
    raw.iter()
        .map(|(guard, lhs, denom, span_start, span_end)| TaggedDivCheck {
            guard: guard.clone(),
            lhs: lhs.clone(),
            denom: denom.clone(),
            site: DivCheckSite {
                origin,
                span_start: *span_start,
                span_end: *span_end,
            },
        })
        .collect()
}

fn div_site_matches(expected: DivCheckSite, actual: DivCheckSite) -> bool {
    if expected.span_start != actual.span_start || expected.span_end != actual.span_end {
        return false;
    }
    match (expected.origin, actual.origin) {
        (
            DivOrigin::LoopInvIter {
                loop_idx: el,
                inv_idx: ei,
            },
            DivOrigin::LoopInvBase {
                loop_idx: al,
                inv_idx: ai,
            }
            | DivOrigin::LoopInvStep {
                loop_idx: al,
                inv_idx: ai,
            },
        ) => el == al && ei == ai,
        (a, b) => a == b,
    }
}

/// Auxiliary arithmetic safety obligations collected while encoding contract/predicate expressions.
#[derive(Default)]
struct ContractEncodeAcc {
    mul_overflow_checks: Vec<(String, String, String)>,
    div_checks: Vec<(String, String, String, usize, usize)>,
    has_nonlinear: bool,
    visiting_consts: BTreeSet<String>,
}

fn encode_const_decl(
    c: &ConstDecl,
    global_consts: &BTreeMap<String, &ConstDecl>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<String, String> {
    let _ = resolve_milestone1_scalar_type(&c.ty, type_aliases)?;
    if !acc.visiting_consts.insert(c.name.clone()) {
        return Err(format!("cyclic constant `{}` in Milestone-1 MIR verifier", c.name));
    }
    let scope = ContractScope::AliasDecl {
        self_sym: None,
        global_consts,
    };
    let res = encode_contract_expr(&c.value, scope, type_aliases, guard_cond, acc);
    acc.visiting_consts.remove(&c.name);
    res
}

/// Encodes a contract or refinement predicate using the EXACT SAME 64-bit signed two's-complement
/// arithmetic semantics as the MIR body (`wrap64_add`, `wrap64_sub`, `wrap64_neg`, guarded `Mul`
/// no-overflow checks, and guarded `Div`/`Mod` safety checks).
fn encode_contract_expr(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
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
        ExprKind::Ident(s) => match scope {
            ContractScope::AliasDecl { self_sym, global_consts } => {
                if s == "self" {
                    if let Some(ss) = self_sym {
                        return Ok(ss.to_string());
                    }
                    return Err("`self` not bound in this declaration context".into());
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, guard_cond, acc);
                }
                Err(format!(
                    "type-alias predicate references non-constant identifier `{}` outside declaration scope",
                    s
                ))
            }
            ContractScope::FnContract {
                param_sorts,
                global_consts,
                allow_result,
                self_sym,
            } => {
                if s == "self" {
                    if let Some(ss) = self_sym {
                        return Ok(ss.to_string());
                    }
                    return Err("`self` not bound in this contract context".into());
                }
                if s == "result" && allow_result {
                    return Ok("__mir_result".into());
                }
                if param_sorts.contains_key(s) {
                    return Ok(format!("__mir_param_{}", smt_ident(s)));
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, guard_cond, acc);
                }
                Err(format!(
                    "contract references unsupported/unknown identifier `{}`",
                    s
                ))
            }
            ContractScope::LoopSpec {
                entry_var_map,
                locals,
                global_consts,
            } => {
                if let Some(slot) = entry_var_map.get(s) {
                    if let Some(sym) = locals.get(slot) {
                        return Ok(sym.clone());
                    }
                    return Err(format!(
                        "loop specification references local `{}` (slot `{}`) with uninitialized/unsupported value",
                        s, slot
                    ));
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, guard_cond, acc);
                }
                Err(format!(
                    "loop specification references unknown/out-of-scope identifier `{}`",
                    s
                ))
            }
        },
        ExprKind::Unary { op, expr: inner } => {
            let s = encode_contract_expr(inner, scope, type_aliases, guard_cond, acc)?;
            match op {
                UnOp::Neg => Ok(encode_wrap64_neg(&s)),
                UnOp::Not => Ok(format!("(not {})", s)),
                UnOp::BitNot => Err("bitwise not not supported in Milestone-1 MIR verifier".into()),
            }
        }
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => {
                let l = encode_contract_expr(left, scope, type_aliases, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &l);
                let r = encode_contract_expr(right, scope, type_aliases, &rhs_guard, acc)?;
                Ok(format!("(and {} {})", l, r))
            }
            BinOp::Or => {
                let l = encode_contract_expr(left, scope, type_aliases, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &format!("(not {})", l));
                let r = encode_contract_expr(right, scope, type_aliases, &rhs_guard, acc)?;
                Ok(format!("(or {} {})", l, r))
            }
            BinOp::Implies => {
                let l = encode_contract_expr(left, scope, type_aliases, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &l);
                let r = encode_contract_expr(right, scope, type_aliases, &rhs_guard, acc)?;
                Ok(format!("(=> {} {})", l, r))
            }
            _ => {
                let l = encode_contract_expr(left, scope, type_aliases, guard_cond, acc)?;
                let r = encode_contract_expr(right, scope, type_aliases, guard_cond, acc)?;
                match op {
                    BinOp::Add => Ok(encode_wrap64_add(&l, &r)),
                    BinOp::Sub => Ok(encode_wrap64_sub(&l, &r)),
                    BinOp::Mul => {
                        acc.has_nonlinear = true;
                        acc.mul_overflow_checks.push((guard_cond.to_string(), l.clone(), r.clone()));
                        Ok(format!("(* {} {})", l, r))
                    }
                    BinOp::Div => {
                        acc.has_nonlinear = true;
                        acc.div_checks.push((
                            guard_cond.to_string(),
                            l.clone(),
                            r.clone(),
                            e.span.start,
                            e.span.end,
                        ));
                        Ok(encode_smt_tdiv(&l, &r))
                    }
                    BinOp::Mod => {
                        acc.has_nonlinear = true;
                        acc.div_checks.push((
                            guard_cond.to_string(),
                            l.clone(),
                            r.clone(),
                            e.span.start,
                            e.span.end,
                        ));
                        Ok(encode_smt_tmod(&l, &r))
                    }
                    BinOp::Eq => Ok(format!("(= {} {})", l, r)),
                    BinOp::Ne => Ok(format!("(not (= {} {}))", l, r)),
                    BinOp::Lt => Ok(format!("(< {} {})", l, r)),
                    BinOp::Le => Ok(format!("(<= {} {})", l, r)),
                    BinOp::Gt => Ok(format!("(> {} {})", l, r)),
                    BinOp::Ge => Ok(format!("(>= {} {})", l, r)),
                    other => Err(format!(
                        "binary op `{:?}` not supported in Milestone-1 MIR verifier",
                        other
                    )),
                }
            }
        },
        other => Err(format!(
            "contract expr `{:?}` not supported in Milestone-1 MIR verifier",
            other
        )),
    }
}

/// Solves a Milestone-1 SMT query. When nonlinear integer ops (`*`, `/`, `%`) are present and
/// Z3's default `(check-sat)` returns `Unknown` (as observed on Z3 4.13.3 for guarded squares),
/// retries once with the exact equivalence-preserving tactic `(then simplify solve-eqs smt)`
/// under the exact same `:rlimit` and `:smt.random_seed`.
fn solve_mir_smt(script: &str, vars: &BTreeMap<String, SmtSort>, has_nonlinear: bool) -> SmtOutcome {
    let first = solve_raw_smtlib(script, vars);
    if !has_nonlinear {
        return first;
    }
    if let SmtOutcome::Unknown(_) = first {
        if let Some(prefix) = script.trim_end().strip_suffix("(check-sat)") {
            let tactic_script = format!("{}(check-sat-using (then simplify solve-eqs smt))\n", prefix);
            return solve_raw_smtlib(&tactic_script, vars);
        }
    }
    first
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

struct LoopIterState {
    dec_pre_smt: String,
    dec_pre_acc: ContractEncodeAcc,
}

struct LoopBackedge {
    loop_idx: usize,
    back_rc: String,
    post_locals: BTreeMap<String, String>,
}

fn build_smt_prefix(decls: &[String], assertions: &[String], ret_smt_ty: Option<&str>) -> String {
    let mut s = String::from(
        "(set-logic ALL)\n(set-option :rlimit 500000)\n(set-option :smt.random_seed 42)\n",
    );
    for d in decls {
        s.push_str(d);
        s.push('\n');
    }
    if let Some(rty) = ret_smt_ty {
        s.push_str(&format!("(declare-const __mir_result {})\n", rty));
    }
    for a in assertions {
        s.push_str(a);
        s.push('\n');
    }
    s
}

fn clean_mir_model(raw: BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        if let Some(pname) = k.strip_prefix("__mir_param_") {
            out.insert(pname.to_string(), v);
        } else if k == "__mir_result" {
            out.insert("result".to_string(), v);
        } else if let Some(lvar) = k.strip_prefix("__mir_loop_") {
            out.insert(format!("loop_{}", lvar), v);
        }
    }
    out
}

fn parse_smt_model_val(raw: &str, sort: SmtSort) -> Option<MirValue> {
    let t = raw.trim();
    match sort {
        SmtSort::Bool => match t {
            "true" => Some(MirValue::Bool(true)),
            "false" => Some(MirValue::Bool(false)),
            _ => None,
        },
        SmtSort::Int => {
            if let Ok(n) = t.parse::<i64>() {
                return Some(MirValue::Int(n));
            }
            if let Some(inner) = t.strip_prefix("(- ").and_then(|s| s.strip_suffix(')')) {
                let mag = inner.trim().parse::<i128>().ok()?;
                let v = -mag;
                if v >= i64::MIN as i128 && v <= i64::MAX as i128 {
                    return Some(MirValue::Int(v as i64));
                }
            }
            None
        }
        _ => None,
    }
}

fn format_mir_value(v: &MirValue) -> String {
    match v {
        MirValue::Int(n) => n.to_string(),
        MirValue::Bool(b) => b.to_string(),
        MirValue::Float(f) => f.to_string(),
        MirValue::Text(s) => s.clone(),
        MirValue::Unit => "()".to_string(),
    }
}

fn extract_concrete_params(
    fdecl: &FnDecl,
    param_sorts: &BTreeMap<String, SmtSort>,
    raw_model: &BTreeMap<String, String>,
) -> Option<(Vec<MirValue>, BTreeMap<String, MirValue>)> {
    let mut args = Vec::with_capacity(fdecl.params.len());
    let mut by_name = BTreeMap::new();
    for p in &fdecl.params {
        let sort = *param_sorts.get(&p.name)?;
        let sym = format!("__mir_param_{}", smt_ident(&p.name));
        let val = if let Some(raw) = raw_model.get(&sym).or_else(|| raw_model.get(&p.name)) {
            parse_smt_model_val(raw, sort)?
        } else {
            match sort {
                SmtSort::Int => MirValue::Int(0),
                SmtSort::Bool => MirValue::Bool(false),
                _ => return None,
            }
        };
        by_name.insert(p.name.clone(), val.clone());
        args.push(val);
    }
    Some((args, by_name))
}

#[derive(Clone, Copy)]
enum ConcreteScope<'a> {
    FnContract {
        params: &'a BTreeMap<String, MirValue>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        result_val: Option<&'a MirValue>,
        self_val: Option<&'a MirValue>,
    },
    AliasDecl {
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        self_val: &'a MirValue,
    },
    LoopSpec {
        entry_var_map: &'a BTreeMap<String, String>,
        locals: &'a BTreeMap<String, MirValue>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcreteEvalErr {
    DivFault { span_start: usize, span_end: usize },
    Unsupported,
}

fn eval_contract_expr_concrete(
    expr: &Expr,
    scope: ConcreteScope<'_>,
) -> Result<MirValue, ConcreteEvalErr> {
    match &expr.kind {
        ExprKind::Int(n) => Ok(MirValue::Int(*n)),
        ExprKind::Bool(b) => Ok(MirValue::Bool(*b)),
        ExprKind::Ident(name) => match scope {
            ConcreteScope::FnContract {
                params,
                global_consts,
                result_val,
                self_val,
            } => {
                if name == "result" {
                    if let Some(rv) = result_val {
                        return Ok((*rv).clone());
                    }
                }
                if name == "self" {
                    if let Some(sv) = self_val {
                        return Ok((*sv).clone());
                    }
                }
                if let Some(v) = params.get(name) {
                    return Ok(v.clone());
                }
                if let Some(c) = global_consts.get(name) {
                    return eval_contract_expr_concrete(
                        &c.value,
                        ConcreteScope::FnContract {
                            params: &BTreeMap::new(),
                            global_consts,
                            result_val: None,
                            self_val: None,
                        },
                    );
                }
                Err(ConcreteEvalErr::Unsupported)
            }
            ConcreteScope::AliasDecl { global_consts, self_val } => {
                if name == "self" {
                    return Ok(self_val.clone());
                }
                if let Some(c) = global_consts.get(name) {
                    return eval_contract_expr_concrete(
                        &c.value,
                        ConcreteScope::AliasDecl {
                            global_consts,
                            self_val,
                        },
                    );
                }
                Err(ConcreteEvalErr::Unsupported)
            }
            ConcreteScope::LoopSpec {
                entry_var_map,
                locals,
                global_consts,
            } => {
                if let Some(slot) = entry_var_map.get(name) {
                    return locals.get(slot).cloned().ok_or(ConcreteEvalErr::Unsupported);
                }
                if let Some(c) = global_consts.get(name) {
                    return eval_contract_expr_concrete(
                        &c.value,
                        ConcreteScope::FnContract {
                            params: &BTreeMap::new(),
                            global_consts,
                            result_val: None,
                            self_val: None,
                        },
                    );
                }
                Err(ConcreteEvalErr::Unsupported)
            }
        },
        ExprKind::Unary { op, expr: operand } => {
            let v = eval_contract_expr_concrete(operand, scope)?;
            match (op, v) {
                (UnOp::Neg, MirValue::Int(n)) => Ok(MirValue::Int(n.wrapping_neg())),
                (UnOp::Not, MirValue::Bool(b)) => Ok(MirValue::Bool(!b)),
                _ => Err(ConcreteEvalErr::Unsupported),
            }
        }
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => {
                let l = match eval_contract_expr_concrete(left, scope)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                if !l {
                    return Ok(MirValue::Bool(false));
                }
                let r = match eval_contract_expr_concrete(right, scope)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                Ok(MirValue::Bool(r))
            }
            BinOp::Or => {
                let l = match eval_contract_expr_concrete(left, scope)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                if l {
                    return Ok(MirValue::Bool(true));
                }
                let r = match eval_contract_expr_concrete(right, scope)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                Ok(MirValue::Bool(r))
            }
            BinOp::Implies => {
                let l = match eval_contract_expr_concrete(left, scope)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                if !l {
                    return Ok(MirValue::Bool(true));
                }
                let r = match eval_contract_expr_concrete(right, scope)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                Ok(MirValue::Bool(r))
            }
            _ => {
                let lv = eval_contract_expr_concrete(left, scope)?;
                let rv = eval_contract_expr_concrete(right, scope)?;
                match (op, lv, rv) {
                    (BinOp::Add, MirValue::Int(a), MirValue::Int(b)) => {
                        Ok(MirValue::Int(a.wrapping_add(b)))
                    }
                    (BinOp::Sub, MirValue::Int(a), MirValue::Int(b)) => {
                        Ok(MirValue::Int(a.wrapping_sub(b)))
                    }
                    (BinOp::Mul, MirValue::Int(a), MirValue::Int(b)) => {
                        Ok(MirValue::Int(a.wrapping_mul(b)))
                    }
                    (BinOp::Div, MirValue::Int(a), MirValue::Int(b)) => {
                        if b == 0 || (a == i64::MIN && b == -1) {
                            Err(ConcreteEvalErr::DivFault {
                                span_start: expr.span.start,
                                span_end: expr.span.end,
                            })
                        } else {
                            Ok(MirValue::Int(a / b))
                        }
                    }
                    (BinOp::Mod, MirValue::Int(a), MirValue::Int(b)) => {
                        if b == 0 || (a == i64::MIN && b == -1) {
                            Err(ConcreteEvalErr::DivFault {
                                span_start: expr.span.start,
                                span_end: expr.span.end,
                            })
                        } else {
                            Ok(MirValue::Int(a % b))
                        }
                    }
                    (BinOp::Eq, MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a == b)),
                    (BinOp::Eq, MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a == b)),
                    (BinOp::Ne, MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a != b)),
                    (BinOp::Ne, MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a != b)),
                    (BinOp::Lt, MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a < b)),
                    (BinOp::Le, MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a <= b)),
                    (BinOp::Gt, MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a > b)),
                    (BinOp::Ge, MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a >= b)),
                    _ => Err(ConcreteEvalErr::Unsupported),
                }
            }
        },
        ExprKind::If { cond, then_block, else_branch } => {
            if !then_block.stmts.is_empty() {
                return Err(ConcreteEvalErr::Unsupported);
            }
            let c = match eval_contract_expr_concrete(cond, scope)? {
                MirValue::Bool(b) => b,
                _ => return Err(ConcreteEvalErr::Unsupported),
            };
            if c {
                let tail = then_block.tail.as_deref().ok_or(ConcreteEvalErr::Unsupported)?;
                eval_contract_expr_concrete(tail, scope)
            } else {
                let eb = else_branch.as_deref().ok_or(ConcreteEvalErr::Unsupported)?;
                eval_contract_expr_concrete(eb, scope)
            }
        }
        ExprKind::Block(b) if b.stmts.is_empty() => {
            let tail = b.tail.as_deref().ok_or(ConcreteEvalErr::Unsupported)?;
            eval_contract_expr_concrete(tail, scope)
        }
        _ => Err(ConcreteEvalErr::Unsupported),
    }
}

#[derive(Debug)]
enum ConcreteTraceOutcome {
    Returned(MirValue),
    DivFault(DivCheckSite),
    LoopBaseFailed { loop_idx: usize, inv_idx: usize },
    DecreasesNonNegFailed { loop_idx: usize },
    DecreasesStrictFailed { loop_idx: usize },
    LoopStepFailed { loop_idx: usize, inv_idx: usize },
    Aborted,
}

/// Executes a Milestone-2 MIR function concretely with loop-specification monitoring so any
/// reported `MirVerifyOutcome::Refuted` counterexample on a loop-bearing function is confirmed
/// to correspond to an actual reachable execution (never an unreachable widened loop state).
fn run_concrete_mir_trace(
    mf: &MirFunction,
    loop_by_hdr: &BTreeMap<usize, usize>,
    args: &[MirValue],
    global_consts: &BTreeMap<String, &ConstDecl>,
    max_steps: usize,
) -> ConcreteTraceOutcome {
    if mf.params.len() != args.len() {
        return ConcreteTraceOutcome::Aborted;
    }
    let mut locals: BTreeMap<String, MirValue> = BTreeMap::new();
    for ((pname, _), aval) in mf.params.iter().zip(args.iter()) {
        locals.insert(pname.clone(), aval.clone());
    }
    let mut vals: BTreeMap<MirVal, MirValue> = BTreeMap::new();
    let mut cur_bb = 0usize;
    let mut prev_bb: Option<usize> = None;
    let mut active_loop_dec: Option<(usize, Result<i64, ConcreteEvalErr>)> = None;
    let mut steps = 0usize;

    loop {
        if steps >= max_steps {
            return ConcreteTraceOutcome::Aborted;
        }
        steps += 1;

        if let Some(&loop_idx) = loop_by_hdr.get(&cur_bb) {
            let lp = &mf.loops[loop_idx];
            let is_backedge = prev_bb.is_some_and(|p| {
                lp.loop_blocks.contains(&BlockId(p as u32))
            });
            let lscope = ConcreteScope::LoopSpec {
                entry_var_map: &lp.entry_var_map,
                locals: &locals,
                global_consts,
            };
            if !is_backedge {
                for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
                    match eval_contract_expr_concrete(inv_expr, lscope) {
                        Ok(MirValue::Bool(true)) => {}
                        Ok(MirValue::Bool(false)) => {
                            return ConcreteTraceOutcome::LoopBaseFailed { loop_idx, inv_idx };
                        }
                        Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                            return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                origin: DivOrigin::LoopInvBase { loop_idx, inv_idx },
                                span_start,
                                span_end,
                            });
                        }
                        _ => return ConcreteTraceOutcome::Aborted,
                    }
                }
            } else {
                if let Some((al, prev_dec_res)) = active_loop_dec {
                    if al == loop_idx {
                        let prev_dec = match prev_dec_res {
                            Ok(d) => d,
                            Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                                return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                    origin: DivOrigin::LoopDecPre { loop_idx },
                                    span_start,
                                    span_end,
                                });
                            }
                            Err(ConcreteEvalErr::Unsupported) => {
                                return ConcreteTraceOutcome::Aborted;
                            }
                        };
                        if prev_dec < 0 {
                            return ConcreteTraceOutcome::DecreasesNonNegFailed { loop_idx };
                        }
                        let Some(dec_expr) = &lp.decreases else {
                            return ConcreteTraceOutcome::Aborted;
                        };
                        let post_dec = match eval_contract_expr_concrete(dec_expr, lscope) {
                            Ok(MirValue::Int(d)) => d,
                            Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                                return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                    origin: DivOrigin::LoopDecPost { loop_idx },
                                    span_start,
                                    span_end,
                                });
                            }
                            _ => return ConcreteTraceOutcome::Aborted,
                        };
                        if !(post_dec < prev_dec) {
                            return ConcreteTraceOutcome::DecreasesStrictFailed { loop_idx };
                        }
                    }
                }
                for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
                    match eval_contract_expr_concrete(inv_expr, lscope) {
                        Ok(MirValue::Bool(true)) => {}
                        Ok(MirValue::Bool(false)) => {
                            return ConcreteTraceOutcome::LoopStepFailed { loop_idx, inv_idx };
                        }
                        Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                            return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                origin: DivOrigin::LoopInvStep { loop_idx, inv_idx },
                                span_start,
                                span_end,
                            });
                        }
                        _ => return ConcreteTraceOutcome::Aborted,
                    }
                }
            }
            if let Some(dec_expr) = &lp.decreases {
                let dec_res = match eval_contract_expr_concrete(dec_expr, lscope) {
                    Ok(MirValue::Int(d)) => Ok(d),
                    Err(e @ ConcreteEvalErr::DivFault { .. }) => Err(e),
                    _ => Err(ConcreteEvalErr::Unsupported),
                };
                active_loop_dec = Some((loop_idx, dec_res));
            } else {
                active_loop_dec = None;
            }
        }

        let Some(bb) = mf.blocks.get(cur_bb) else {
            return ConcreteTraceOutcome::Aborted;
        };
        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    vals.insert(*dst, MirValue::Int(*val));
                }
                MirInst::ConstBool { dst, val } => {
                    vals.insert(*dst, MirValue::Bool(*val));
                }
                MirInst::ConstUnit { dst } => {
                    vals.insert(*dst, MirValue::Unit);
                }
                MirInst::RcMove { .. } => {}
                MirInst::LoadLocal { dst, name, .. } => {
                    let Some(v) = locals.get(name).cloned() else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    vals.insert(*dst, v);
                }
                MirInst::StoreLocal { name, val } => {
                    let Some(v) = vals.get(val).cloned() else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    locals.insert(name.clone(), v);
                }
                MirInst::UnaryOp { dst, op, operand, .. } => {
                    let Some(ov) = vals.get(operand).cloned() else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    let res = match (op.as_str(), ov) {
                        ("Neg", MirValue::Int(n)) => MirValue::Int(n.wrapping_neg()),
                        ("Not", MirValue::Bool(b)) => MirValue::Bool(!b),
                        _ => return ConcreteTraceOutcome::Aborted,
                    };
                    vals.insert(*dst, res);
                }
                MirInst::BinOp { dst, op, lhs, rhs, .. } => {
                    let (Some(lv), Some(rv)) = (vals.get(lhs).cloned(), vals.get(rhs).cloned()) else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    let res = match (op.as_str(), lv, rv) {
                        ("Add", MirValue::Int(a), MirValue::Int(b)) => MirValue::Int(a.wrapping_add(b)),
                        ("Sub", MirValue::Int(a), MirValue::Int(b)) => MirValue::Int(a.wrapping_sub(b)),
                        ("Mul", MirValue::Int(a), MirValue::Int(b)) => MirValue::Int(a.wrapping_mul(b)),
                        ("Div", MirValue::Int(a), MirValue::Int(b)) => {
                            if b == 0 || (a == i64::MIN && b == -1) {
                                return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                    origin: DivOrigin::MirInst { bb: cur_bb, inst_idx },
                                    span_start: 0,
                                    span_end: 0,
                                });
                            }
                            MirValue::Int(a / b)
                        }
                        ("Mod", MirValue::Int(a), MirValue::Int(b)) => {
                            if b == 0 || (a == i64::MIN && b == -1) {
                                return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                    origin: DivOrigin::MirInst { bb: cur_bb, inst_idx },
                                    span_start: 0,
                                    span_end: 0,
                                });
                            }
                            MirValue::Int(a % b)
                        }
                        ("Eq", MirValue::Int(a), MirValue::Int(b)) => MirValue::Bool(a == b),
                        ("Eq", MirValue::Bool(a), MirValue::Bool(b)) => MirValue::Bool(a == b),
                        ("Ne", MirValue::Int(a), MirValue::Int(b)) => MirValue::Bool(a != b),
                        ("Ne", MirValue::Bool(a), MirValue::Bool(b)) => MirValue::Bool(a != b),
                        ("Lt", MirValue::Int(a), MirValue::Int(b)) => MirValue::Bool(a < b),
                        ("Le", MirValue::Int(a), MirValue::Int(b)) => MirValue::Bool(a <= b),
                        ("Gt", MirValue::Int(a), MirValue::Int(b)) => MirValue::Bool(a > b),
                        ("Ge", MirValue::Int(a), MirValue::Int(b)) => MirValue::Bool(a >= b),
                        ("And", MirValue::Bool(a), MirValue::Bool(b)) => MirValue::Bool(a && b),
                        ("Or", MirValue::Bool(a), MirValue::Bool(b)) => MirValue::Bool(a || b),
                        ("Implies", MirValue::Bool(a), MirValue::Bool(b)) => MirValue::Bool(!a || b),
                        _ => return ConcreteTraceOutcome::Aborted,
                    };
                    vals.insert(*dst, res);
                }
                _ => return ConcreteTraceOutcome::Aborted,
            }
        }

        let (next_bb, next_args) = match &bb.term {
            MirTerminator::Jump { target, args } => (*target, args.as_slice()),
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let Some(MirValue::Bool(b)) = vals.get(cond) else {
                    return ConcreteTraceOutcome::Aborted;
                };
                if *b {
                    (*then_bb, then_args.as_slice())
                } else {
                    (*else_bb, else_args.as_slice())
                }
            }
            MirTerminator::Return(rv) => {
                let ret = match rv {
                    Some(v) => match vals.get(v).cloned() {
                        Some(x) => x,
                        None => return ConcreteTraceOutcome::Aborted,
                    },
                    None => MirValue::Unit,
                };
                return ConcreteTraceOutcome::Returned(ret);
            }
            MirTerminator::Unreachable => return ConcreteTraceOutcome::Aborted,
        };
        let Some(tbb) = mf.blocks.get(next_bb.0 as usize) else {
            return ConcreteTraceOutcome::Aborted;
        };
        if tbb.params.len() != next_args.len() {
            return ConcreteTraceOutcome::Aborted;
        }
        let mut bound = Vec::with_capacity(next_args.len());
        for (bp, av) in tbb.params.iter().zip(next_args.iter()) {
            let Some(v) = vals.get(av).cloned() else {
                return ConcreteTraceOutcome::Aborted;
            };
            bound.push((bp.val, v));
        }
        for (dst, v) in bound {
            vals.insert(dst, v);
        }
        prev_bb = Some(cur_bb);
        cur_bb = next_bb.0 as usize;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ConcretePrecondStatus {
    Satisfied,
    DivFaults(Vec<DivCheckSite>),
    Violated,
}

fn concrete_entry_preconditions_status(
    fdecl: &FnDecl,
    param_map: &BTreeMap<String, MirValue>,
    alias_param_preds: &[(String, Expr)],
    inline_param_preds: &[(String, Expr)],
    global_consts: &BTreeMap<String, &ConstDecl>,
) -> ConcretePrecondStatus {
    let mut param_by_sym: BTreeMap<String, &MirValue> = BTreeMap::new();
    for p in &fdecl.params {
        let sym = format!("__mir_param_{}", smt_ident(&p.name));
        if let Some(v) = param_map.get(&p.name) {
            param_by_sym.insert(sym, v);
        }
    }
    let mut faults: Vec<DivCheckSite> = Vec::new();
    for (idx, (psym, pred)) in alias_param_preds.iter().enumerate() {
        let Some(sv) = param_by_sym.get(psym) else {
            return ConcretePrecondStatus::Violated;
        };
        match eval_contract_expr_concrete(
            pred,
            ConcreteScope::AliasDecl {
                global_consts,
                self_val: sv,
            },
        ) {
            Ok(MirValue::Bool(true)) => {}
            Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                faults.push(DivCheckSite {
                    origin: DivOrigin::EntryAliasPred(idx),
                    span_start,
                    span_end,
                });
            }
            _ => return ConcretePrecondStatus::Violated,
        }
    }
    for (idx, (psym, pred)) in inline_param_preds.iter().enumerate() {
        let Some(sv) = param_by_sym.get(psym) else {
            return ConcretePrecondStatus::Violated;
        };
        match eval_contract_expr_concrete(
            pred,
            ConcreteScope::FnContract {
                params: param_map,
                global_consts,
                result_val: None,
                self_val: Some(sv),
            },
        ) {
            Ok(MirValue::Bool(true)) => {}
            Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                faults.push(DivCheckSite {
                    origin: DivOrigin::EntryInlinePred(idx),
                    span_start,
                    span_end,
                });
            }
            _ => return ConcretePrecondStatus::Violated,
        }
    }
    for (idx, req) in fdecl.requires.iter().enumerate() {
        match eval_contract_expr_concrete(
            req,
            ConcreteScope::FnContract {
                params: param_map,
                global_consts,
                result_val: None,
                self_val: None,
            },
        ) {
            Ok(MirValue::Bool(true)) => {}
            Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                faults.push(DivCheckSite {
                    origin: DivOrigin::EntryRequires(idx),
                    span_start,
                    span_end,
                });
            }
            _ => return ConcretePrecondStatus::Violated,
        }
    }
    if !faults.is_empty() {
        ConcretePrecondStatus::DivFaults(faults)
    } else {
        ConcretePrecondStatus::Satisfied
    }
}

fn concrete_param_counterexample(
    param_map: &BTreeMap<String, MirValue>,
    actual_ret: Option<&MirValue>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in param_map {
        out.insert(k.clone(), format_mir_value(v));
    }
    if let Some(rv) = actual_ret {
        out.insert("result".to_string(), format_mir_value(rv));
    }
    out
}

#[derive(Clone, Copy)]
enum ConcreteGoalCheck<'a> {
    DivSafety(DivCheckSite),
    EnsuresDivSafety { expr: &'a Expr, site: DivCheckSite },
    ReturnAliasDivSafety { pred: &'a Expr, site: DivCheckSite },
    LoopBase { loop_idx: usize, inv_idx: usize },
    DecreasesNonNeg { loop_idx: usize },
    DecreasesStrict { loop_idx: usize },
    LoopStep { loop_idx: usize, inv_idx: usize },
    Ensures(&'a Expr),
    ReturnAliasPred(&'a Expr),
}

#[allow(clippy::too_many_arguments)]
fn confirm_or_unknown_with_loops(
    clause: String,
    raw_model: BTreeMap<String, String>,
    check: ConcreteGoalCheck<'_>,
    fdecl: &FnDecl,
    mf: &MirFunction,
    loop_by_hdr: &BTreeMap<usize, usize>,
    param_sorts: &BTreeMap<String, SmtSort>,
    alias_param_preds: &[(String, Expr)],
    inline_param_preds: &[(String, Expr)],
    global_consts: &BTreeMap<String, &ConstDecl>,
) -> MirVerifyOutcome {
    let Some((args, param_map)) = extract_concrete_params(fdecl, param_sorts, &raw_model) else {
        return MirVerifyOutcome::Unknown(format!(
            "{} could not be proved from loop invariant (concrete input extraction failed)",
            clause
        ));
    };
    match concrete_entry_preconditions_status(
        fdecl,
        &param_map,
        alias_param_preds,
        inline_param_preds,
        global_consts,
    ) {
        ConcretePrecondStatus::Satisfied => {}
        ConcretePrecondStatus::DivFaults(faults) => {
            if let ConcreteGoalCheck::DivSafety(expected_site) = check {
                if faults.iter().any(|&actual| div_site_matches(expected_site, actual)) {
                    return MirVerifyOutcome::Refuted {
                        clause,
                        counterexample: concrete_param_counterexample(&param_map, None),
                    };
                }
            }
            return MirVerifyOutcome::Unknown(format!(
                "{} could not be proved from loop invariant (entry precondition division fault at different site)",
                clause
            ));
        }
        ConcretePrecondStatus::Violated => {
            return MirVerifyOutcome::Unknown(format!(
                "{} could not be proved from loop invariant (model does not satisfy entry preconditions)",
                clause
            ));
        }
    }
    let trace = run_concrete_mir_trace(mf, loop_by_hdr, &args, global_consts, 200_000);
    match (check, trace) {
        (ConcreteGoalCheck::DivSafety(expected_site), ConcreteTraceOutcome::DivFault(actual_site))
            if div_site_matches(expected_site, actual_site) =>
        {
            MirVerifyOutcome::Refuted {
                clause,
                counterexample: concrete_param_counterexample(&param_map, None),
            }
        }
        (
            ConcreteGoalCheck::EnsuresDivSafety { expr, site },
            ConcreteTraceOutcome::Returned(actual_ret),
        ) => {
            let scope = ConcreteScope::FnContract {
                params: &param_map,
                global_consts,
                result_val: Some(&actual_ret),
                self_val: None,
            };
            if eval_contract_expr_concrete(expr, scope)
                == Err(ConcreteEvalErr::DivFault {
                    span_start: site.span_start,
                    span_end: site.span_end,
                })
            {
                MirVerifyOutcome::Refuted {
                    clause,
                    counterexample: concrete_param_counterexample(&param_map, Some(&actual_ret)),
                }
            } else {
                MirVerifyOutcome::Unknown(format!(
                    "{} could not be proved from loop invariant (concrete execution did not fault at same site)",
                    clause
                ))
            }
        }
        (
            ConcreteGoalCheck::ReturnAliasDivSafety { pred, site },
            ConcreteTraceOutcome::Returned(actual_ret),
        ) => {
            let scope = ConcreteScope::AliasDecl {
                global_consts,
                self_val: &actual_ret,
            };
            if eval_contract_expr_concrete(pred, scope)
                == Err(ConcreteEvalErr::DivFault {
                    span_start: site.span_start,
                    span_end: site.span_end,
                })
            {
                MirVerifyOutcome::Refuted {
                    clause,
                    counterexample: concrete_param_counterexample(&param_map, Some(&actual_ret)),
                }
            } else {
                MirVerifyOutcome::Unknown(format!(
                    "{} could not be proved from loop invariant (concrete execution did not fault at same site)",
                    clause
                ))
            }
        }
        (
            ConcreteGoalCheck::LoopBase { loop_idx, inv_idx },
            ConcreteTraceOutcome::LoopBaseFailed {
                loop_idx: fl,
                inv_idx: fi,
            },
        ) if fl == loop_idx && fi == inv_idx => MirVerifyOutcome::Refuted {
            clause,
            counterexample: concrete_param_counterexample(&param_map, None),
        },
        (
            ConcreteGoalCheck::DecreasesNonNeg { loop_idx },
            ConcreteTraceOutcome::DecreasesNonNegFailed { loop_idx: fl },
        ) if fl == loop_idx => MirVerifyOutcome::Refuted {
            clause,
            counterexample: concrete_param_counterexample(&param_map, None),
        },
        (
            ConcreteGoalCheck::DecreasesStrict { loop_idx },
            ConcreteTraceOutcome::DecreasesStrictFailed { loop_idx: fl },
        ) if fl == loop_idx => MirVerifyOutcome::Refuted {
            clause,
            counterexample: concrete_param_counterexample(&param_map, None),
        },
        (
            ConcreteGoalCheck::LoopStep { loop_idx, inv_idx },
            ConcreteTraceOutcome::LoopStepFailed {
                loop_idx: fl,
                inv_idx: fi,
            },
        ) if fl == loop_idx && fi == inv_idx => MirVerifyOutcome::Refuted {
            clause,
            counterexample: concrete_param_counterexample(&param_map, None),
        },
        (ConcreteGoalCheck::Ensures(expr), ConcreteTraceOutcome::Returned(actual_ret)) => {
            let scope = ConcreteScope::FnContract {
                params: &param_map,
                global_consts,
                result_val: Some(&actual_ret),
                self_val: None,
            };
            if eval_contract_expr_concrete(expr, scope) == Ok(MirValue::Bool(false)) {
                MirVerifyOutcome::Refuted {
                    clause,
                    counterexample: concrete_param_counterexample(&param_map, Some(&actual_ret)),
                }
            } else {
                MirVerifyOutcome::Unknown(format!(
                    "{} could not be proved from loop invariant (concrete execution satisfied contract)",
                    clause
                ))
            }
        }
        (ConcreteGoalCheck::ReturnAliasPred(pred), ConcreteTraceOutcome::Returned(actual_ret)) => {
            let scope = ConcreteScope::AliasDecl {
                global_consts,
                self_val: &actual_ret,
            };
            if eval_contract_expr_concrete(pred, scope) == Ok(MirValue::Bool(false)) {
                MirVerifyOutcome::Refuted {
                    clause,
                    counterexample: concrete_param_counterexample(&param_map, Some(&actual_ret)),
                }
            } else {
                MirVerifyOutcome::Unknown(format!(
                    "{} could not be proved from loop invariant (concrete execution satisfied refinement)",
                    clause
                ))
            }
        }
        _ => MirVerifyOutcome::Unknown(format!(
            "{} could not be proved from loop invariant (solver model not confirmed on concrete execution)",
            clause
        )),
    }
}

/// Symbolically evaluates a `while` loop's pure `cond_blocks` DAG on `entry_locals` under
/// `entry_rc`, returning `(enter_rc, zero_exit_rc)`:
/// - `enter_rc` holds iff control enters the loop body for iteration 1 (`entry_rc && cond(entry)`).
/// - `zero_exit_rc` holds iff control skips the loop in 0 iterations (`entry_rc && !cond(entry)`),
///   preserving exact `entry_locals` on the exit edge!
#[allow(clippy::too_many_arguments)]
fn eval_loop_entry_cond_smt(
    mf: &MirFunction,
    lp: &MirLoopInfo,
    loop_idx: usize,
    topo: &[usize],
    entry_rc: &str,
    entry_locals: &BTreeMap<String, String>,
    outer_val_smt: &BTreeMap<MirVal, String>,
    outer_val_sorts: &BTreeMap<MirVal, (&'static str, SmtSort)>,
    local_sorts: &BTreeMap<String, (&'static str, SmtSort)>,
    decls: &mut Vec<String>,
    assertions: &mut Vec<String>,
    div_checks: &mut Vec<TaggedDivCheck>,
    mul_overflow_checks: &mut Vec<(String, String, String)>,
    has_nonlinear: &mut bool,
) -> Result<(String, String), String> {
    let hdr_idx = lp.hdr_bb.0 as usize;
    let body_idx = lp.body_bb.map(|b| b.0 as usize);
    let exit_idx = lp.exit_bb.map(|b| b.0 as usize);
    let cond_topo: Vec<usize> = topo
        .iter()
        .copied()
        .filter(|&bi| lp.cond_blocks.contains(&BlockId(bi as u32)))
        .collect();
    if cond_topo.is_empty() || cond_topo[0] != hdr_idx {
        return Err("malformed loop condition CFG".into());
    }

    let mut sub_incoming: BTreeMap<usize, Vec<IncomingEdge>> = BTreeMap::new();
    let mut sub_val_smt: BTreeMap<MirVal, String> = outer_val_smt.clone();
    let mut sub_val_sorts: BTreeMap<MirVal, (&'static str, SmtSort)> = outer_val_sorts.clone();
    let mut sub_local_sorts: BTreeMap<String, (&'static str, SmtSort)> = local_sorts.clone();
    let mut enter_conds: Vec<String> = Vec::new();
    let mut zero_exit_conds: Vec<String> = Vec::new();
    let mut sub_merge_counter = 0usize;

    for &bi in &cond_topo {
        let bb = &mf.blocks[bi];
        let (rc, mut cur_locals) = if bi == hdr_idx {
            (entry_rc.to_string(), entry_locals.clone())
        } else {
            let Some(edges) = sub_incoming.get(&bi) else {
                continue;
            };
            if edges.is_empty() {
                continue;
            }
            let rc_sym = format!("__mir_le_{}_rc_{}", loop_idx, bi);
            let rc_expr = if edges.len() == 1 {
                edges[0].edge_cond.clone()
            } else {
                let parts: Vec<&str> = edges.iter().map(|e| e.edge_cond.as_str()).collect();
                format!("(or {})", parts.join(" "))
            };
            decls.push(format!("(declare-const {} Bool)", rc_sym));
            assertions.push(format!("(assert (= {} {}))", rc_sym, rc_expr));

            for (pi, bp) in bb.params.iter().enumerate() {
                let (smt_ty, sort) = mir_ty_to_smt_sort(bp.ty)?;
                let vsym = format!("__mir_le_{}_v_{}", loop_idx, bp.val.0);
                decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                let pairs: Vec<(&str, &str)> = edges
                    .iter()
                    .map(|e| (e.edge_cond.as_str(), e.args[pi].as_str()))
                    .collect();
                let merged = build_ite_chain(&pairs);
                assertions.push(assert_under_cond(&rc_sym, &format!("(= {} {})", vsym, merged)));
                sub_val_smt.insert(bp.val, vsym);
                sub_val_sorts.insert(bp.val, (smt_ty, sort));
            }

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
                    let Some(&(smt_ty, _)) = sub_local_sorts.get(&slot) else {
                        return Err(format!("local slot `{}` has unsupported MIR type", slot));
                    };
                    let msym = format!("__mir_le_{}_slot_{}_{}", loop_idx, bi, sub_merge_counter);
                    sub_merge_counter += 1;
                    decls.push(format!("(declare-const {} {})", msym, smt_ty));
                    let pairs: Vec<(&str, &str)> = edges
                        .iter()
                        .map(|e| (e.edge_cond.as_str(), e.locals[&slot].as_str()))
                        .collect();
                    let merged = build_ite_chain(&pairs);
                    assertions.push(assert_under_cond(&rc_sym, &format!("(= {} {})", msym, merged)));
                    merged_locals.insert(slot, msym);
                }
            }
            (rc_sym, merged_locals)
        };

        for (inst_idx, inst) in bb.insts.iter().enumerate() {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    let lit = if *val < 0 {
                        format!("(- {})", -(*val as i128))
                    } else {
                        val.to_string()
                    };
                    sub_val_smt.insert(*dst, lit);
                    sub_val_sorts.insert(*dst, ("Int", SmtSort::Int));
                }
                MirInst::ConstBool { dst, val } => {
                    sub_val_smt.insert(*dst, if *val { "true".into() } else { "false".into() });
                    sub_val_sorts.insert(*dst, ("Bool", SmtSort::Bool));
                }
                MirInst::ConstUnit { .. } | MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. } => return Err(reason.clone()),
                MirInst::LoadLocal { dst, name, ty, .. } => {
                    let Some(cur) = cur_locals.get(name).cloned() else {
                        return Err(format!("load of uninitialized/external local `{}` in loop cond", name));
                    };
                    let pair = mir_ty_to_smt_sort(*ty)?;
                    sub_val_smt.insert(*dst, cur);
                    sub_val_sorts.insert(*dst, pair);
                }
                MirInst::StoreLocal { name, val } => {
                    let Some(v) = sub_val_smt.get(val).cloned() else {
                        return Err(format!("store of unsupported value %{} in loop cond", val.0));
                    };
                    if let Some(&pair) = sub_val_sorts.get(val) {
                        sub_local_sorts.entry(name.clone()).or_insert(pair);
                    }
                    cur_locals.insert(name.clone(), v);
                }
                MirInst::UnaryOp { dst, op, operand, ty } => {
                    let Some(ov) = sub_val_smt.get(operand) else {
                        return Err("missing unary operand in loop cond".into());
                    };
                    let (smt_ty, sort) = mir_ty_to_smt_sort(*ty)?;
                    let expr_s = match op.as_str() {
                        "Neg" => encode_wrap64_neg(ov),
                        "Not" => format!("(not {})", ov),
                        other => return Err(format!("unary op `{}` not supported in loop cond", other)),
                    };
                    let vsym = format!("__mir_le_{}_v_{}", loop_idx, dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                    assertions.push(assert_under_cond(&rc, &format!("(= {} {})", vsym, expr_s)));
                    sub_val_smt.insert(*dst, vsym);
                    sub_val_sorts.insert(*dst, (smt_ty, sort));
                }
                MirInst::BinOp { dst, op, lhs, rhs, ty, .. } => {
                    let (Some(lv), Some(rv)) = (sub_val_smt.get(lhs), sub_val_smt.get(rhs)) else {
                        return Err("missing binop operand in loop cond".into());
                    };
                    let (smt_ty, sort) = mir_ty_to_smt_sort(*ty)?;
                    let expr_s = match op.as_str() {
                        "Add" => encode_wrap64_add(lv, rv),
                        "Sub" => encode_wrap64_sub(lv, rv),
                        "Mul" => {
                            *has_nonlinear = true;
                            mul_overflow_checks.push((rc.clone(), lv.clone(), rv.clone()));
                            format!("(* {} {})", lv, rv)
                        }
                        "Div" => {
                            *has_nonlinear = true;
                            div_checks.push(TaggedDivCheck {
                                guard: rc.clone(),
                                lhs: lv.clone(),
                                denom: rv.clone(),
                                site: DivCheckSite {
                                    origin: DivOrigin::MirInst { bb: bi, inst_idx },
                                    span_start: 0,
                                    span_end: 0,
                                },
                            });
                            encode_smt_tdiv(lv, rv)
                        }
                        "Mod" => {
                            *has_nonlinear = true;
                            div_checks.push(TaggedDivCheck {
                                guard: rc.clone(),
                                lhs: lv.clone(),
                                denom: rv.clone(),
                                site: DivCheckSite {
                                    origin: DivOrigin::MirInst { bb: bi, inst_idx },
                                    span_start: 0,
                                    span_end: 0,
                                },
                            });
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
                        other => return Err(format!("binary op `{}` not supported in loop cond", other)),
                    };
                    let vsym = format!("__mir_le_{}_v_{}", loop_idx, dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                    assertions.push(assert_under_cond(&rc, &format!("(= {} {})", vsym, expr_s)));
                    sub_val_smt.insert(*dst, vsym);
                    sub_val_sorts.insert(*dst, (smt_ty, sort));
                }
                other => {
                    return Err(format!("MIR instruction `{:?}` not supported in loop cond", other));
                }
            }
        }

        let mut dispatch_edge = |target: BlockId, edge_cond: String, args: &[MirVal], locs: BTreeMap<String, String>| -> Result<(), String> {
            let ti = target.0 as usize;
            if Some(ti) == body_idx {
                enter_conds.push(edge_cond);
                Ok(())
            } else if Some(ti) == exit_idx {
                zero_exit_conds.push(edge_cond);
                Ok(())
            } else if lp.cond_blocks.contains(&target) {
                let mut eargs = Vec::with_capacity(args.len());
                for a in args {
                    let s = sub_val_smt
                        .get(a)
                        .cloned()
                        .ok_or_else(|| format!("missing edge arg %{} in loop cond", a.0))?;
                    eargs.push(s);
                }
                sub_incoming.entry(ti).or_default().push(IncomingEdge {
                    edge_cond,
                    args: eargs,
                    locals: locs,
                });
                Ok(())
            } else {
                Err("loop condition transfers control outside loop header/body/exit".into())
            }
        };

        match &bb.term {
            MirTerminator::Jump { target, args } => {
                dispatch_edge(*target, rc, args, cur_locals)?;
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cs = sub_val_smt
                    .get(cond)
                    .cloned()
                    .ok_or_else(|| "missing branch cond in loop cond".to_string())?;
                let then_cond = conjoin_cond(&rc, &cs);
                let else_cond = conjoin_cond(&rc, &format!("(not {})", cs));
                dispatch_edge(*then_bb, then_cond, then_args, cur_locals.clone())?;
                dispatch_edge(*else_bb, else_cond, else_args, cur_locals)?;
            }
            MirTerminator::Return(_) | MirTerminator::Unreachable => {
                return Err("loop condition exits function prematurely".into());
            }
        }
    }

    let enter_sym = format!("__mir_lenter_{}", loop_idx);
    let enter_expr = match enter_conds.len() {
        0 => "false".to_string(),
        1 => enter_conds[0].clone(),
        _ => format!("(or {})", enter_conds.join(" ")),
    };
    decls.push(format!("(declare-const {} Bool)", enter_sym));
    assertions.push(format!("(assert (= {} {}))", enter_sym, enter_expr));

    let zero_sym = format!("__mir_lzero_{}", loop_idx);
    let zero_expr = match zero_exit_conds.len() {
        0 => "false".to_string(),
        1 => zero_exit_conds[0].clone(),
        _ => format!("(or {})", zero_exit_conds.join(" ")),
    };
    decls.push(format!("(declare-const {} Bool)", zero_sym));
    assertions.push(format!("(assert (= {} {}))", zero_sym, zero_expr));

    Ok((enter_sym, zero_sym))
}

fn discharge_div_checks(
    prefix: &str,
    checks: &[TaggedDivCheck],
    extra_guard: Option<&str>,
    ctx_label: &str,
    vars: &BTreeMap<String, SmtSort>,
) -> Option<(MirVerifyOutcome, DivCheckSite)> {
    for chk in checks {
        let cond = match extra_guard {
            Some(eg) => conjoin_cond(eg, &chk.guard),
            None => chk.guard.clone(),
        };
        let mut script = prefix.to_string();
        if cond != "true" {
            script.push_str(&format!("(assert {})\n", cond));
        }
        script.push_str(&format!(
            "(assert (or (= {} 0) (and (= {} {}) (= {} (- 1)))))\n(check-sat)\n",
            chk.denom, chk.lhs, I64_MIN_SMT, chk.denom
        ));
        match solve_mir_smt(&script, vars, true) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(m) => {
                return Some((
                    MirVerifyOutcome::Refuted {
                        clause: format!(
                            "division safety in {} ({} != 0 && !({} == i64::MIN && {} == -1))",
                            ctx_label, chk.denom, chk.lhs, chk.denom
                        ),
                        counterexample: clean_mir_model(m),
                    },
                    chk.site,
                ));
            }
            SmtOutcome::Unknown(msg) => return Some((MirVerifyOutcome::Unknown(msg), chk.site)),
        }
    }
    None
}

fn discharge_mul_checks(
    prefix: &str,
    checks: &[(String, String, String)],
    extra_guard: Option<&str>,
    ctx_label: &str,
    vars: &BTreeMap<String, SmtSort>,
) -> Option<MirVerifyOutcome> {
    for (gc, lv, rv) in checks {
        let cond = match extra_guard {
            Some(eg) => conjoin_cond(eg, gc),
            None => gc.clone(),
        };
        let mut script = prefix.to_string();
        if cond != "true" {
            script.push_str(&format!("(assert {})\n", cond));
        }
        script.push_str(&format!(
            "(assert (or (< (* {} {}) {}) (> (* {} {}) {})))\n(check-sat)\n",
            lv, rv, I64_MIN_SMT, lv, rv, I64_MAX_SMT
        ));
        match solve_mir_smt(&script, vars, true) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(_) => {
                return Some(MirVerifyOutcome::Unknown(format!(
                    "signed 64-bit multiplication may overflow in {} (Fail-Closed)",
                    ctx_label
                )));
            }
            SmtOutcome::Unknown(msg) => return Some(MirVerifyOutcome::Unknown(msg)),
        }
    }
    None
}

fn verify_single_fn_via_mir(
    fdecl: &FnDecl,
    mf: &MirFunction,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    global_consts: &BTreeMap<String, &ConstDecl>,
) -> MirVerifyOutcome {
    // 0. Pre-lowering AST subset check (Fail-Closed BEFORE any semantic detail can be lost!).
    if let Err(reason) = check_ast_milestone2_subset(fdecl, type_aliases) {
        return MirVerifyOutcome::Unsupported(reason);
    }

    // 1. Static MIR IR verification (Fail-Closed).
    if let Err(errs) = verify_mir_fn(mf) {
        return MirVerifyOutcome::IrInvalid(errs.into_iter().map(|e| e.to_string()).collect());
    }

    // 2. Resolve parameter & return types + collect declaration-scoped refinement predicates.
    let Some(ret_ty_ast) = &fdecl.ret_ty else {
        return MirVerifyOutcome::Unsupported("missing return type".into());
    };
    let resolved_ret = match resolve_milestone1_scalar_type(ret_ty_ast, type_aliases) {
        Ok(r) => r,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };
    let (ret_smt_ty, ret_sort) = (resolved_ret.smt_ty, resolved_ret.sort);

    let (topo, loop_by_hdr) = match topological_order_without_backedges(mf) {
        Ok(o) => o,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };

    // 3. Build shared SMT header, i64 parameter bounds, declaration-scoped alias predicates,
    //    function-scoped inline parameter predicates, and `requires`.
    let mut decls: Vec<String> = Vec::new();
    let mut assertions: Vec<String> = Vec::new();
    let mut model_vars: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut param_sorts: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut init_locals: BTreeMap<String, String> = BTreeMap::new();
    let mut local_sorts: BTreeMap<String, (&'static str, SmtSort)> = BTreeMap::new();
    let mut alias_param_preds: Vec<(String, Expr)> = Vec::new();
    let mut inline_param_preds: Vec<(String, Expr)> = Vec::new();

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
            alias_param_preds.push((sym.clone(), pred));
        }
        if let Some(inline_pred) = &p.predicate {
            inline_param_preds.push((sym, inline_pred.clone()));
        }
    }

    for (slot, &lty) in &mf.local_types {
        if !local_sorts.contains_key(slot) {
            if let Ok(pair) = mir_ty_to_smt_sort(lty) {
                local_sorts.insert(slot.clone(), pair);
            }
        }
    }

    let mut entry_div_checks: Vec<TaggedDivCheck> = Vec::new();
    let mut entry_mul_checks: Vec<(String, String, String)> = Vec::new();
    let mut has_nonlinear = false;

    // 3a. Encode type-alias parameter predicates strictly at declaration scope (`AliasDecl`)!
    for (idx, (psym, pred)) in alias_param_preds.iter().enumerate() {
        let mut pacc = ContractEncodeAcc::default();
        let scope = ContractScope::AliasDecl {
            self_sym: Some(psym.as_str()),
            global_consts,
        };
        match encode_contract_expr(pred, scope, type_aliases, "true", &mut pacc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
        has_nonlinear |= pacc.has_nonlinear;
        entry_div_checks.extend(tag_contract_divs(&pacc.div_checks, DivOrigin::EntryAliasPred(idx)));
        entry_mul_checks.extend(pacc.mul_overflow_checks);
    }

    // 3b. Encode inline parameter predicates (`x Int where self > y`) at function scope.
    for (idx, (psym, pred)) in inline_param_preds.iter().enumerate() {
        let mut pacc = ContractEncodeAcc::default();
        let scope = ContractScope::FnContract {
            param_sorts: &param_sorts,
            global_consts,
            allow_result: false,
            self_sym: Some(psym.as_str()),
        };
        match encode_contract_expr(pred, scope, type_aliases, "true", &mut pacc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
        has_nonlinear |= pacc.has_nonlinear;
        entry_div_checks.extend(tag_contract_divs(&pacc.div_checks, DivOrigin::EntryInlinePred(idx)));
        entry_mul_checks.extend(pacc.mul_overflow_checks);
    }

    // 3c. Encode `requires` clauses at function scope.
    for (idx, req) in fdecl.requires.iter().enumerate() {
        let mut racc = ContractEncodeAcc::default();
        let scope = ContractScope::FnContract {
            param_sorts: &param_sorts,
            global_consts,
            allow_result: false,
            self_sym: None,
        };
        match encode_contract_expr(req, scope, type_aliases, "true", &mut racc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
        has_nonlinear |= racc.has_nonlinear;
        entry_div_checks.extend(tag_contract_divs(&racc.div_checks, DivOrigin::EntryRequires(idx)));
        entry_mul_checks.extend(racc.mul_overflow_checks);
    }

    // 4. Symbolic execution in DAG topological order (with declared `while` backedges split).
    let n = mf.blocks.len();
    let mut incoming: Vec<Vec<IncomingEdge>> = (0..n).map(|_| Vec::new()).collect();
    let mut val_smt: BTreeMap<MirVal, String> = BTreeMap::new();
    let mut val_sort_map: BTreeMap<MirVal, (&'static str, SmtSort)> = BTreeMap::new();
    let mut return_sites: Vec<(String, Option<String>)> = Vec::new();
    let mut div_checks: Vec<TaggedDivCheck> = entry_div_checks;
    let mut mul_overflow_checks: Vec<(String, String, String)> = entry_mul_checks;
    let mut loop_states: Vec<Option<LoopIterState>> = (0..mf.loops.len()).map(|_| None).collect();
    let mut loop_backedges: Vec<LoopBackedge> = Vec::new();
    let mut merge_sym_counter = 0usize;
    let mut saw_any_loop = false;

    for &bi in &topo {
        let bb = &mf.blocks[bi];
        let (mut reach_cond, mut cur_locals) = if bi == 0 {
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
                assertions.push(assert_under_cond(&rc_sym, &format!("(= {} {})", vsym, merged)));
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
                    assertions.push(assert_under_cond(&rc_sym, &format!("(= {} {})", msym, merged)));
                    merged_locals.insert(slot, msym);
                }
            }
            (rc_sym, merged_locals)
        };

        // 4a. Inductive loop header entry:
        //     1. Verify base-case invariants BEFORE assuming `enter_rc => inv(iter_locals)`
        //        (conservative extension guarantee: `invariant false` can NEVER prove itself!).
        //     2. Evaluate pure `cond_blocks` on exact `entry_locals` under `entry_rc` to split:
        //        - 0-iteration exit edge (`entry_rc && !cond(entry_locals)`) preserving exact `entry_locals`!
        //        - >=1-iteration entry guard (`enter_rc = entry_rc && cond(entry_locals)`).
        //     3. Havoc all modified outer lexical slots under `enter_rc` to fresh bounded
        //        `[i64::MIN, i64::MAX]` / `Bool` symbols (`iter_locals`).
        //     4. Assume `enter_rc => inv(iter_locals)` and pre-encode `decreases(iter_locals)`.
        if let Some(&loop_idx) = loop_by_hdr.get(&bi) {
            let lp = &mf.loops[loop_idx];
            let entry_locals = cur_locals;
            let entry_rc = reach_cond;
            let pre_loop_prefix = build_smt_prefix(&decls, &assertions, None);

            // Step A: Base-case invariant proof under ONLY assertions accumulated BEFORE this loop!
            for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
                let mut inv_acc = ContractEncodeAcc::default();
                let scope = ContractScope::LoopSpec {
                    entry_var_map: &lp.entry_var_map,
                    locals: &entry_locals,
                    global_consts,
                };
                let inv_smt = match encode_contract_expr(
                    inv_expr,
                    scope,
                    type_aliases,
                    &entry_rc,
                    &mut inv_acc,
                ) {
                    Ok(s) => s,
                    Err(e) => return MirVerifyOutcome::Unsupported(e),
                };
                let label = format!(
                    "loop invariant #{} base case (span {}..{})",
                    inv_idx + 1,
                    inv_expr.span.start,
                    inv_expr.span.end
                );
                let inv_base_divs = tag_contract_divs(
                    &inv_acc.div_checks,
                    DivOrigin::LoopInvBase { loop_idx, inv_idx },
                );
                if let Some((fail, div_site)) = discharge_div_checks(
                    &pre_loop_prefix,
                    &inv_base_divs,
                    None,
                    &label,
                    &model_vars,
                ) {
                    if saw_any_loop {
                        if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                            return confirm_or_unknown_with_loops(
                                clause,
                                counterexample,
                                ConcreteGoalCheck::DivSafety(div_site),
                                fdecl,
                                mf,
                                &loop_by_hdr,
                                &param_sorts,
                                &alias_param_preds,
                                &inline_param_preds,
                                global_consts,
                            );
                        }
                    }
                    return fail;
                }
                if let Some(fail) = discharge_mul_checks(
                    &pre_loop_prefix,
                    &inv_acc.mul_overflow_checks,
                    None,
                    &label,
                    &model_vars,
                ) {
                    return fail;
                }
                let mut bscript = pre_loop_prefix.clone();
                if entry_rc != "true" {
                    bscript.push_str(&format!("(assert {})\n", entry_rc));
                }
                bscript.push_str(&format!("(assert (not {}))\n(check-sat)\n", inv_smt));
                match solve_mir_smt(&bscript, &model_vars, has_nonlinear || inv_acc.has_nonlinear) {
                    SmtOutcome::Proved => {}
                    SmtOutcome::Counterexample(m) => {
                        if saw_any_loop {
                            return confirm_or_unknown_with_loops(
                                label,
                                m,
                                ConcreteGoalCheck::LoopBase { loop_idx, inv_idx },
                                fdecl,
                                mf,
                                &loop_by_hdr,
                                &param_sorts,
                                &alias_param_preds,
                                &inline_param_preds,
                                global_consts,
                            );
                        }
                        return MirVerifyOutcome::Refuted {
                            clause: label,
                            counterexample: clean_mir_model(m),
                        };
                    }
                    SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
                }
            }

            // Step A2: Split 0-iteration path (preserving exact `entry_locals`!) from >=1-iteration path.
            let (enter_rc, zero_exit_rc) = match eval_loop_entry_cond_smt(
                mf,
                lp,
                loop_idx,
                &topo,
                &entry_rc,
                &entry_locals,
                &val_smt,
                &val_sort_map,
                &local_sorts,
                &mut decls,
                &mut assertions,
                &mut div_checks,
                &mut mul_overflow_checks,
                &mut has_nonlinear,
            ) {
                Ok(pair) => pair,
                Err(e) => return MirVerifyOutcome::Unsupported(e),
            };
            if let Some(exit_bb) = lp.exit_bb {
                if (exit_bb.0 as usize) < incoming.len() && zero_exit_rc != "false" {
                    incoming[exit_bb.0 as usize].push(IncomingEdge {
                        edge_cond: zero_exit_rc,
                        args: Vec::new(),
                        locals: entry_locals.clone(),
                    });
                }
            }

            // Step B: Havoc every lexical slot written by `StoreLocal` anywhere inside `loop_blocks`.
            let mut modified_slots: BTreeSet<String> = BTreeSet::new();
            for &lb in &lp.loop_blocks {
                if let Some(lbb) = mf.blocks.get(lb.0 as usize) {
                    for inst in &lbb.insts {
                        if let MirInst::StoreLocal { name, .. } = inst {
                            if entry_locals.contains_key(name) {
                                modified_slots.insert(name.clone());
                            }
                        }
                    }
                }
            }
            let mut iter_locals = entry_locals;
            for slot in &modified_slots {
                let Some(&(smt_ty, sort)) = local_sorts.get(slot) else {
                    return MirVerifyOutcome::Unsupported(format!(
                        "loop-modified local slot `{}` has unsupported MIR type",
                        slot
                    ));
                };
                let isym = format!("__mir_loop_{}_{}", loop_idx, smt_ident(slot));
                decls.push(format!("(declare-const {} {})", isym, smt_ty));
                if sort == SmtSort::Int {
                    assertions.push(format!(
                        "(assert (and (>= {} {}) (<= {} {})))",
                        isym, I64_MIN_SMT, isym, I64_MAX_SMT
                    ));
                }
                model_vars.insert(isym.clone(), sort);
                iter_locals.insert(slot.clone(), isym);
            }

            // Step C: Assume `enter_rc => inv(iter_locals)` sequentially (only when the loop actually
            //         enters iteration >= 1; 0-iteration exits already carried exact `entry_locals`!).
            for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
                let mut inv_iter_acc = ContractEncodeAcc::default();
                let scope = ContractScope::LoopSpec {
                    entry_var_map: &lp.entry_var_map,
                    locals: &iter_locals,
                    global_consts,
                };
                let inv_iter_smt = match encode_contract_expr(
                    inv_expr,
                    scope,
                    type_aliases,
                    &enter_rc,
                    &mut inv_iter_acc,
                ) {
                    Ok(s) => s,
                    Err(e) => return MirVerifyOutcome::Unsupported(e),
                };
                if inv_iter_acc.has_nonlinear {
                    has_nonlinear = true;
                }
                let label = format!(
                    "loop invariant #{} assumption (span {}..{})",
                    inv_idx + 1,
                    inv_expr.span.start,
                    inv_expr.span.end
                );
                if !inv_iter_acc.div_checks.is_empty() || !inv_iter_acc.mul_overflow_checks.is_empty() {
                    let cur_prefix = build_smt_prefix(&decls, &assertions, None);
                    let inv_iter_divs = tag_contract_divs(
                        &inv_iter_acc.div_checks,
                        DivOrigin::LoopInvIter { loop_idx, inv_idx },
                    );
                    if let Some((fail, div_site)) = discharge_div_checks(
                        &cur_prefix,
                        &inv_iter_divs,
                        None,
                        &label,
                        &model_vars,
                    ) {
                        if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                            return confirm_or_unknown_with_loops(
                                clause,
                                counterexample,
                                ConcreteGoalCheck::DivSafety(div_site),
                                fdecl,
                                mf,
                                &loop_by_hdr,
                                &param_sorts,
                                &alias_param_preds,
                                &inline_param_preds,
                                global_consts,
                            );
                        }
                        return fail;
                    }
                    if let Some(fail) = discharge_mul_checks(
                        &cur_prefix,
                        &inv_iter_acc.mul_overflow_checks,
                        None,
                        &label,
                        &model_vars,
                    ) {
                        return fail;
                    }
                }
                assertions.push(assert_under_cond(&enter_rc, &inv_iter_smt));
            }

            // Step D: Pre-encode `decreases(iter_locals)` for termination checks on backedges.
            let Some(dec_expr) = &lp.decreases else {
                return MirVerifyOutcome::Unsupported(
                    "`while` loop without explicit `decreases` clause".into(),
                );
            };
            let mut dec_pre_acc = ContractEncodeAcc::default();
            let scope = ContractScope::LoopSpec {
                entry_var_map: &lp.entry_var_map,
                locals: &iter_locals,
                global_consts,
            };
            let dec_pre_smt = match encode_contract_expr(
                dec_expr,
                scope,
                type_aliases,
                "true",
                &mut dec_pre_acc,
            ) {
                Ok(s) => s,
                Err(e) => return MirVerifyOutcome::Unsupported(e),
            };
            if dec_pre_acc.has_nonlinear {
                has_nonlinear = true;
            }
            loop_states[loop_idx] = Some(LoopIterState {
                dec_pre_smt,
                dec_pre_acc,
            });
            reach_cond = enter_rc;
            cur_locals = iter_locals;
            saw_any_loop = true;
        }

        for (inst_idx, inst) in bb.insts.iter().enumerate() {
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
                                "unary op `{}` not supported in Milestone-2 MIR verifier",
                                other
                            ));
                        }
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                    assertions.push(assert_under_cond(&reach_cond, &format!("(= {} {})", vsym, expr_s)));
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
                            has_nonlinear = true;
                            mul_overflow_checks.push((reach_cond.clone(), lv.clone(), rv.clone()));
                            format!("(* {} {})", lv, rv)
                        }
                        "Div" => {
                            has_nonlinear = true;
                            div_checks.push(TaggedDivCheck {
                                guard: reach_cond.clone(),
                                lhs: lv.clone(),
                                denom: rv.clone(),
                                site: DivCheckSite {
                                    origin: DivOrigin::MirInst { bb: bi, inst_idx },
                                    span_start: 0,
                                    span_end: 0,
                                },
                            });
                            encode_smt_tdiv(lv, rv)
                        }
                        "Mod" => {
                            has_nonlinear = true;
                            div_checks.push(TaggedDivCheck {
                                guard: reach_cond.clone(),
                                lhs: lv.clone(),
                                denom: rv.clone(),
                                site: DivCheckSite {
                                    origin: DivOrigin::MirInst { bb: bi, inst_idx },
                                    span_start: 0,
                                    span_end: 0,
                                },
                            });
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
                                "binary op `{}` not supported in Milestone-2 MIR verifier",
                                other
                            ));
                        }
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, smt_ty));
                    assertions.push(assert_under_cond(&reach_cond, &format!("(= {} {})", vsym, expr_s)));
                    val_smt.insert(*dst, vsym);
                    val_sort_map.insert(*dst, (smt_ty, sort));
                }
                other => {
                    return MirVerifyOutcome::Unsupported(format!(
                        "MIR instruction `{:?}` not yet supported in Milestone-2 MIR verifier",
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
                let ti = target.0 as usize;
                if let Some(loop_idx) = is_declared_loop_backedge(mf, &loop_by_hdr, bi, ti) {
                    loop_backedges.push(LoopBackedge {
                        loop_idx,
                        back_rc: reach_cond,
                        post_locals: cur_locals,
                    });
                } else {
                    incoming[ti].push(IncomingEdge {
                        edge_cond: reach_cond,
                        args: eargs,
                        locals: cur_locals,
                    });
                }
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
                let then_cond = conjoin_cond(&reach_cond, &cs);
                let else_cond = conjoin_cond(&reach_cond, &format!("(not {})", cs));
                let tti = then_bb.0 as usize;
                let eti = else_bb.0 as usize;
                if let Some(loop_idx) = is_declared_loop_backedge(mf, &loop_by_hdr, bi, tti) {
                    loop_backedges.push(LoopBackedge {
                        loop_idx,
                        back_rc: then_cond,
                        post_locals: cur_locals.clone(),
                    });
                } else {
                    incoming[tti].push(IncomingEdge {
                        edge_cond: then_cond,
                        args: targs,
                        locals: cur_locals.clone(),
                    });
                }
                if let Some(loop_idx) = is_declared_loop_backedge(mf, &loop_by_hdr, bi, eti) {
                    loop_backedges.push(LoopBackedge {
                        loop_idx,
                        back_rc: else_cond,
                        post_locals: cur_locals,
                    });
                } else {
                    incoming[eti].push(IncomingEdge {
                        edge_cond: else_cond,
                        args: eargs,
                        locals: cur_locals,
                    });
                }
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

    // 5. Discharge division safety (`rhs != 0 && !(lhs == i64::MIN && rhs == -1)`) and
    //    64-bit signed multiplication no-overflow obligations BEFORE trusting arithmetic results.
    let has_loops = !mf.loops.is_empty();
    let base_prefix = build_smt_prefix(&decls, &assertions, Some(ret_smt_ty));

    if let Some((fail, div_site)) =
        discharge_div_checks(&base_prefix, &div_checks, None, "body", &model_vars)
    {
        if has_loops {
            if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                return confirm_or_unknown_with_loops(
                    clause,
                    counterexample,
                    ConcreteGoalCheck::DivSafety(div_site),
                    fdecl,
                    mf,
                    &loop_by_hdr,
                    &param_sorts,
                    &alias_param_preds,
                    &inline_param_preds,
                    global_consts,
                );
            }
        }
        return fail;
    }
    if let Some(fail) =
        discharge_mul_checks(&base_prefix, &mul_overflow_checks, None, "body", &model_vars)
    {
        return fail;
    }

    // 5b. Discharge inductive loop backedge obligations (termination `decreases >= 0 && post < pre`
    //     AND inductive preservation of every `invariant`) across every backedge (normal & `continue`).
    for be in &loop_backedges {
        let lp = &mf.loops[be.loop_idx];
        let Some(st) = &loop_states[be.loop_idx] else {
            return MirVerifyOutcome::Unsupported("missing loop iteration state".into());
        };
        let Some(dec_expr) = &lp.decreases else {
            return MirVerifyOutcome::Unsupported("missing loop `decreases` expression".into());
        };
        let dec_label = format!(
            "loop decreases (span {}..{})",
            dec_expr.span.start, dec_expr.span.end
        );
        let dec_pre_divs = tag_contract_divs(
            &st.dec_pre_acc.div_checks,
            DivOrigin::LoopDecPre {
                loop_idx: be.loop_idx,
            },
        );
        if let Some((fail, div_site)) = discharge_div_checks(
            &base_prefix,
            &dec_pre_divs,
            Some(&be.back_rc),
            &dec_label,
            &model_vars,
        ) {
            if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                return confirm_or_unknown_with_loops(
                    clause,
                    counterexample,
                    ConcreteGoalCheck::DivSafety(div_site),
                    fdecl,
                    mf,
                    &loop_by_hdr,
                    &param_sorts,
                    &alias_param_preds,
                    &inline_param_preds,
                    global_consts,
                );
            }
            return fail;
        }
        if let Some(fail) = discharge_mul_checks(
            &base_prefix,
            &st.dec_pre_acc.mul_overflow_checks,
            Some(&be.back_rc),
            &dec_label,
            &model_vars,
        ) {
            return fail;
        }

        // Check `dec_pre >= 0` on backedge
        {
            let mut script = base_prefix.clone();
            if be.back_rc != "true" {
                script.push_str(&format!("(assert {})\n", be.back_rc));
            }
            script.push_str(&format!("(assert (not (>= {} 0)))\n(check-sat)\n", st.dec_pre_smt));
            match solve_mir_smt(&script, &model_vars, has_nonlinear || st.dec_pre_acc.has_nonlinear) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(m) => {
                    return confirm_or_unknown_with_loops(
                        format!("{} non-negative check", dec_label),
                        m,
                        ConcreteGoalCheck::DecreasesNonNeg {
                            loop_idx: be.loop_idx,
                        },
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_sorts,
                        &alias_param_preds,
                        &inline_param_preds,
                        global_consts,
                    );
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }

        // Encode `dec_post` and check `dec_post < dec_pre`
        let mut dec_post_acc = ContractEncodeAcc::default();
        let post_scope = ContractScope::LoopSpec {
            entry_var_map: &lp.entry_var_map,
            locals: &be.post_locals,
            global_consts,
        };
        let dec_post_smt = match encode_contract_expr(
            dec_expr,
            post_scope,
            type_aliases,
            &be.back_rc,
            &mut dec_post_acc,
        ) {
            Ok(s) => s,
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        };
        let dec_post_divs = tag_contract_divs(
            &dec_post_acc.div_checks,
            DivOrigin::LoopDecPost {
                loop_idx: be.loop_idx,
            },
        );
        if let Some((fail, div_site)) = discharge_div_checks(
            &base_prefix,
            &dec_post_divs,
            None,
            &dec_label,
            &model_vars,
        ) {
            if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                return confirm_or_unknown_with_loops(
                    clause,
                    counterexample,
                    ConcreteGoalCheck::DivSafety(div_site),
                    fdecl,
                    mf,
                    &loop_by_hdr,
                    &param_sorts,
                    &alias_param_preds,
                    &inline_param_preds,
                    global_consts,
                );
            }
            return fail;
        }
        if let Some(fail) = discharge_mul_checks(
            &base_prefix,
            &dec_post_acc.mul_overflow_checks,
            None,
            &dec_label,
            &model_vars,
        ) {
            return fail;
        }
        {
            let mut script = base_prefix.clone();
            if be.back_rc != "true" {
                script.push_str(&format!("(assert {})\n", be.back_rc));
            }
            script.push_str(&format!(
                "(assert (not (< {} {})))\n(check-sat)\n",
                dec_post_smt, st.dec_pre_smt
            ));
            match solve_mir_smt(
                &script,
                &model_vars,
                has_nonlinear || st.dec_pre_acc.has_nonlinear || dec_post_acc.has_nonlinear,
            ) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(m) => {
                    return confirm_or_unknown_with_loops(
                        format!("{} strict decrease check", dec_label),
                        m,
                        ConcreteGoalCheck::DecreasesStrict {
                            loop_idx: be.loop_idx,
                        },
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_sorts,
                        &alias_param_preds,
                        &inline_param_preds,
                        global_consts,
                    );
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }

        // Check inductive preservation of every `invariant`
        for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
            let mut inv_post_acc = ContractEncodeAcc::default();
            let inv_post_smt = match encode_contract_expr(
                inv_expr,
                post_scope,
                type_aliases,
                &be.back_rc,
                &mut inv_post_acc,
            ) {
                Ok(s) => s,
                Err(e) => return MirVerifyOutcome::Unsupported(e),
            };
            let inv_label = format!(
                "loop invariant #{} preservation (span {}..{})",
                inv_idx + 1,
                inv_expr.span.start,
                inv_expr.span.end
            );
            let inv_post_divs = tag_contract_divs(
                &inv_post_acc.div_checks,
                DivOrigin::LoopInvStep {
                    loop_idx: be.loop_idx,
                    inv_idx,
                },
            );
            if let Some((fail, div_site)) = discharge_div_checks(
                &base_prefix,
                &inv_post_divs,
                None,
                &inv_label,
                &model_vars,
            ) {
                if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                    return confirm_or_unknown_with_loops(
                        clause,
                        counterexample,
                        ConcreteGoalCheck::DivSafety(div_site),
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_sorts,
                        &alias_param_preds,
                        &inline_param_preds,
                        global_consts,
                    );
                }
                return fail;
            }
            if let Some(fail) = discharge_mul_checks(
                &base_prefix,
                &inv_post_acc.mul_overflow_checks,
                None,
                &inv_label,
                &model_vars,
            ) {
                return fail;
            }
            let mut script = base_prefix.clone();
            if be.back_rc != "true" {
                script.push_str(&format!("(assert {})\n", be.back_rc));
            }
            script.push_str(&format!("(assert (not {}))\n(check-sat)\n", inv_post_smt));
            match solve_mir_smt(&script, &model_vars, has_nonlinear || inv_post_acc.has_nonlinear) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(m) => {
                    return confirm_or_unknown_with_loops(
                        inv_label,
                        m,
                        ConcreteGoalCheck::LoopStep {
                            loop_idx: be.loop_idx,
                            inv_idx,
                        },
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_sorts,
                        &alias_param_preds,
                        &inline_param_preds,
                        global_consts,
                    );
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }
    }

    // 6. Encode & discharge every `ensures` clause (function scope) AND every return-type alias
    //    refinement (declaration scope!) across all reachable return sites.
    let mut query_vars = model_vars.clone();
    query_vars.insert("__mir_result".into(), ret_sort);

    struct EncodedGoal<'a> {
        label: String,
        smt: String,
        mul_checks: Vec<(String, String, String)>,
        div_checks: Vec<TaggedDivCheck>,
        nonlinear: bool,
        concrete_check: ConcreteGoalCheck<'a>,
    }

    let mut goal_obligations: Vec<EncodedGoal<'_>> = Vec::new();
    for ens in &fdecl.ensures {
        let mut gacc = ContractEncodeAcc::default();
        let scope = ContractScope::FnContract {
            param_sorts: &param_sorts,
            global_consts,
            allow_result: true,
            self_sym: None,
        };
        match encode_contract_expr(ens, scope, type_aliases, "true", &mut gacc) {
            Ok(s) => goal_obligations.push(EncodedGoal {
                label: format!("ensures (span {}..{})", ens.span.start, ens.span.end),
                smt: s,
                mul_checks: gacc.mul_overflow_checks,
                div_checks: tag_contract_divs(&gacc.div_checks, DivOrigin::Ensures),
                nonlinear: has_nonlinear || gacc.has_nonlinear,
                concrete_check: ConcreteGoalCheck::Ensures(ens),
            }),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }
    for rpred in &resolved_ret.predicates {
        let mut gacc = ContractEncodeAcc::default();
        // Return-type alias predicate is resolved STRICTLY at declaration scope (`AliasDecl`)!
        let scope = ContractScope::AliasDecl {
            self_sym: Some("__mir_result"),
            global_consts,
        };
        match encode_contract_expr(rpred, scope, type_aliases, "true", &mut gacc) {
            Ok(s) => goal_obligations.push(EncodedGoal {
                label: format!("return type refinement `{}`", ret_ty_ast.display_name()),
                smt: s,
                mul_checks: gacc.mul_overflow_checks,
                div_checks: tag_contract_divs(&gacc.div_checks, DivOrigin::ReturnAliasPred),
                nonlinear: has_nonlinear || gacc.has_nonlinear,
                concrete_check: ConcreteGoalCheck::ReturnAliasPred(rpred),
            }),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }

    for goal in &goal_obligations {
        for (rc, rv_opt) in &return_sites {
            let mut site_prefix = base_prefix.clone();
            if rc != "true" {
                site_prefix.push_str(&format!("(assert {})\n", rc));
            }
            if let Some(rv) = rv_opt {
                site_prefix.push_str(&format!("(assert (= __mir_result {}))\n", rv));
            }
            // Check any `Mul` overflow or `Div`/`Mod` safety inside the contract/refinement itself!
            if let Some((fail, div_site)) = discharge_div_checks(
                &site_prefix,
                &goal.div_checks,
                None,
                &goal.label,
                &query_vars,
            ) {
                if has_loops {
                    if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                        let div_check = match goal.concrete_check {
                            ConcreteGoalCheck::Ensures(e) => ConcreteGoalCheck::EnsuresDivSafety {
                                expr: e,
                                site: div_site,
                            },
                            ConcreteGoalCheck::ReturnAliasPred(p) => {
                                ConcreteGoalCheck::ReturnAliasDivSafety {
                                    pred: p,
                                    site: div_site,
                                }
                            }
                            _ => ConcreteGoalCheck::DivSafety(div_site),
                        };
                        return confirm_or_unknown_with_loops(
                            clause,
                            counterexample,
                            div_check,
                            fdecl,
                            mf,
                            &loop_by_hdr,
                            &param_sorts,
                            &alias_param_preds,
                            &inline_param_preds,
                            global_consts,
                        );
                    }
                }
                return fail;
            }
            if let Some(fail) = discharge_mul_checks(
                &site_prefix,
                &goal.mul_checks,
                None,
                &goal.label,
                &query_vars,
            ) {
                return fail;
            }

            let mut script = site_prefix;
            script.push_str(&format!("(assert (not {}))\n(check-sat)\n", goal.smt));
            match solve_mir_smt(&script, &query_vars, goal.nonlinear) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(m) => {
                    if has_loops {
                        return confirm_or_unknown_with_loops(
                            goal.label.clone(),
                            m,
                            goal.concrete_check,
                            fdecl,
                            mf,
                            &loop_by_hdr,
                            &param_sorts,
                            &alias_param_preds,
                            &inline_param_preds,
                            global_consts,
                        );
                    }
                    return MirVerifyOutcome::Refuted {
                        clause: goal.label.clone(),
                        counterexample: clean_mir_model(m),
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
