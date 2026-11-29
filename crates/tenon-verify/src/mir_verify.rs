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
        if fdecl.ensures.is_empty() && !has_return_refinement(fdecl, &type_aliases) {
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

/// Auxiliary arithmetic safety obligations collected while encoding contract/predicate expressions.
#[derive(Default)]
struct ContractEncodeAcc {
    mul_overflow_checks: Vec<(String, String, String)>,
    div_checks: Vec<(String, String, String)>,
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
                        acc.div_checks.push((guard_cond.to_string(), l.clone(), r.clone()));
                        Ok(encode_smt_tdiv(&l, &r))
                    }
                    BinOp::Mod => {
                        acc.has_nonlinear = true;
                        acc.div_checks.push((guard_cond.to_string(), l.clone(), r.clone()));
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

fn discharge_div_checks(
    prefix: &str,
    checks: &[(String, String, String)],
    extra_guard: Option<&str>,
    ctx_label: &str,
    vars: &BTreeMap<String, SmtSort>,
) -> Option<MirVerifyOutcome> {
    for (gc, lhs, denom) in checks {
        let cond = match extra_guard {
            Some(eg) => conjoin_cond(eg, gc),
            None => gc.clone(),
        };
        let mut script = prefix.to_string();
        if cond != "true" {
            script.push_str(&format!("(assert {})\n", cond));
        }
        script.push_str(&format!(
            "(assert (or (= {} 0) (and (= {} {}) (= {} (- 1)))))\n(check-sat)\n",
            denom, lhs, I64_MIN_SMT, denom
        ));
        match solve_mir_smt(&script, vars, true) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(m) => {
                return Some(MirVerifyOutcome::Refuted {
                    clause: format!(
                        "division safety in {} ({} != 0 && !({} == i64::MIN && {} == -1))",
                        ctx_label, denom, lhs, denom
                    ),
                    counterexample: clean_mir_model(m),
                });
            }
            SmtOutcome::Unknown(msg) => return Some(MirVerifyOutcome::Unknown(msg)),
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

    let mut entry_acc = ContractEncodeAcc::default();
    let mut has_nonlinear = false;

    // 3a. Encode type-alias parameter predicates strictly at declaration scope (`AliasDecl`)!
    for (psym, pred) in &alias_param_preds {
        let scope = ContractScope::AliasDecl {
            self_sym: Some(psym.as_str()),
            global_consts,
        };
        match encode_contract_expr(pred, scope, type_aliases, "true", &mut entry_acc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }

    // 3b. Encode inline parameter predicates (`x Int where self > y`) at function scope.
    for (psym, pred) in &inline_param_preds {
        let scope = ContractScope::FnContract {
            param_sorts: &param_sorts,
            global_consts,
            allow_result: false,
            self_sym: Some(psym.as_str()),
        };
        match encode_contract_expr(pred, scope, type_aliases, "true", &mut entry_acc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }

    // 3c. Encode `requires` clauses at function scope.
    for req in &fdecl.requires {
        let scope = ContractScope::FnContract {
            param_sorts: &param_sorts,
            global_consts,
            allow_result: false,
            self_sym: None,
        };
        match encode_contract_expr(req, scope, type_aliases, "true", &mut entry_acc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
    }
    if entry_acc.has_nonlinear {
        has_nonlinear = true;
    }

    // 4. Symbolic execution in DAG topological order (with declared `while` backedges split).
    let n = mf.blocks.len();
    let mut incoming: Vec<Vec<IncomingEdge>> = (0..n).map(|_| Vec::new()).collect();
    let mut val_smt: BTreeMap<MirVal, String> = BTreeMap::new();
    let mut val_sort_map: BTreeMap<MirVal, (&'static str, SmtSort)> = BTreeMap::new();
    let mut return_sites: Vec<(String, Option<String>)> = Vec::new();
    let mut div_checks: Vec<(String, String, String)> = entry_acc.div_checks;
    let mut mul_overflow_checks: Vec<(String, String, String)> = entry_acc.mul_overflow_checks;
    let mut loop_states: Vec<Option<LoopIterState>> = (0..mf.loops.len()).map(|_| None).collect();
    let mut loop_backedges: Vec<LoopBackedge> = Vec::new();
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
        //     1. Verify base-case invariants BEFORE assuming `entry_rc => inv(iter_locals)`
        //        (conservative extension guarantee: `invariant false` can NEVER prove itself!).
        //     2. Havoc all modified outer lexical slots to fresh bounded `[i64::MIN, i64::MAX]` / `Bool` symbols.
        //     3. Assume `entry_rc => inv(iter_locals)` and pre-encode `decreases(iter_locals)`.
        if let Some(&loop_idx) = loop_by_hdr.get(&bi) {
            let lp = &mf.loops[loop_idx];
            let entry_locals = cur_locals;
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
                    &reach_cond,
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
                if let Some(fail) = discharge_div_checks(
                    &pre_loop_prefix,
                    &inv_acc.div_checks,
                    None,
                    &label,
                    &model_vars,
                ) {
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
                if reach_cond != "true" {
                    bscript.push_str(&format!("(assert {})\n", reach_cond));
                }
                bscript.push_str(&format!("(assert (not {}))\n(check-sat)\n", inv_smt));
                match solve_mir_smt(&bscript, &model_vars, has_nonlinear || inv_acc.has_nonlinear) {
                    SmtOutcome::Proved => {}
                    SmtOutcome::Counterexample(m) => {
                        return MirVerifyOutcome::Refuted {
                            clause: label,
                            counterexample: clean_mir_model(m),
                        };
                    }
                    SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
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

            // Step C: Assume `entry_rc => inv(iter_locals)` sequentially (checking arithmetic safety
            //         inside each invariant clause before asserting it!).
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
                    &reach_cond,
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
                    if let Some(fail) = discharge_div_checks(
                        &cur_prefix,
                        &inv_iter_acc.div_checks,
                        None,
                        &label,
                        &model_vars,
                    ) {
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
                assertions.push(assert_under_cond(&reach_cond, &inv_iter_smt));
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
            cur_locals = iter_locals;
        }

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
                            div_checks.push((reach_cond.clone(), lv.clone(), rv.clone()));
                            encode_smt_tdiv(lv, rv)
                        }
                        "Mod" => {
                            has_nonlinear = true;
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
    let base_prefix = build_smt_prefix(&decls, &assertions, Some(ret_smt_ty));

    if let Some(fail) = discharge_div_checks(&base_prefix, &div_checks, None, "body", &model_vars) {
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
        if let Some(fail) = discharge_div_checks(
            &base_prefix,
            &st.dec_pre_acc.div_checks,
            Some(&be.back_rc),
            &dec_label,
            &model_vars,
        ) {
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
                    return MirVerifyOutcome::Refuted {
                        clause: format!("{} non-negative check", dec_label),
                        counterexample: clean_mir_model(m),
                    };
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
        if let Some(fail) = discharge_div_checks(
            &base_prefix,
            &dec_post_acc.div_checks,
            None,
            &dec_label,
            &model_vars,
        ) {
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
                    return MirVerifyOutcome::Refuted {
                        clause: format!("{} strict decrease check", dec_label),
                        counterexample: clean_mir_model(m),
                    };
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
            if let Some(fail) = discharge_div_checks(
                &base_prefix,
                &inv_post_acc.div_checks,
                None,
                &inv_label,
                &model_vars,
            ) {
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
                    return MirVerifyOutcome::Refuted {
                        clause: inv_label,
                        counterexample: clean_mir_model(m),
                    };
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }
    }

    // 6. Encode & discharge every `ensures` clause (function scope) AND every return-type alias
    //    refinement (declaration scope!) across all reachable return sites.
    let mut query_vars = model_vars.clone();
    query_vars.insert("__mir_result".into(), ret_sort);

    struct EncodedGoal {
        label: String,
        smt: String,
        mul_checks: Vec<(String, String, String)>,
        div_checks: Vec<(String, String, String)>,
        nonlinear: bool,
    }

    let mut goal_obligations: Vec<EncodedGoal> = Vec::new();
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
                div_checks: gacc.div_checks,
                nonlinear: has_nonlinear || gacc.has_nonlinear,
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
                div_checks: gacc.div_checks,
                nonlinear: has_nonlinear || gacc.has_nonlinear,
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
            if let Some(fail) = discharge_div_checks(
                &site_prefix,
                &goal.div_checks,
                None,
                &goal.label,
                &query_vars,
            ) {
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
