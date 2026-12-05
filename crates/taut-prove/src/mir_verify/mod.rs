//! Parallel MIR-Based Control-Flow Verifier (Milestone 3).
//!
//! Consumes pure base MIR (`taut_mir::lower_program_to_mir`) — with zero dependency on the
//! legacy AST verifier — enforces a strict pre-lowering AST subset check, validates IR
//! well-formedness via `verify_mir_fn`, and verifies function contracts (`requires`/`ensures`
//! plus declaration-scoped parameter & return-type refinement aliases) over CFGs with
//! MLIR-style block arguments, `if/else`, scalar `match` (literals, `|`, single `Ident`
//! bindings, and fallthrough `guard`s), short-circuit `&&`/`||`/`=>`, local `var` mutations,
//! compound assignments, early `return`, structured non-nested `while` loops (including
//! `continue` and `break`) with explicit `decreases` termination measures and inductive
//! `invariant`s, exact two's-complement scalar integer casts (`Int8`/`UInt8`/`Int16`/`UInt16`/
//! `Int32`/`UInt32`/`Int`/`Int64`), flat scalar records (`RecordLit`, `FieldLoad`, value-semantic
//! `FieldStore`, record parameters/returns/branch merges/loop modifications), and non-recursive
//! `pure fn` interprocedural calls via modular contract summaries (`requires` checked at call site
//! before assuming `ensures`, with concrete execution confirmation preventing spurious abstract
//! counterexamples).
//!
//! **Unified Integer Semantics (Body, `requires`, `ensures`, `invariant`, `decreases`, and Refinement Predicates)**:
//! Every scalar integer value and arithmetic expression across ALL positions obeys exact
//! two's-complement semantics matching `eval_mir_fn`, Cranelift JIT, and LLVM AOT:
//! - All integer parameters, havoc'd loop-modified locals, call results, and literals are
//!   constrained to their exact width range (e.g. `[i64::MIN, i64::MAX]` for `Int`, `[0, 255]`
//!   for `UInt8`, `[-128, 127]` for `Int8`, etc.).
//! - `Add`, `Sub`, and unary `Neg` use exact 64-bit two's-complement wrapping in linear integer
//!   arithmetic (QF_LIA), plus exact narrow modular wrapping (`mod 2^W`) for narrow integer ops
//!   and `CastInt`.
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
//! - Loop base-case invariants and call-site preconditions are verified BEFORE assuming loop
//!   invariants or callee `ensures` (conservative extension).
//!
//! Outcomes are strictly Fail-Closed:
//! - `Proved`: all safety obligations, call preconditions, loop induction/termination checks, and contract clauses proved `unsat` by Z3.
//! - `Refuted`: Z3 found a concrete counterexample (confirmed on concrete execution whenever loop/call abstractions are present) violating a contract, call precondition, loop obligation, or division safety check.
//! - `Unsupported(reason)`: function uses constructs outside Milestone 3's exact subset.
//! - `Unknown(reason)`: Z3 returned `unknown` / timeout / overflow-unguarded `Mul` / unconfirmed abstract model.
//! - `IrInvalid(errors)`: static MIR IR Verifier rejected the CFG.

use crate::smt::{SmtOutcome, SmtSort, encode_smt_tdiv, encode_smt_tmod, smt_ident, solve_raw_smtlib};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use taut_mir::{
    BlockId, MirFunction, MirInst, MirLoopInfo, MirProgram, MirTerminator, MirType, MirVal,
    eval::MirValue, eval_cast_int, lower_program_to_mir, verify::terminator_edges, verify_mir_fn,
};
use taut_syntax::*;

pub(super) const I64_MIN_SMT: &str = "(- 9223372036854775808)";
pub(super) const I64_MAX_SMT: &str = "9223372036854775807";
pub(super) const I64_MOD_SMT: &str = "18446744073709551616";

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScalarSpec {
    Int { bits: u8, signed: bool },
    Bool,
}

impl ScalarSpec {
    pub(super) fn smt_ty(self) -> &'static str {
        match self {
            ScalarSpec::Int { .. } => "Int",
            ScalarSpec::Bool => "Bool",
        }
    }

    pub(super) fn smt_sort(self) -> SmtSort {
        match self {
            ScalarSpec::Int { .. } => SmtSort::Int,
            ScalarSpec::Bool => SmtSort::Bool,
        }
    }

    pub(super) fn int_bounds_smt(self) -> Option<(&'static str, &'static str)> {
        match self {
            ScalarSpec::Int { bits: 64, signed: true } => Some((I64_MIN_SMT, I64_MAX_SMT)),
            ScalarSpec::Int { bits: 32, signed: true } => Some(("(- 2147483648)", "2147483647")),
            ScalarSpec::Int { bits: 32, signed: false } => Some(("0", "4294967295")),
            ScalarSpec::Int { bits: 16, signed: true } => Some(("(- 32768)", "32767")),
            ScalarSpec::Int { bits: 16, signed: false } => Some(("0", "65535")),
            ScalarSpec::Int { bits: 8, signed: true } => Some(("(- 128)", "127")),
            ScalarSpec::Int { bits: 8, signed: false } => Some(("0", "255")),
            _ => None,
        }
    }

    pub(super) fn int_spec(self) -> Option<(u8, bool)> {
        match self {
            ScalarSpec::Int { bits, signed } => Some((bits, signed)),
            ScalarSpec::Bool => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum MirValShape {
    Scalar(ScalarSpec),
    Record {
        name: String,
        fields: BTreeMap<String, ScalarSpec>,
    },
}

impl MirValShape {
    pub(super) fn as_scalar(&self) -> Option<ScalarSpec> {
        match self {
            MirValShape::Scalar(s) => Some(*s),
            MirValShape::Record { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SymVal {
    Scalar(String),
    Record {
        name: String,
        fields: BTreeMap<String, String>,
    },
}

impl SymVal {
    pub(super) fn as_scalar(&self) -> Option<&str> {
        match self {
            SymVal::Scalar(s) => Some(s.as_str()),
            SymVal::Record { .. } => None,
        }
    }
}

pub(super) struct MirVerifyCtx<'a> {
    pub(super) decl_map: &'a BTreeMap<String, &'a FnDecl>,
    pub(super) mir_fn_map: &'a BTreeMap<String, &'a MirFunction>,
    pub(super) type_aliases: &'a BTreeMap<String, &'a TypeAliasDecl>,
    pub(super) global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    pub(super) records: &'a BTreeMap<String, &'a RecordDecl>,
    pub(super) call_graph: &'a BTreeMap<String, BTreeSet<String>>,
}

/// Resolved Milestone-3 type shape (scalar integer/bool or flat scalar record) and collected
/// declaration-scoped refinement predicates (`self`-based).
pub(super) struct ResolvedMirType {
    pub(super) shape: MirValShape,
    pub(super) predicates: Vec<Expr>,
}

/// Resolves an unrefined scalar integer cast target (`Int8`/`UInt8`/`Byte`/`Int16`/`UInt16`/
/// `Int32`/`UInt32`/`Int`/`Int64`/`ISize`). Rejects refined aliases, `UInt64`, `Bool`, floats,
/// records, and parameterized types.
pub(super) fn resolve_unrefined_int_cast(
    ty: &TypeExpr,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<(u8, bool), String> {
    let mut cur = ty;
    let mut seen = BTreeSet::new();
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, args, .. } => {
                if !args.is_empty() {
                    return Err(format!(
                        "parameterized cast target `{}` not supported in Milestone-3 MIR verifier",
                        ty.display_name()
                    ));
                }
                match name.as_str() {
                    "Int" | "Int64" | "ISize" => return Ok((64, true)),
                    "Int32" | "CInt" => return Ok((32, true)),
                    "UInt32" | "CUInt" => return Ok((32, false)),
                    "Int16" => return Ok((16, true)),
                    "UInt16" => return Ok((16, false)),
                    "Int8" => return Ok((8, true)),
                    "UInt8" | "Byte" => return Ok((8, false)),
                    other => {
                        if !seen.insert(other.to_string()) {
                            return Err(format!("cyclic type alias `{}`", other));
                        }
                        if let Some(ta) = type_aliases.get(other) {
                            if !ta.type_params.is_empty() || ta.variadic_param.is_some() {
                                return Err(format!(
                                    "generic/const-parameterized cast target `{}` not supported in Milestone-3 MIR verifier",
                                    other
                                ));
                            }
                            if ta.predicate.is_some() {
                                return Err(format!(
                                    "refined alias cast target `{}` not supported in Milestone-3 MIR verifier",
                                    other
                                ));
                            }
                            cur = &ta.base;
                        } else {
                            return Err(format!(
                                "cast target `{}` not supported in Milestone-3 MIR verifier",
                                other
                            ));
                        }
                    }
                }
            }
            other => {
                return Err(format!(
                    "cast target `{}` not supported in Milestone-3 MIR verifier",
                    other.display_name()
                ));
            }
        }
    }
    Err(format!("type alias chain too deep for `{}`", ty.display_name()))
}

pub(super) fn resolve_flat_scalar_record(
    rdecl: &RecordDecl,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
) -> Result<MirValShape, String> {
    if !rdecl.type_params.is_empty() {
        return Err(format!(
            "generic record `{}` not supported in Milestone-3 MIR verifier",
            rdecl.name
        ));
    }
    if !rdecl.where_clauses.is_empty() {
        return Err(format!(
            "record `{}` with where-clauses not supported in Milestone-3 MIR verifier",
            rdecl.name
        ));
    }
    if rdecl.fields.is_empty() {
        return Err(format!(
            "empty record `{}` not supported in Milestone-3 MIR verifier",
            rdecl.name
        ));
    }
    let empty_records: BTreeMap<String, &RecordDecl> = BTreeMap::new();
    let mut fields = BTreeMap::new();
    for fl in &rdecl.fields {
        if fl.predicate.is_some() {
            return Err(format!(
                "record `{}` field `{}` refinement predicate not supported in Milestone-3 MIR verifier",
                rdecl.name, fl.name
            ));
        }
        let resolved_f = resolve_milestone3_type(&fl.ty, type_aliases, &empty_records)?;
        if !resolved_f.predicates.is_empty() {
            return Err(format!(
                "record `{}` field `{}` refined alias type not supported in Milestone-3 MIR verifier",
                rdecl.name, fl.name
            ));
        }
        let Some(spec) = resolved_f.shape.as_scalar() else {
            return Err(format!(
                "record `{}` field `{}` must be scalar in Milestone-3 MIR verifier",
                rdecl.name, fl.name
            ));
        };
        fields.insert(fl.name.clone(), spec);
    }
    Ok(MirValShape::Record {
        name: rdecl.name.clone(),
        fields,
    })
}

/// Resolves `ty` through `type_aliases` and `records`, returning its Milestone-3 shape
/// (scalar integer/bool or flat scalar record) and all alias refinement predicates along the chain.
pub(super) fn resolve_milestone3_type(
    ty: &TypeExpr,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
) -> Result<ResolvedMirType, String> {
    let mut cur = ty;
    let mut predicates = Vec::new();
    let mut seen = BTreeSet::new();
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, args, .. } => {
                if !args.is_empty() {
                    return Err(format!(
                        "parameterized/const-generic type `{}` not supported in Milestone-3 MIR verifier",
                        ty.display_name()
                    ));
                }
                match name.as_str() {
                    "Int" | "Int64" | "ISize" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }),
                            predicates,
                        });
                    }
                    "Int32" | "CInt" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 32, signed: true }),
                            predicates,
                        });
                    }
                    "UInt32" | "CUInt" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 32, signed: false }),
                            predicates,
                        });
                    }
                    "Int16" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 16, signed: true }),
                            predicates,
                        });
                    }
                    "UInt16" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 16, signed: false }),
                            predicates,
                        });
                    }
                    "Int8" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 8, signed: true }),
                            predicates,
                        });
                    }
                    "UInt8" | "Byte" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Int { bits: 8, signed: false }),
                            predicates,
                        });
                    }
                    "Bool" => {
                        return Ok(ResolvedMirType {
                            shape: MirValShape::Scalar(ScalarSpec::Bool),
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
                                    "generic/const-parameterized type alias `{}` not supported in Milestone-3 MIR verifier",
                                    other
                                ));
                            }
                            if let Some(pred) = &ta.predicate {
                                predicates.push(pred.clone());
                            }
                            cur = &ta.base;
                        } else if let Some(rdecl) = records.get(other).copied() {
                            let shape = resolve_flat_scalar_record(rdecl, type_aliases)?;
                            return Ok(ResolvedMirType { shape, predicates });
                        } else {
                            return Err(format!(
                                "type `{}` is outside Milestone-3 scalar/flat-record subset",
                                other
                            ));
                        }
                    }
                }
            }
            other => {
                return Err(format!(
                    "type `{}` is outside Milestone-3 scalar/flat-record subset",
                    other.display_name()
                ));
            }
        }
    }
    Err(format!("type alias chain too deep for `{}`", ty.display_name()))
}

pub(super) fn has_return_refinement(
    fdecl: &FnDecl,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
) -> bool {
    let Some(rt) = &fdecl.ret_ty else {
        return false;
    };
    if let Ok(resolved) = resolve_milestone3_type(rt, type_aliases, records) {
        return !resolved.predicates.is_empty();
    }
    false
}

pub(super) fn collect_direct_calls_in_block(blk: &Block, out: &mut BTreeSet<String>) {
    for st in &blk.stmts {
        match st {
            Stmt::Let { value, .. }
            | Stmt::LetTuple { value, .. }
            | Stmt::Expr { expr: value, .. }
            | Stmt::Assert { cond: value, .. } => collect_direct_calls_in_expr(value, out),
            Stmt::Assign { target, value, .. } => {
                collect_direct_calls_in_expr(target, out);
                collect_direct_calls_in_expr(value, out);
            }
            Stmt::Return { value: Some(v), .. } => collect_direct_calls_in_expr(v, out),
            Stmt::While { cond, body, .. } => {
                collect_direct_calls_in_expr(cond, out);
                collect_direct_calls_in_block(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_direct_calls_in_expr(iter, out);
                collect_direct_calls_in_block(body, out);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_direct_calls_in_block(body, out);
            }
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_direct_calls_in_expr(t, out);
    }
}

pub(super) fn collect_direct_calls_in_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(name) = &callee.kind {
                out.insert(name.clone());
            } else {
                collect_direct_calls_in_expr(callee, out);
            }
            for a in args {
                collect_direct_calls_in_expr(&a.value, out);
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_direct_calls_in_expr(left, out);
            collect_direct_calls_in_expr(right, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::Old(e)
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Lambda { body: e, .. } => collect_direct_calls_in_expr(e, out),
        ExprKind::Index { target, index } => {
            collect_direct_calls_in_expr(target, out);
            collect_direct_calls_in_expr(index, out);
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_direct_calls_in_expr(v, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) | ExprKind::MacroCall { args: es, .. } => {
            for e in es {
                collect_direct_calls_in_expr(e, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_direct_calls_in_expr(cond, out);
            collect_direct_calls_in_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_direct_calls_in_expr(eb, out);
            }
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            collect_direct_calls_in_expr(iter, out);
            collect_direct_calls_in_block(body, out);
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_direct_calls_in_expr(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_direct_calls_in_expr(g, out);
                }
                collect_direct_calls_in_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_direct_calls_in_block(b, out);
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            collect_direct_calls_in_expr(lo, out);
            collect_direct_calls_in_expr(hi, out);
            collect_direct_calls_in_expr(body, out);
        }
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
        | ExprKind::UnitValue { .. }
        | ExprKind::QuoteExpr(_)
        | ExprKind::QuoteItems(_) => {}
    }
}

pub(super) fn can_reach_in_call_graph(
    graph: &BTreeMap<String, BTreeSet<String>>,
    start: &str,
    target: &str,
) -> bool {
    if start == target {
        return true;
    }
    let mut visited = BTreeSet::new();
    let mut q = VecDeque::new();
    visited.insert(start);
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        if let Some(nexts) = graph.get(u) {
            for v in nexts {
                if v == target {
                    return true;
                }
                if visited.insert(v.as_str()) {
                    q.push_back(v.as_str());
                }
            }
        }
    }
    false
}

/// Pre-lowering AST guard ensuring no semantic information can be lost during MIR lowering.
pub(super) fn check_ast_milestone3_subset(
    fdecl: &FnDecl,
    ctx: &MirVerifyCtx<'_>,
) -> Result<(), String> {
    if !fdecl.type_params.is_empty() {
        return Err(format!(
            "generic function `{}` not supported in Milestone-3 MIR verifier",
            fdecl.name
        ));
    }
    for p in &fdecl.params {
        if p.is_inout {
            return Err(format!(
                "`inout` parameter `{}` not supported in Milestone-3 MIR verifier",
                p.name
            ));
        }
        let _ = resolve_milestone3_type(&p.ty, ctx.type_aliases, ctx.records)?;
    }
    let Some(ret_ty) = &fdecl.ret_ty else {
        return Err("unit-returning function not supported in Milestone-3 MIR verifier".into());
    };
    let _ = resolve_milestone3_type(ret_ty, ctx.type_aliases, ctx.records)?;
    check_block_milestone3_subset(&fdecl.body, &fdecl.name, ctx, false, false)
}

pub(super) fn check_block_milestone3_subset(
    blk: &Block,
    cur_fn_name: &str,
    ctx: &MirVerifyCtx<'_>,
    in_loop: bool,
    in_loop_cond: bool,
) -> Result<(), String> {
    for st in &blk.stmts {
        match st {
            Stmt::Let { ty, value, .. } => {
                if let Some(t) = ty {
                    let resolved = resolve_milestone3_type(t, ctx.type_aliases, ctx.records)?;
                    if !resolved.predicates.is_empty() {
                        return Err(format!(
                            "refined local type annotation `{}` not yet checked in Milestone-3 MIR verifier",
                            t.display_name()
                        ));
                    }
                }
                check_expr_milestone3_subset(value, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Stmt::Assign { target, op, value, .. } => {
                let target_ok = match &target.kind {
                    ExprKind::Ident(_) => true,
                    ExprKind::Field { target: obj, .. } => matches!(&obj.kind, ExprKind::Ident(_)),
                    _ => false,
                };
                if !target_ok {
                    return Err("assignment target outside local / flat record field not supported in Milestone-3 MIR verifier".into());
                }
                if !matches!(
                    op,
                    AssignOp::Set | AssignOp::AddSet | AssignOp::SubSet | AssignOp::MulSet | AssignOp::DivSet
                ) {
                    return Err(format!(
                        "assignment op `{:?}` not supported in Milestone-3 MIR verifier",
                        op
                    ));
                }
                check_expr_milestone3_subset(value, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Stmt::Return { value, .. } => {
                let Some(v) = value else {
                    return Err("bare `return` without value not supported in Milestone-3 MIR verifier".into());
                };
                check_expr_milestone3_subset(v, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Stmt::Expr { expr, .. } => {
                check_expr_milestone3_subset(expr, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Stmt::While { cond, decreases, body, .. } => {
                if in_loop || in_loop_cond {
                    return Err("nested `while` loop not supported in Milestone-3 MIR verifier".into());
                }
                if decreases.is_none() {
                    return Err("`while` loop without explicit `decreases` clause not supported in Milestone-3 MIR verifier".into());
                }
                check_expr_milestone3_subset(cond, cur_fn_name, ctx, false, true)?;
                check_block_milestone3_subset(body, cur_fn_name, ctx, true, false)?;
            }
            Stmt::Continue { .. } => {
                if !in_loop {
                    return Err("`continue` outside loop not supported in Milestone-3 MIR verifier".into());
                }
            }
            Stmt::Break { .. } => {
                if !in_loop {
                    return Err("`break` outside loop not supported in Milestone-3 MIR verifier".into());
                }
            }
            other => {
                return Err(format!(
                    "statement `{:?}` not supported in Milestone-3 MIR verifier",
                    std::mem::discriminant(other)
                ));
            }
        }
    }
    if let Some(t) = &blk.tail {
        check_expr_milestone3_subset(t, cur_fn_name, ctx, in_loop, in_loop_cond)?;
    }
    Ok(())
}

pub(super) fn check_expr_milestone3_subset(
    expr: &Expr,
    cur_fn_name: &str,
    ctx: &MirVerifyCtx<'_>,
    in_loop: bool,
    in_loop_cond: bool,
) -> Result<(), String> {
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Bool(_) | ExprKind::Ident(_) => Ok(()),
        ExprKind::Unary { op, expr: inner } => {
            if !matches!(op, UnOp::Neg | UnOp::Not) {
                return Err(format!(
                    "unary op `{:?}` not supported in Milestone-3 MIR verifier",
                    op
                ));
            }
            check_expr_milestone3_subset(inner, cur_fn_name, ctx, in_loop, in_loop_cond)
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
                    "binary op `{:?}` not supported in Milestone-3 MIR verifier",
                    op
                ));
            }
            check_expr_milestone3_subset(left, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            check_expr_milestone3_subset(right, cur_fn_name, ctx, in_loop, in_loop_cond)
        }
        ExprKind::If { cond, then_block, else_branch } => {
            check_expr_milestone3_subset(cond, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            check_block_milestone3_subset(then_block, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            if let Some(eb) = else_branch {
                check_expr_milestone3_subset(eb, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Ok(())
        }
        ExprKind::Block(b) => {
            check_block_milestone3_subset(b, cur_fn_name, ctx, in_loop, in_loop_cond)
        }
        ExprKind::Match { scrutinee, arms } => {
            if arms.is_empty() {
                return Err("empty `match` expression not supported in Milestone-3 MIR verifier".into());
            }
            check_expr_milestone3_subset(scrutinee, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            for arm in arms {
                if arm.patterns.is_empty() {
                    return Err("empty `match` arm pattern list not supported in Milestone-3 MIR verifier".into());
                }
                if arm.patterns.len() == 1 {
                    if !matches!(
                        &arm.patterns[0],
                        Pattern::Wildcard(_)
                            | Pattern::Int(_, _)
                            | Pattern::Bool(_, _)
                            | Pattern::Ident(_, _)
                    ) {
                        return Err("non-scalar `match` pattern not supported in Milestone-3 MIR verifier".into());
                    }
                } else {
                    for p in &arm.patterns {
                        if !matches!(p, Pattern::Wildcard(_) | Pattern::Int(_, _) | Pattern::Bool(_, _)) {
                            return Err("multi-pattern with binding or non-scalar pattern not supported in Milestone-3 MIR verifier".into());
                        }
                    }
                }
                if let Some(g) = &arm.guard {
                    check_expr_milestone3_subset(g, cur_fn_name, ctx, in_loop, in_loop_cond)?;
                }
                check_expr_milestone3_subset(&arm.body, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Ok(())
        }
        ExprKind::Cast { expr: inner, ty } => {
            let _ = resolve_unrefined_int_cast(ty, ctx.type_aliases)?;
            check_expr_milestone3_subset(inner, cur_fn_name, ctx, in_loop, in_loop_cond)
        }
        ExprKind::TryCast { ty, .. } => Err(format!(
            "try-cast to `{}` not supported in Milestone-3 MIR verifier",
            ty.display_name()
        )),
        ExprKind::RecordLit { name, fields, .. } => {
            let Some(rdecl) = ctx.records.get(name).copied() else {
                return Err(format!(
                    "unknown record `{}` not supported in Milestone-3 MIR verifier",
                    name
                ));
            };
            let MirValShape::Record { fields: expected_fields, .. } =
                resolve_flat_scalar_record(rdecl, ctx.type_aliases)?
            else {
                return Err(format!("record `{}` is not a flat scalar record", name));
            };
            if fields.len() != expected_fields.len() {
                return Err(format!(
                    "record literal `{}` must explicitly supply all {} field(s) in Milestone-3 MIR verifier",
                    name,
                    expected_fields.len()
                ));
            }
            let mut seen = BTreeSet::new();
            for (fnm, fex) in fields {
                if !expected_fields.contains_key(fnm) || !seen.insert(fnm.as_str()) {
                    return Err(format!(
                        "record literal `{}` has unknown or duplicate field `{}`",
                        name, fnm
                    ));
                }
                check_expr_milestone3_subset(fex, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Ok(())
        }
        ExprKind::Field { target, .. } => {
            check_expr_milestone3_subset(target, cur_fn_name, ctx, in_loop, in_loop_cond)
        }
        ExprKind::Call { callee, args } => {
            if in_loop_cond {
                return Err("function call inside `while` condition not supported in Milestone-3 MIR verifier".into());
            }
            let ExprKind::Ident(cname) = &callee.kind else {
                return Err("method or indirect call not supported in Milestone-3 MIR verifier".into());
            };
            let Some(callee_decl) = ctx.decl_map.get(cname).copied() else {
                return Err(format!(
                    "call to external/builtin function `{}` not supported in Milestone-3 MIR verifier",
                    cname
                ));
            };
            if !callee_decl.is_pure {
                return Err(format!(
                    "call to non-pure function `{}` not supported in Milestone-3 MIR verifier",
                    cname
                ));
            }
            if !callee_decl.type_params.is_empty() || callee_decl.is_ghost {
                return Err(format!(
                    "call to generic/ghost function `{}` not supported in Milestone-3 MIR verifier",
                    cname
                ));
            }
            if callee_decl.params.len() != args.len() {
                return Err(format!(
                    "call to `{}` arity mismatch ({} vs {})",
                    cname,
                    args.len(),
                    callee_decl.params.len()
                ));
            }
            if can_reach_in_call_graph(ctx.call_graph, cname, cur_fn_name) {
                return Err(format!(
                    "recursive call cycle involving `{}` and `{}` not supported in Milestone-3 MIR verifier",
                    cur_fn_name, cname
                ));
            }
            for p in &callee_decl.params {
                if p.is_inout {
                    return Err(format!(
                        "call to `{}` with `inout` parameter `{}` not supported in Milestone-3 MIR verifier",
                        cname, p.name
                    ));
                }
                let _ = resolve_milestone3_type(&p.ty, ctx.type_aliases, ctx.records)?;
            }
            let Some(crt) = &callee_decl.ret_ty else {
                return Err(format!(
                    "call to unit-returning function `{}` not supported in Milestone-3 MIR verifier",
                    cname
                ));
            };
            let _ = resolve_milestone3_type(crt, ctx.type_aliases, ctx.records)?;
            for a in args {
                check_expr_milestone3_subset(&a.value, cur_fn_name, ctx, in_loop, in_loop_cond)?;
            }
            Ok(())
        }
        ExprKind::Float(_) => {
            Err("floating-point expression not supported in Milestone-3 MIR verifier".into())
        }
        _ => Err("expression outside Milestone-3 control-flow/cast/record/pure-call subset".into()),
    }
}

pub(super) fn expr_has_loop_spec(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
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
        ExprKind::QuoteExpr(_) | ExprKind::QuoteItems(_) => false,
    }
}

pub(super) fn block_has_loop_spec(blk: &Block) -> bool {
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
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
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
    let mut records: BTreeMap<String, &RecordDecl> = BTreeMap::new();
    let mut call_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in &program.items {
        match item {
            Item::Fn(f) => {
                decl_map.insert(f.name.clone(), f);
                let mut callees = BTreeSet::new();
                collect_direct_calls_in_block(&f.body, &mut callees);
                call_graph.insert(f.name.clone(), callees);
            }
            Item::TypeAlias(ta) => {
                type_aliases.insert(ta.name.clone(), ta);
            }
            Item::Const(c) => {
                global_consts.insert(c.name.clone(), c);
            }
            Item::Record(r) => {
                records.insert(r.name.clone(), r);
            }
            _ => {}
        }
    }
    let mut mir_fn_map: BTreeMap<String, &MirFunction> = BTreeMap::new();
    for mf in &mir.functions {
        mir_fn_map.insert(mf.name.clone(), mf);
    }
    let ctx = MirVerifyCtx {
        decl_map: &decl_map,
        mir_fn_map: &mir_fn_map,
        type_aliases: &type_aliases,
        global_consts: &global_consts,
        records: &records,
        call_graph: &call_graph,
    };
    let mut results = Vec::new();
    for mf in &mir.functions {
        let Some(fdecl) = decl_map.get(&mf.name).copied() else {
            continue;
        };
        if fdecl.ensures.is_empty()
            && !has_return_refinement(fdecl, &type_aliases, &records)
            && !block_has_loop_spec(&fdecl.body)
            && !fdecl.requires.iter().any(expr_has_loop_spec)
            && !fdecl
                .params
                .iter()
                .any(|p| p.predicate.as_ref().is_some_and(expr_has_loop_spec))
        {
            continue;
        }
        let outcome = verify_single_fn_via_mir(fdecl, mf, &ctx);
        results.push(MirFnVerifyResult {
            fn_name: mf.name.clone(),
            outcome,
        });
    }
    MirVerifyReport { results }
}

/// Summary produced by `verify_program_hybrid` combining the exact two's-complement
/// MIR CFG verifier with the full AST verifier fallback.
#[derive(Debug, Clone, Default)]
pub struct HybridVerifySummary {
    pub mir_proved: usize,
    pub mir_refuted: usize,
    pub mir_unknown: usize,
    pub mir_unsupported_fallback: usize,
    pub mir_proved_fns: Vec<String>,
}

impl HybridVerifySummary {
    /// Total functions inspected by the MIR verifier (proved + refuted + unknown + fallback).
    pub fn total_checked(&self) -> usize {
        self.mir_proved + self.mir_refuted + self.mir_unknown + self.mir_unsupported_fallback
    }

    /// Percentage of inspected functions directly decided by the MIR verifier (without AST fallback).
    pub fn mir_coverage_pct(&self) -> f64 {
        let total = self.total_checked();
        if total == 0 {
            100.0
        } else {
            ((self.mir_proved + self.mir_refuted) as f64) * 100.0 / (total as f64)
        }
    }
}

/// Runs the exact MIR CFG verifier alongside the full AST verifier (`check_program`):
/// - Eligible functions proved by MIR are recorded in `HybridVerifySummary`.
/// - Any function refuted by MIR immediately fails closed with an `M0401` diagnostic
///   carrying the concrete confirmed counterexample.
/// - Unsupported functions cleanly fall back to the full AST verifier.
pub fn run_mir_hybrid_pass(program: &Program) -> (Vec<crate::diag::Diagnostic>, HybridVerifySummary) {
    let mut diagnostics: Vec<crate::diag::Diagnostic> = Vec::new();
    let mir_rep = verify_program_via_mir(program);
    let mir_prog = lower_program_to_mir(program);
    let mut decl_map: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut type_aliases: BTreeMap<String, &TypeAliasDecl> = BTreeMap::new();
    let mut global_consts: BTreeMap<String, &ConstDecl> = BTreeMap::new();
    let mut records: BTreeMap<String, &RecordDecl> = BTreeMap::new();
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
            Item::Record(r) => {
                records.insert(r.name.clone(), r);
            }
            _ => {}
        }
    }
    let mir_fn_map: BTreeMap<String, &MirFunction> = mir_prog
        .functions
        .iter()
        .map(|mf| (mf.name.clone(), mf))
        .collect();
    let ext_ctx = crate::mir_verify_ext::ExtMirCtx {
        decl_map: &decl_map,
        type_aliases: &type_aliases,
        global_consts: &global_consts,
        records: &records,
    };

    let mut summary = HybridVerifySummary::default();
    let fn_spans: BTreeMap<String, Span> = program
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Fn(f) => Some((f.name.clone(), f.span)),
            _ => None,
        })
        .collect();

    let mut enums: BTreeMap<String, &EnumDecl> = BTreeMap::new();
    for item in &program.items {
        if let Item::Enum(e) = item {
            enums.insert(e.name.clone(), e);
        }
    }
    let m5_ctx = m4_m5::M5Ctx {
        decl_map: &decl_map,
        type_aliases: &type_aliases,
        records: &records,
        enums: &enums,
        consts: &global_consts,
    };

    let mut handled_fns: BTreeSet<String> = BTreeSet::new();
    let mut effective_results: Vec<MirFnVerifyResult> = Vec::with_capacity(mir_rep.results.len());
    for r in mir_rep.results {
        handled_fns.insert(r.fn_name.clone());
        let final_outcome = match r.outcome {
            MirVerifyOutcome::Unsupported(_) => {
                if let (Some(&fdecl), Some(&mf)) =
                    (decl_map.get(&r.fn_name), mir_fn_map.get(&r.fn_name))
                {
                    let ext = crate::mir_verify_ext::verify_single_fn_via_mir_ext(fdecl, mf, &ext_ctx);
                    if matches!(ext, MirVerifyOutcome::Unsupported(_)) {
                        m4_m5::verify_single_fn_via_mir_m5_hybrid(fdecl, mf, &m5_ctx)
                    } else {
                        ext
                    }
                } else {
                    r.outcome
                }
            }
            other => other,
        };
        effective_results.push(MirFnVerifyResult {
            fn_name: r.fn_name,
            outcome: final_outcome,
        });
    }
    // Also cover functions with float/list/refined-record/enum/recursive/inout contracts that Milestone-3 skipped!
    for mf in &mir_prog.functions {
        if handled_fns.contains(&mf.name) {
            continue;
        }
        let Some(&fdecl) = decl_map.get(&mf.name) else {
            continue;
        };
        let mut outcome = crate::mir_verify_ext::verify_single_fn_via_mir_ext(fdecl, mf, &ext_ctx);
        if matches!(outcome, MirVerifyOutcome::Unsupported(_)) {
            outcome = m4_m5::verify_single_fn_via_mir_m5_hybrid(fdecl, mf, &m5_ctx);
        }
        if !matches!(outcome, MirVerifyOutcome::Unsupported(_)) {
            effective_results.push(MirFnVerifyResult {
                fn_name: mf.name.clone(),
                outcome,
            });
        }
    }

    for r in effective_results {
        match r.outcome {
            MirVerifyOutcome::Proved => {
                summary.mir_proved += 1;
                summary.mir_proved_fns.push(r.fn_name);
            }
            MirVerifyOutcome::Refuted { clause, counterexample } => {
                summary.mir_refuted += 1;
                diagnostics.push(crate::diag::Diagnostic {
                    code: "M0401".into(),
                    message: format!(
                        "MIR verifier refuted `{}`: {}",
                        r.fn_name, clause
                    ),
                    span: fn_spans.get(&r.fn_name).copied().unwrap_or_default(),
                    notes: vec![
                        "exact two's-complement MIR CFG verifier confirmed a concrete counterexample".into(),
                    ],
                    counterexample,
                });
            }
            MirVerifyOutcome::Unknown(_) => {
                // Non-refuted abstraction/solver incompleteness falls back to the full AST verifier
                // (while any concrete confirmed `Refuted` counterexample strictly fails closed with M0401).
                summary.mir_unknown += 1;
            }
            MirVerifyOutcome::IrInvalid(errs) => {
                summary.mir_unknown += 1;
                diagnostics.push(crate::diag::Diagnostic {
                    code: "M0403".into(),
                    message: format!("MIR IR invalid for `{}`: {}", r.fn_name, errs.join("; ")),
                    span: fn_spans.get(&r.fn_name).copied().unwrap_or_default(),
                    notes: vec!["fail-closed on malformed MIR CFG".into()],
                    counterexample: BTreeMap::new(),
                });
            }
            MirVerifyOutcome::Unsupported(_) => {
                summary.mir_unsupported_fallback += 1;
            }
        }
    }
    (diagnostics, summary)
}


mod concrete;
mod contracts;
mod driver;
pub mod m4_m5;

pub use m4_m5::verify_program_via_mir_m5;
use concrete::*;
use contracts::*;
use driver::*;

#[allow(dead_code)]
fn _keep_block_id(_: BlockId) {}

#[cfg(test)]
mod hybrid_tests {
    use super::*;
    use taut_syntax::parse;

    #[test]
    pub(super) fn mir_hybrid_pass_proves_valid_and_refutes_buggy_contracts() {
        let ok_prog = parse(
            r#"
pub pure fn clamp01(x Int) Int
    ensures result >= 0 && result <= 1
{
    if x < 0 { 0 } else if x > 1 { 1 } else { x }
}
"#,
        )
        .unwrap();
        let (diags, summary) = run_mir_hybrid_pass(&ok_prog);
        assert!(diags.is_empty(), "expected valid program to pass MIR hybrid pass: {:?}", diags);
        assert_eq!(summary.mir_proved, 1);
        assert_eq!(summary.mir_refuted, 0);

        let bad_prog = parse(
            r#"
pub pure fn buggy_abs(x Int) Int
    ensures result >= 0
{
    if x < 0 { -x } else { x }
}
"#,
        )
        .unwrap();
        let (bad_diags, bad_sum) = run_mir_hybrid_pass(&bad_prog);
        assert!(!bad_diags.is_empty(), "buggy_abs (INT64_MIN overflow) must be refuted fail-closed");
        assert_eq!(bad_sum.mir_refuted, 1);
        assert!(bad_diags.iter().any(|d| d.code == "M0401"));
    }
}
