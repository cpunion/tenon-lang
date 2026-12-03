//! Parallel MIR-Based Control-Flow Verifier (Milestone 3).
//!
//! Consumes pure base MIR (`tenon_mir::lower_program_to_mir`) — with zero dependency on the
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
use tenon_mir::{
    BlockId, MirFunction, MirInst, MirLoopInfo, MirProgram, MirTerminator, MirType, MirVal,
    eval::MirValue, eval_cast_int, lower_program_to_mir, verify::terminator_edges, verify_mir_fn,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarSpec {
    Int { bits: u8, signed: bool },
    Bool,
}

impl ScalarSpec {
    fn smt_ty(self) -> &'static str {
        match self {
            ScalarSpec::Int { .. } => "Int",
            ScalarSpec::Bool => "Bool",
        }
    }

    fn smt_sort(self) -> SmtSort {
        match self {
            ScalarSpec::Int { .. } => SmtSort::Int,
            ScalarSpec::Bool => SmtSort::Bool,
        }
    }

    fn int_bounds_smt(self) -> Option<(&'static str, &'static str)> {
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

    fn int_spec(self) -> Option<(u8, bool)> {
        match self {
            ScalarSpec::Int { bits, signed } => Some((bits, signed)),
            ScalarSpec::Bool => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MirValShape {
    Scalar(ScalarSpec),
    Record {
        name: String,
        fields: BTreeMap<String, ScalarSpec>,
    },
}

impl MirValShape {
    fn as_scalar(&self) -> Option<ScalarSpec> {
        match self {
            MirValShape::Scalar(s) => Some(*s),
            MirValShape::Record { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymVal {
    Scalar(String),
    Record {
        name: String,
        fields: BTreeMap<String, String>,
    },
}

impl SymVal {
    fn as_scalar(&self) -> Option<&str> {
        match self {
            SymVal::Scalar(s) => Some(s.as_str()),
            SymVal::Record { .. } => None,
        }
    }
}

struct MirVerifyCtx<'a> {
    decl_map: &'a BTreeMap<String, &'a FnDecl>,
    mir_fn_map: &'a BTreeMap<String, &'a MirFunction>,
    type_aliases: &'a BTreeMap<String, &'a TypeAliasDecl>,
    global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    records: &'a BTreeMap<String, &'a RecordDecl>,
    call_graph: &'a BTreeMap<String, BTreeSet<String>>,
}

/// Resolved Milestone-3 type shape (scalar integer/bool or flat scalar record) and collected
/// declaration-scoped refinement predicates (`self`-based).
struct ResolvedMirType {
    shape: MirValShape,
    predicates: Vec<Expr>,
}

/// Resolves an unrefined scalar integer cast target (`Int8`/`UInt8`/`Byte`/`Int16`/`UInt16`/
/// `Int32`/`UInt32`/`Int`/`Int64`/`ISize`). Rejects refined aliases, `UInt64`, `Bool`, floats,
/// records, and parameterized types.
fn resolve_unrefined_int_cast(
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

fn resolve_flat_scalar_record(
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
fn resolve_milestone3_type(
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

fn has_return_refinement(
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

fn collect_direct_calls_in_block(blk: &Block, out: &mut BTreeSet<String>) {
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
            Stmt::Mutate { body, .. } | Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_direct_calls_in_block(body, out);
            }
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_direct_calls_in_expr(t, out);
    }
}

fn collect_direct_calls_in_expr(expr: &Expr, out: &mut BTreeSet<String>) {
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

fn can_reach_in_call_graph(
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
fn check_ast_milestone3_subset(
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

fn check_block_milestone3_subset(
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

fn check_expr_milestone3_subset(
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

fn expr_has_loop_spec(expr: &Expr) -> bool {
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

/// Runs the exact MIR CFG verifier alongside the full AST verifier (`check_program`):
/// - Eligible functions proved by MIR are recorded in `HybridVerifySummary`.
/// - Any function refuted by MIR immediately fails closed with an `M0401` diagnostic
///   carrying the concrete confirmed counterexample.
/// - Unsupported functions cleanly fall back to the full AST verifier.
pub fn verify_program_hybrid(program: &Program) -> (crate::checker::CheckReport, HybridVerifySummary) {
    let mut report = crate::checker::check_program(program);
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

    let mut handled_fns: BTreeSet<String> = BTreeSet::new();
    let mut effective_results: Vec<MirFnVerifyResult> = Vec::with_capacity(mir_rep.results.len());
    for r in mir_rep.results {
        handled_fns.insert(r.fn_name.clone());
        let final_outcome = match r.outcome {
            MirVerifyOutcome::Unsupported(_) => {
                if let (Some(&fdecl), Some(&mf)) = (decl_map.get(&r.fn_name), mir_fn_map.get(&r.fn_name)) {
                    crate::mir_verify_ext::verify_single_fn_via_mir_ext(fdecl, mf, &ext_ctx)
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
    // Also cover functions with float/list/refined-record return refinements that Milestone-3 skipped!
    for mf in &mir_prog.functions {
        if handled_fns.contains(&mf.name) {
            continue;
        }
        let Some(&fdecl) = decl_map.get(&mf.name) else {
            continue;
        };
        let outcome = crate::mir_verify_ext::verify_single_fn_via_mir_ext(fdecl, mf, &ext_ctx);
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
                report.ok = false;
                report.diagnostics.push(crate::checker::Diagnostic {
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
                report.ok = false;
                report.diagnostics.push(crate::checker::Diagnostic {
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
    (report, summary)
}

fn mir_ty_to_scalar_spec(ty: MirType) -> Result<ScalarSpec, String> {
    match ty {
        MirType::Int => Ok(ScalarSpec::Int { bits: 64, signed: true }),
        MirType::Bool => Ok(ScalarSpec::Bool),
        other => Err(format!(
            "MIR type `{:?}` is outside Milestone-3 scalar subset",
            other
        )),
    }
}

fn encode_cast_int_smt(ov: &str, bits: u8, signed: bool) -> Result<String, String> {
    match (bits, signed) {
        (64, true) => Ok(ov.to_string()),
        (8, false) => Ok(format!("(mod {} 256)", ov)),
        (16, false) => Ok(format!("(mod {} 65536)", ov)),
        (32, false) => Ok(format!("(mod {} 4294967296)", ov)),
        (8, true) => Ok(format!(
            "(let ((__cm (mod {} 256))) (ite (>= __cm 128) (- __cm 256) __cm))",
            ov
        )),
        (16, true) => Ok(format!(
            "(let ((__cm (mod {} 65536))) (ite (>= __cm 32768) (- __cm 65536) __cm))",
            ov
        )),
        (32, true) => Ok(format!(
            "(let ((__cm (mod {} 4294967296))) (ite (>= __cm 2147483648) (- __cm 4294967296) __cm))",
            ov
        )),
        _ => Err(format!(
            "unsupported CastInt({}, signed={}) in Milestone-3 MIR verifier",
            bits, signed
        )),
    }
}

/// Declares fresh SMT constant(s) for `shape` with prefix `sym_prefix`, asserting exact integer
/// range bounds and registering every scalar variable in `model_vars`.
fn declare_shape_symbols(
    sym_prefix: &str,
    shape: &MirValShape,
    decls: &mut Vec<String>,
    assertions: &mut Vec<String>,
    model_vars: &mut BTreeMap<String, SmtSort>,
    assert_bounds: bool,
) -> SymVal {
    match shape {
        MirValShape::Scalar(spec) => {
            let sym = sym_prefix.to_string();
            decls.push(format!("(declare-const {} {})", sym, spec.smt_ty()));
            if assert_bounds {
                if let Some((lo, hi)) = spec.int_bounds_smt() {
                    assertions.push(format!(
                        "(assert (and (>= {} {}) (<= {} {})))",
                        sym, lo, sym, hi
                    ));
                }
            }
            model_vars.insert(sym.clone(), spec.smt_sort());
            SymVal::Scalar(sym)
        }
        MirValShape::Record { name, fields } => {
            let mut fsyms = BTreeMap::new();
            for (fname, &spec) in fields {
                let fsym = format!("{}__fld__{}", sym_prefix, smt_ident(fname));
                decls.push(format!("(declare-const {} {})", fsym, spec.smt_ty()));
                if assert_bounds {
                    if let Some((lo, hi)) = spec.int_bounds_smt() {
                        assertions.push(format!(
                            "(assert (and (>= {} {}) (<= {} {})))",
                            fsym, lo, fsym, hi
                        ));
                    }
                }
                model_vars.insert(fsym.clone(), spec.smt_sort());
                fsyms.insert(fname.clone(), fsym);
            }
            SymVal::Record {
                name: name.clone(),
                fields: fsyms,
            }
        }
    }
}

/// Merges a slice of `(edge_cond, SymVal)` pairs under `rc_sym` for a given `MirValShape`.
/// Reuses identical SMT terms directly and declares per-field scalar merges for differing records.
#[allow(clippy::too_many_arguments)]
fn merge_sym_vals(
    sym_prefix: &str,
    rc_sym: &str,
    shape: &MirValShape,
    edges: &[(&str, &SymVal)],
    decls: &mut Vec<String>,
    assertions: &mut Vec<String>,
) -> Result<SymVal, String> {
    if edges.is_empty() {
        return Err("cannot merge empty edge list".into());
    }
    let first = edges[0].1;
    if edges.iter().all(|(_, v)| *v == first) {
        return Ok(first.clone());
    }
    match shape {
        MirValShape::Scalar(spec) => {
            let mut pairs: Vec<(&str, &str)> = Vec::with_capacity(edges.len());
            for &(ec, sv) in edges {
                let Some(s) = sv.as_scalar() else {
                    return Err("incompatible record/scalar merge".into());
                };
                pairs.push((ec, s));
            }
            let msym = sym_prefix.to_string();
            decls.push(format!("(declare-const {} {})", msym, spec.smt_ty()));
            let merged = build_ite_chain(&pairs);
            assertions.push(assert_under_cond(rc_sym, &format!("(= {} {})", msym, merged)));
            Ok(SymVal::Scalar(msym))
        }
        MirValShape::Record { name, fields } => {
            let mut merged_fields = BTreeMap::new();
            for (fname, &spec) in fields {
                let mut pairs: Vec<(&str, &str)> = Vec::with_capacity(edges.len());
                for &(ec, sv) in edges {
                    let SymVal::Record { name: rname, fields: rfs } = sv else {
                        return Err(format!("expected record `{}` in CFG merge", name));
                    };
                    if rname != name {
                        return Err(format!("mismatched record types `{}` vs `{}` in CFG merge", name, rname));
                    }
                    let Some(fval) = rfs.get(fname) else {
                        return Err(format!("missing field `{}` on record `{}` in CFG merge", fname, name));
                    };
                    pairs.push((ec, fval.as_str()));
                }
                let first_f = pairs[0].1;
                if pairs.iter().all(|&(_, fv)| fv == first_f) {
                    merged_fields.insert(fname.clone(), first_f.to_string());
                } else {
                    let fsym = format!("{}__fld__{}", sym_prefix, smt_ident(fname));
                    decls.push(format!("(declare-const {} {})", fsym, spec.smt_ty()));
                    let merged = build_ite_chain(&pairs);
                    assertions.push(assert_under_cond(rc_sym, &format!("(= {} {})", fsym, merged)));
                    merged_fields.insert(fname.clone(), fsym);
                }
            }
            Ok(SymVal::Record {
                name: name.clone(),
                fields: merged_fields,
            })
        }
    }
}

fn unify_mir_val_shapes(shapes: &[&MirValShape]) -> Result<MirValShape, String> {
    let Some(first) = shapes.first() else {
        return Err("empty shape list in CFG merge".into());
    };
    if shapes.iter().all(|s| *s == *first) {
        return Ok((*first).clone());
    }
    // If all are Int scalars (possibly differing widths), widen to signed 64-bit Int.
    if shapes
        .iter()
        .all(|s| matches!(s, MirValShape::Scalar(ScalarSpec::Int { .. })))
    {
        return Ok(MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }));
    }
    Err(format!("incompatible shapes in CFG merge: {:?}", shapes))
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
/// - `FnContract` resolves `requires`/`ensures`, call-site contracts, and inline parameter predicates.
/// - `LoopSpec` resolves `invariant`/`decreases` strictly by lexical `LocalSlot` identity via `entry_var_map`.
#[derive(Clone, Copy)]
enum ContractScope<'a> {
    AliasDecl {
        self_val: Option<(&'a SymVal, &'a MirValShape)>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
    FnContract {
        params: &'a BTreeMap<String, (SymVal, MirValShape)>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        result_val: Option<(&'a SymVal, &'a MirValShape)>,
        self_val: Option<(&'a SymVal, &'a MirValShape)>,
    },
    LoopSpec {
        entry_var_map: &'a BTreeMap<String, String>,
        locals: &'a BTreeMap<String, SymVal>,
        local_shapes: &'a BTreeMap<String, MirValShape>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallPrecondKind {
    AliasParamPred,
    InlineParamPred,
    Requires,
    NarrowArgRange,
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
    CallPrecond {
        bb: usize,
        inst_idx: usize,
        kind: CallPrecondKind,
        idx: usize,
    },
    CallPostcond {
        bb: usize,
        inst_idx: usize,
    },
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

struct EncodedContractVal {
    val: SymVal,
    shape: MirValShape,
    is_int_lit: bool,
}

fn encode_const_decl(
    c: &ConstDecl,
    global_consts: &BTreeMap<String, &ConstDecl>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<EncodedContractVal, String> {
    let resolved = resolve_milestone3_type(&c.ty, type_aliases, records)?;
    if !acc.visiting_consts.insert(c.name.clone()) {
        return Err(format!("cyclic constant `{}` in Milestone-3 MIR verifier", c.name));
    }
    let scope = ContractScope::AliasDecl {
        self_val: None,
        global_consts,
    };
    let res = encode_contract_val(&c.value, scope, type_aliases, records, guard_cond, acc);
    acc.visiting_consts.remove(&c.name);
    let mut ev = res?;
    if let (MirValShape::Scalar(ScalarSpec::Int { bits, signed }), SymVal::Scalar(s)) =
        (&resolved.shape, &ev.val)
    {
        if *bits < 64 {
            let wrapped = encode_cast_int_smt(s, *bits, *signed)?;
            ev.val = SymVal::Scalar(wrapped);
        }
        ev.shape = resolved.shape;
    }
    Ok(ev)
}

fn encode_contract_bool(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<String, String> {
    let ev = encode_contract_val(e, scope, type_aliases, records, guard_cond, acc)?;
    match (ev.shape, ev.val) {
        (MirValShape::Scalar(ScalarSpec::Bool), SymVal::Scalar(s)) => Ok(s),
        (other, _) => Err(format!(
            "boolean contract expression expected Bool, found {:?}",
            other
        )),
    }
}

fn encode_contract_int(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<String, String> {
    let ev = encode_contract_val(e, scope, type_aliases, records, guard_cond, acc)?;
    match (ev.shape, ev.val) {
        (MirValShape::Scalar(ScalarSpec::Int { .. }), SymVal::Scalar(s)) => Ok(s),
        (other, _) => Err(format!(
            "integer contract expression expected Int, found {:?}",
            other
        )),
    }
}

/// Encodes a contract or refinement predicate using the EXACT SAME two's-complement integer and
/// flat-record semantics as the MIR body (`wrap64_*`, narrow `CastInt`, guarded `Mul` no-overflow
/// checks, and guarded `Div`/`Mod` safety checks).
fn encode_contract_val(
    e: &Expr,
    scope: ContractScope<'_>,
    type_aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    guard_cond: &str,
    acc: &mut ContractEncodeAcc,
) -> Result<EncodedContractVal, String> {
    match &e.kind {
        ExprKind::Int(n) => {
            let s = if *n < 0 {
                format!("(- {})", -(*n as i128))
            } else {
                n.to_string()
            };
            Ok(EncodedContractVal {
                val: SymVal::Scalar(s),
                shape: MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }),
                is_int_lit: true,
            })
        }
        ExprKind::Bool(b) => Ok(EncodedContractVal {
            val: SymVal::Scalar(if *b { "true".into() } else { "false".into() }),
            shape: MirValShape::Scalar(ScalarSpec::Bool),
            is_int_lit: false,
        }),
        ExprKind::Ident(s) => match scope {
            ContractScope::AliasDecl { self_val, global_consts } => {
                if s == "self" {
                    if let Some((sv, sh)) = self_val {
                        return Ok(EncodedContractVal {
                            val: sv.clone(),
                            shape: sh.clone(),
                            is_int_lit: false,
                        });
                    }
                    return Err("`self` not bound in this declaration context".into());
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, records, guard_cond, acc);
                }
                Err(format!(
                    "type-alias predicate references non-constant identifier `{}` outside declaration scope",
                    s
                ))
            }
            ContractScope::FnContract {
                params,
                global_consts,
                result_val,
                self_val,
            } => {
                if s == "self" {
                    if let Some((sv, sh)) = self_val {
                        return Ok(EncodedContractVal {
                            val: sv.clone(),
                            shape: sh.clone(),
                            is_int_lit: false,
                        });
                    }
                    return Err("`self` not bound in this contract context".into());
                }
                if s == "result" {
                    if let Some((rv, rsh)) = result_val {
                        return Ok(EncodedContractVal {
                            val: rv.clone(),
                            shape: rsh.clone(),
                            is_int_lit: false,
                        });
                    }
                }
                if let Some((pv, psh)) = params.get(s) {
                    return Ok(EncodedContractVal {
                        val: pv.clone(),
                        shape: psh.clone(),
                        is_int_lit: false,
                    });
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, records, guard_cond, acc);
                }
                Err(format!(
                    "contract references unsupported/unknown identifier `{}`",
                    s
                ))
            }
            ContractScope::LoopSpec {
                entry_var_map,
                locals,
                local_shapes,
                global_consts,
            } => {
                if let Some(slot) = entry_var_map.get(s) {
                    if let (Some(sym), Some(sh)) = (locals.get(slot), local_shapes.get(slot)) {
                        return Ok(EncodedContractVal {
                            val: sym.clone(),
                            shape: sh.clone(),
                            is_int_lit: false,
                        });
                    }
                    return Err(format!(
                        "loop specification references local `{}` (slot `{}`) with uninitialized/unsupported value",
                        s, slot
                    ));
                }
                if let Some(cdecl) = global_consts.get(s).copied() {
                    return encode_const_decl(cdecl, global_consts, type_aliases, records, guard_cond, acc);
                }
                Err(format!(
                    "loop specification references unknown/out-of-scope identifier `{}`",
                    s
                ))
            }
        },
        ExprKind::Field { target, field } => {
            let tv = encode_contract_val(target, scope, type_aliases, records, guard_cond, acc)?;
            match (tv.val, tv.shape) {
                (
                    SymVal::Record { name, fields },
                    MirValShape::Record { fields: fshapes, .. },
                ) => {
                    let Some(fval) = fields.get(field) else {
                        return Err(format!("record `{}` has no field `{}` in contract", name, field));
                    };
                    let Some(&fspec) = fshapes.get(field) else {
                        return Err(format!("record `{}` field `{}` shape missing in contract", name, field));
                    };
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(fval.clone()),
                        shape: MirValShape::Scalar(fspec),
                        is_int_lit: false,
                    })
                }
                _ => Err(format!(
                    "field access `.{}` on non-record value in contract",
                    field
                )),
            }
        }
        ExprKind::RecordLit { name, fields, .. } => {
            let Some(rdecl) = records.get(name).copied() else {
                return Err(format!("unknown record `{}` in contract", name));
            };
            let MirValShape::Record { fields: expected_fields, .. } =
                resolve_flat_scalar_record(rdecl, type_aliases)?
            else {
                return Err(format!("record `{}` is not flat scalar", name));
            };
            if fields.len() != expected_fields.len() {
                return Err(format!(
                    "record literal `{}` in contract must supply all fields",
                    name
                ));
            }
            let mut fvals = BTreeMap::new();
            for (fnm, fex) in fields {
                let Some(&fspec) = expected_fields.get(fnm) else {
                    return Err(format!("unknown field `{}` on record `{}`", fnm, name));
                };
                let fv = encode_contract_val(fex, scope, type_aliases, records, guard_cond, acc)?;
                let Some(fs) = fv.val.as_scalar() else {
                    return Err(format!("non-scalar field `{}` in record literal `{}`", fnm, name));
                };
                let wrapped = match (fspec, fv.shape) {
                    (ScalarSpec::Int { bits, signed }, MirValShape::Scalar(ScalarSpec::Int { .. })) => {
                        if bits < 64 {
                            encode_cast_int_smt(fs, bits, signed)?
                        } else {
                            fs.to_string()
                        }
                    }
                    (ScalarSpec::Bool, MirValShape::Scalar(ScalarSpec::Bool)) => fs.to_string(),
                    _ => return Err(format!("type mismatch for field `{}` of `{}`", fnm, name)),
                };
                fvals.insert(fnm.clone(), wrapped);
            }
            Ok(EncodedContractVal {
                val: SymVal::Record {
                    name: name.clone(),
                    fields: fvals,
                },
                shape: MirValShape::Record {
                    name: name.clone(),
                    fields: expected_fields,
                },
                is_int_lit: false,
            })
        }
        ExprKind::Cast { expr: inner, ty } => {
            let (bits, signed) = resolve_unrefined_int_cast(ty, type_aliases)?;
            let iv = encode_contract_val(inner, scope, type_aliases, records, guard_cond, acc)?;
            match (iv.shape, iv.val) {
                (MirValShape::Scalar(ScalarSpec::Int { .. }), SymVal::Scalar(s)) => {
                    let cast_s = encode_cast_int_smt(&s, bits, signed)?;
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(cast_s),
                        shape: MirValShape::Scalar(ScalarSpec::Int { bits, signed }),
                        is_int_lit: false,
                    })
                }
                _ => Err("cast in contract requires integer operand".into()),
            }
        }
        ExprKind::Unary { op, expr: inner } => {
            let iv = encode_contract_val(inner, scope, type_aliases, records, guard_cond, acc)?;
            match (op, iv.shape, iv.val) {
                (UnOp::Neg, MirValShape::Scalar(ScalarSpec::Int { bits, signed }), SymVal::Scalar(s)) => {
                    let raw = encode_wrap64_neg(&s);
                    let fin = if bits < 64 {
                        encode_cast_int_smt(&raw, bits, signed)?
                    } else {
                        raw
                    };
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(fin),
                        shape: MirValShape::Scalar(ScalarSpec::Int { bits, signed }),
                        is_int_lit: false,
                    })
                }
                (UnOp::Not, MirValShape::Scalar(ScalarSpec::Bool), SymVal::Scalar(s)) => {
                    Ok(EncodedContractVal {
                        val: SymVal::Scalar(format!("(not {})", s)),
                        shape: MirValShape::Scalar(ScalarSpec::Bool),
                        is_int_lit: false,
                    })
                }
                (UnOp::BitNot, _, _) => Err("bitwise not not supported in Milestone-3 MIR verifier".into()),
                _ => Err(format!("unary op `{:?}` type mismatch in contract", op)),
            }
        }
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => {
                let l = encode_contract_bool(left, scope, type_aliases, records, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &l);
                let r = encode_contract_bool(right, scope, type_aliases, records, &rhs_guard, acc)?;
                Ok(EncodedContractVal {
                    val: SymVal::Scalar(format!("(and {} {})", l, r)),
                    shape: MirValShape::Scalar(ScalarSpec::Bool),
                    is_int_lit: false,
                })
            }
            BinOp::Or => {
                let l = encode_contract_bool(left, scope, type_aliases, records, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &format!("(not {})", l));
                let r = encode_contract_bool(right, scope, type_aliases, records, &rhs_guard, acc)?;
                Ok(EncodedContractVal {
                    val: SymVal::Scalar(format!("(or {} {})", l, r)),
                    shape: MirValShape::Scalar(ScalarSpec::Bool),
                    is_int_lit: false,
                })
            }
            BinOp::Implies => {
                let l = encode_contract_bool(left, scope, type_aliases, records, guard_cond, acc)?;
                let rhs_guard = conjoin_cond(guard_cond, &l);
                let r = encode_contract_bool(right, scope, type_aliases, records, &rhs_guard, acc)?;
                Ok(EncodedContractVal {
                    val: SymVal::Scalar(format!("(=> {} {})", l, r)),
                    shape: MirValShape::Scalar(ScalarSpec::Bool),
                    is_int_lit: false,
                })
            }
            _ => {
                let lv = encode_contract_val(left, scope, type_aliases, records, guard_cond, acc)?;
                let rv = encode_contract_val(right, scope, type_aliases, records, guard_cond, acc)?;
                let (Some(l), Some(r)) = (lv.val.as_scalar(), rv.val.as_scalar()) else {
                    return Err(format!("binary op `{:?}` requires scalar operands in contract", op));
                };
                match op {
                    BinOp::Eq | BinOp::Ne => {
                        let compat = matches!(
                            (&lv.shape, &rv.shape),
                            (MirValShape::Scalar(ScalarSpec::Int { .. }), MirValShape::Scalar(ScalarSpec::Int { .. }))
                                | (MirValShape::Scalar(ScalarSpec::Bool), MirValShape::Scalar(ScalarSpec::Bool))
                        );
                        if !compat {
                            return Err("equality comparison sort mismatch in contract".into());
                        }
                        let s = if *op == BinOp::Eq {
                            format!("(= {} {})", l, r)
                        } else {
                            format!("(not (= {} {}))", l, r)
                        };
                        Ok(EncodedContractVal {
                            val: SymVal::Scalar(s),
                            shape: MirValShape::Scalar(ScalarSpec::Bool),
                            is_int_lit: false,
                        })
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if !matches!(
                            (&lv.shape, &rv.shape),
                            (MirValShape::Scalar(ScalarSpec::Int { .. }), MirValShape::Scalar(ScalarSpec::Int { .. }))
                        ) {
                            return Err("ordered comparison requires integer operands in contract".into());
                        }
                        let op_s = match op {
                            BinOp::Lt => "<",
                            BinOp::Le => "<=",
                            BinOp::Gt => ">",
                            BinOp::Ge => ">=",
                            _ => unreachable!(),
                        };
                        Ok(EncodedContractVal {
                            val: SymVal::Scalar(format!("({} {} {})", op_s, l, r)),
                            shape: MirValShape::Scalar(ScalarSpec::Bool),
                            is_int_lit: false,
                        })
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        let (
                            MirValShape::Scalar(ScalarSpec::Int { bits: lb, signed: ls }),
                            MirValShape::Scalar(ScalarSpec::Int { bits: rb, signed: rs }),
                        ) = (lv.shape, rv.shape)
                        else {
                            return Err(format!("arithmetic op `{:?}` requires integer operands in contract", op));
                        };
                        let eff = if lv.is_int_lit && rb < 64 {
                            (rb, rs)
                        } else if lb < 64 {
                            (lb, ls)
                        } else if rb < 64 {
                            (rb, rs)
                        } else {
                            (64, true)
                        };
                        let raw = match op {
                            BinOp::Add => encode_wrap64_add(l, r),
                            BinOp::Sub => encode_wrap64_sub(l, r),
                            BinOp::Mul => {
                                acc.has_nonlinear = true;
                                acc.mul_overflow_checks.push((
                                    guard_cond.to_string(),
                                    l.to_string(),
                                    r.to_string(),
                                ));
                                format!("(* {} {})", l, r)
                            }
                            BinOp::Div => {
                                acc.has_nonlinear = true;
                                acc.div_checks.push((
                                    guard_cond.to_string(),
                                    l.to_string(),
                                    r.to_string(),
                                    e.span.start,
                                    e.span.end,
                                ));
                                encode_smt_tdiv(l, r)
                            }
                            BinOp::Mod => {
                                acc.has_nonlinear = true;
                                acc.div_checks.push((
                                    guard_cond.to_string(),
                                    l.to_string(),
                                    r.to_string(),
                                    e.span.start,
                                    e.span.end,
                                ));
                                encode_smt_tmod(l, r)
                            }
                            _ => unreachable!(),
                        };
                        let fin = if eff.0 < 64 {
                            encode_cast_int_smt(&raw, eff.0, eff.1)?
                        } else {
                            raw
                        };
                        Ok(EncodedContractVal {
                            val: SymVal::Scalar(fin),
                            shape: MirValShape::Scalar(ScalarSpec::Int {
                                bits: eff.0,
                                signed: eff.1,
                            }),
                            is_int_lit: false,
                        })
                    }
                    other => Err(format!(
                        "binary op `{:?}` not supported in Milestone-3 MIR verifier",
                        other
                    )),
                }
            }
        },
        ExprKind::If { cond, then_block, else_branch } => {
            if !then_block.stmts.is_empty() {
                return Err("non-pure `if` block in contract not supported in Milestone-3 MIR verifier".into());
            }
            let c = encode_contract_bool(cond, scope, type_aliases, records, guard_cond, acc)?;
            let then_tail = then_block
                .tail
                .as_deref()
                .ok_or_else(|| "`if` without tail expression in contract".to_string())?;
            let eb = else_branch
                .as_deref()
                .ok_or_else(|| "`if` without `else` in contract".to_string())?;
            let then_guard = conjoin_cond(guard_cond, &c);
            let else_guard = conjoin_cond(guard_cond, &format!("(not {})", c));
            let tv = encode_contract_val(then_tail, scope, type_aliases, records, &then_guard, acc)?;
            let ev = encode_contract_val(eb, scope, type_aliases, records, &else_guard, acc)?;
            let unified = unify_mir_val_shapes(&[&tv.shape, &ev.shape])?;
            let val = match (tv.val, ev.val) {
                (SymVal::Scalar(ts), SymVal::Scalar(es)) => {
                    SymVal::Scalar(format!("(ite {} {} {})", c, ts, es))
                }
                (
                    SymVal::Record { name, fields: tfs },
                    SymVal::Record { name: ename, fields: efs },
                ) if name == ename => {
                    let mut mfs = BTreeMap::new();
                    for (k, tf) in tfs {
                        let Some(ef) = efs.get(&k) else {
                            return Err("record field mismatch in contract `if`".into());
                        };
                        mfs.insert(k, format!("(ite {} {} {})", c, tf, ef));
                    }
                    SymVal::Record { name, fields: mfs }
                }
                _ => return Err("mismatched `if` branch shapes in contract".into()),
            };
            Ok(EncodedContractVal {
                val,
                shape: unified,
                is_int_lit: false,
            })
        }
        ExprKind::Block(b) if b.stmts.is_empty() => {
            let tail = b
                .tail
                .as_deref()
                .ok_or_else(|| "empty block in contract".to_string())?;
            encode_contract_val(tail, scope, type_aliases, records, guard_cond, acc)
        }
        other => Err(format!(
            "contract expr `{:?}` not supported in Milestone-3 MIR verifier",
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
    if matches!(first, SmtOutcome::Unknown(_)) && let Some(retry) = crate::smt::simplified_z3_check(script) {
        return solve_raw_smtlib(&retry, vars);
    }
    first
}

struct IncomingEdge {
    edge_cond: String,
    args: Vec<SymVal>,
    arg_shapes: Vec<MirValShape>,
    locals: BTreeMap<String, SymVal>,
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
    post_locals: BTreeMap<String, SymVal>,
}

fn build_smt_prefix(
    decls: &[String],
    assertions: &[String],
    ret_shape: Option<&MirValShape>,
) -> String {
    let mut s = String::from(
        "(set-logic ALL)\n(set-option :rlimit 500000)\n(set-option :smt.random_seed 42)\n",
    );
    for d in decls {
        s.push_str(d);
        s.push('\n');
    }
    if let Some(rsh) = ret_shape {
        match rsh {
            MirValShape::Scalar(spec) => {
                s.push_str(&format!("(declare-const __mir_result {})\n", spec.smt_ty()));
            }
            MirValShape::Record { fields, .. } => {
                for (fname, &spec) in fields {
                    s.push_str(&format!(
                        "(declare-const __mir_result__fld__{} {})\n",
                        smt_ident(fname),
                        spec.smt_ty()
                    ));
                }
            }
        }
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
            out.insert(pname.replace("__fld__", "."), v);
        } else if k == "__mir_result" {
            out.insert("result".to_string(), v);
        } else if let Some(rf) = k.strip_prefix("__mir_result__fld__") {
            out.insert(format!("result.{}", rf), v);
        } else if let Some(lvar) = k.strip_prefix("__mir_loop_") {
            out.insert(format!("loop_{}", lvar.replace("__fld__", ".")), v);
        } else if let Some(cvar) = k.strip_prefix("__mir_call_") {
            out.insert(format!("call_{}", cvar.replace("__fld__", ".")), v);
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
        MirValue::Record { name, fields } => {
            let fs: Vec<String> = fields
                .iter()
                .map(|(k, fv)| format!("{} = {}", k, format_mir_value(fv)))
                .collect();
            format!("{} {{ {} }}", name, fs.join(", "))
        }
        MirValue::Unit => "()".to_string(),
        other => other.format_tenon_expr(),
    }
}

fn extract_concrete_scalar(
    sym: &str,
    fallback_key: &str,
    spec: ScalarSpec,
    raw_model: &BTreeMap<String, String>,
) -> Option<MirValue> {
    if let Some(raw) = raw_model.get(sym).or_else(|| raw_model.get(fallback_key)) {
        parse_smt_model_val(raw, spec.smt_sort())
    } else {
        match spec {
            ScalarSpec::Int { .. } => Some(MirValue::Int(0)),
            ScalarSpec::Bool => Some(MirValue::Bool(false)),
        }
    }
}

fn extract_concrete_params(
    fdecl: &FnDecl,
    param_shapes: &BTreeMap<String, MirValShape>,
    raw_model: &BTreeMap<String, String>,
) -> Option<(Vec<MirValue>, BTreeMap<String, MirValue>)> {
    let mut args = Vec::with_capacity(fdecl.params.len());
    let mut by_name = BTreeMap::new();
    for p in &fdecl.params {
        let shape = param_shapes.get(&p.name)?;
        let val = match shape {
            MirValShape::Scalar(spec) => {
                let sym = format!("__mir_param_{}", smt_ident(&p.name));
                extract_concrete_scalar(&sym, &p.name, *spec, raw_model)?
            }
            MirValShape::Record { name, fields } => {
                let mut fvals = BTreeMap::new();
                for (fname, &fspec) in fields {
                    let sym = format!("__mir_param_{}__fld__{}", smt_ident(&p.name), smt_ident(fname));
                    let fkey = format!("{}.{}", p.name, fname);
                    let fv = extract_concrete_scalar(&sym, &fkey, fspec, raw_model)?;
                    fvals.insert(fname.clone(), fv);
                }
                MirValue::Record {
                    name: name.clone(),
                    fields: fvals,
                }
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
        param_shapes: &'a BTreeMap<String, MirValShape>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        result_val: Option<(&'a MirValue, &'a MirValShape)>,
        self_val: Option<(&'a MirValue, &'a MirValShape)>,
    },
    AliasDecl {
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
        self_val: &'a MirValue,
        self_shape: &'a MirValShape,
    },
    LoopSpec {
        entry_var_map: &'a BTreeMap<String, String>,
        locals: &'a BTreeMap<String, MirValue>,
        local_shapes: &'a BTreeMap<String, MirValShape>,
        global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcreteEvalErr {
    DivFault { span_start: usize, span_end: usize },
    Unsupported,
}

fn eval_contract_expr_concrete_typed(
    expr: &Expr,
    scope: ConcreteScope<'_>,
    ctx: &MirVerifyCtx<'_>,
) -> Result<(MirValue, Option<(u8, bool)>, bool), ConcreteEvalErr> {
    match &expr.kind {
        ExprKind::Int(n) => Ok((MirValue::Int(*n), Some((64, true)), true)),
        ExprKind::Bool(b) => Ok((MirValue::Bool(*b), None, false)),
        ExprKind::Ident(name) => match scope {
            ConcreteScope::FnContract {
                params,
                param_shapes,
                global_consts,
                result_val,
                self_val,
            } => {
                if name == "result" {
                    if let Some((rv, rsh)) = result_val {
                        return Ok(((*rv).clone(), rsh.as_scalar().and_then(ScalarSpec::int_spec), false));
                    }
                }
                if name == "self" {
                    if let Some((sv, ssh)) = self_val {
                        return Ok(((*sv).clone(), ssh.as_scalar().and_then(ScalarSpec::int_spec), false));
                    }
                }
                if let Some(v) = params.get(name) {
                    let sp = param_shapes
                        .get(name)
                        .and_then(MirValShape::as_scalar)
                        .and_then(ScalarSpec::int_spec);
                    return Ok((v.clone(), sp, false));
                }
                if let Some(c) = global_consts.get(name) {
                    let empty_p = BTreeMap::new();
                    let empty_sh = BTreeMap::new();
                    let (mut cv, _, _) = eval_contract_expr_concrete_typed(
                        &c.value,
                        ConcreteScope::FnContract {
                            params: &empty_p,
                            param_shapes: &empty_sh,
                            global_consts,
                            result_val: None,
                            self_val: None,
                        },
                        ctx,
                    )?;
                    let cspec = resolve_unrefined_int_cast(&c.ty, ctx.type_aliases).ok();
                    if let (Some((bits, signed)), MirValue::Int(n)) = (cspec, &cv) {
                        if bits < 64 {
                            let w = eval_cast_int(*n, bits, signed)
                                .map_err(|_| ConcreteEvalErr::Unsupported)?;
                            cv = MirValue::Int(w);
                        }
                    }
                    return Ok((cv, cspec, false));
                }
                Err(ConcreteEvalErr::Unsupported)
            }
            ConcreteScope::AliasDecl { global_consts, self_val, self_shape } => {
                if name == "self" {
                    return Ok((
                        self_val.clone(),
                        self_shape.as_scalar().and_then(ScalarSpec::int_spec),
                        false,
                    ));
                }
                if let Some(c) = global_consts.get(name) {
                    return eval_contract_expr_concrete_typed(
                        &c.value,
                        ConcreteScope::AliasDecl {
                            global_consts,
                            self_val,
                            self_shape,
                        },
                        ctx,
                    );
                }
                Err(ConcreteEvalErr::Unsupported)
            }
            ConcreteScope::LoopSpec {
                entry_var_map,
                locals,
                local_shapes,
                global_consts,
            } => {
                if let Some(slot) = entry_var_map.get(name) {
                    let v = locals.get(slot).cloned().ok_or(ConcreteEvalErr::Unsupported)?;
                    let sp = local_shapes
                        .get(slot)
                        .and_then(MirValShape::as_scalar)
                        .and_then(ScalarSpec::int_spec);
                    return Ok((v, sp, false));
                }
                if let Some(c) = global_consts.get(name) {
                    let empty_p = BTreeMap::new();
                    let empty_sh = BTreeMap::new();
                    return eval_contract_expr_concrete_typed(
                        &c.value,
                        ConcreteScope::FnContract {
                            params: &empty_p,
                            param_shapes: &empty_sh,
                            global_consts,
                            result_val: None,
                            self_val: None,
                        },
                        ctx,
                    );
                }
                Err(ConcreteEvalErr::Unsupported)
            }
        },
        ExprKind::Field { target, field } => {
            let (tv, _, _) = eval_contract_expr_concrete_typed(target, scope, ctx)?;
            match tv {
                MirValue::Record { name, fields } => {
                    let fv = fields.get(field).cloned().ok_or(ConcreteEvalErr::Unsupported)?;
                    let fspec = ctx
                        .records
                        .get(&name)
                        .and_then(|r| r.fields.iter().find(|f| f.name == *field))
                        .and_then(|f| resolve_unrefined_int_cast(&f.ty, ctx.type_aliases).ok());
                    Ok((fv, fspec, false))
                }
                _ => Err(ConcreteEvalErr::Unsupported),
            }
        }
        ExprKind::RecordLit { name, fields, .. } => {
            let rdecl = ctx.records.get(name).copied().ok_or(ConcreteEvalErr::Unsupported)?;
            let MirValShape::Record { fields: expected, .. } =
                resolve_flat_scalar_record(rdecl, ctx.type_aliases)
                    .map_err(|_| ConcreteEvalErr::Unsupported)?
            else {
                return Err(ConcreteEvalErr::Unsupported);
            };
            let mut map = BTreeMap::new();
            for (fnm, fex) in fields {
                let Some(&fspec) = expected.get(fnm) else {
                    return Err(ConcreteEvalErr::Unsupported);
                };
                let (mut fv, _, _) = eval_contract_expr_concrete_typed(fex, scope, ctx)?;
                if let (ScalarSpec::Int { bits, signed }, MirValue::Int(n)) = (fspec, &fv) {
                    if bits < 64 {
                        let w = eval_cast_int(*n, bits, signed)
                            .map_err(|_| ConcreteEvalErr::Unsupported)?;
                        fv = MirValue::Int(w);
                    }
                }
                map.insert(fnm.clone(), fv);
            }
            Ok((
                MirValue::Record {
                    name: name.clone(),
                    fields: map,
                },
                None,
                false,
            ))
        }
        ExprKind::Cast { expr: inner, ty } => {
            let (bits, signed) = resolve_unrefined_int_cast(ty, ctx.type_aliases)
                .map_err(|_| ConcreteEvalErr::Unsupported)?;
            let (iv, _, _) = eval_contract_expr_concrete_typed(inner, scope, ctx)?;
            let MirValue::Int(n) = iv else {
                return Err(ConcreteEvalErr::Unsupported);
            };
            let res = eval_cast_int(n, bits, signed).map_err(|_| ConcreteEvalErr::Unsupported)?;
            Ok((MirValue::Int(res), Some((bits, signed)), false))
        }
        ExprKind::Unary { op, expr: operand } => {
            let (v, ospec, _) = eval_contract_expr_concrete_typed(operand, scope, ctx)?;
            match (op, v) {
                (UnOp::Neg, MirValue::Int(n)) => {
                    let mut r = n.wrapping_neg();
                    if let Some((bits, signed)) = ospec {
                        if bits < 64 {
                            r = eval_cast_int(r, bits, signed)
                                .map_err(|_| ConcreteEvalErr::Unsupported)?;
                        }
                    }
                    Ok((MirValue::Int(r), ospec, false))
                }
                (UnOp::Not, MirValue::Bool(b)) => Ok((MirValue::Bool(!b), None, false)),
                _ => Err(ConcreteEvalErr::Unsupported),
            }
        }
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => {
                let l = match eval_contract_expr_concrete(left, scope, ctx)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                if !l {
                    return Ok((MirValue::Bool(false), None, false));
                }
                let r = match eval_contract_expr_concrete(right, scope, ctx)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                Ok((MirValue::Bool(r), None, false))
            }
            BinOp::Or => {
                let l = match eval_contract_expr_concrete(left, scope, ctx)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                if l {
                    return Ok((MirValue::Bool(true), None, false));
                }
                let r = match eval_contract_expr_concrete(right, scope, ctx)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                Ok((MirValue::Bool(r), None, false))
            }
            BinOp::Implies => {
                let l = match eval_contract_expr_concrete(left, scope, ctx)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                if !l {
                    return Ok((MirValue::Bool(true), None, false));
                }
                let r = match eval_contract_expr_concrete(right, scope, ctx)? {
                    MirValue::Bool(b) => b,
                    _ => return Err(ConcreteEvalErr::Unsupported),
                };
                Ok((MirValue::Bool(r), None, false))
            }
            _ => {
                let (lv, lspec, llit) = eval_contract_expr_concrete_typed(left, scope, ctx)?;
                let (rv, rspec, _) = eval_contract_expr_concrete_typed(right, scope, ctx)?;
                let eff_spec = match (lspec, rspec) {
                    (None, Some(k)) if k.0 < 64 && llit => Some(k),
                    (Some((64, true)), Some(k)) if k.0 < 64 && llit => Some(k),
                    (Some(k), _) if k.0 < 64 => Some(k),
                    (_, Some(k)) if k.0 < 64 => Some(k),
                    _ => Some((64, true)),
                };
                let wrap_arith = |raw: i64| -> Result<(MirValue, Option<(u8, bool)>, bool), ConcreteEvalErr> {
                    let fin = match eff_spec {
                        Some((bits, signed)) if bits < 64 => eval_cast_int(raw, bits, signed)
                            .map_err(|_| ConcreteEvalErr::Unsupported)?,
                        _ => raw,
                    };
                    Ok((MirValue::Int(fin), eff_spec, false))
                };
                match (op, lv, rv) {
                    (BinOp::Add, MirValue::Int(a), MirValue::Int(b)) => wrap_arith(a.wrapping_add(b)),
                    (BinOp::Sub, MirValue::Int(a), MirValue::Int(b)) => wrap_arith(a.wrapping_sub(b)),
                    (BinOp::Mul, MirValue::Int(a), MirValue::Int(b)) => wrap_arith(a.wrapping_mul(b)),
                    (BinOp::Div, MirValue::Int(a), MirValue::Int(b)) => {
                        if b == 0 || (a == i64::MIN && b == -1) {
                            Err(ConcreteEvalErr::DivFault {
                                span_start: expr.span.start,
                                span_end: expr.span.end,
                            })
                        } else {
                            wrap_arith(a / b)
                        }
                    }
                    (BinOp::Mod, MirValue::Int(a), MirValue::Int(b)) => {
                        if b == 0 || (a == i64::MIN && b == -1) {
                            Err(ConcreteEvalErr::DivFault {
                                span_start: expr.span.start,
                                span_end: expr.span.end,
                            })
                        } else {
                            wrap_arith(a % b)
                        }
                    }
                    (BinOp::Eq, MirValue::Int(a), MirValue::Int(b)) => Ok((MirValue::Bool(a == b), None, false)),
                    (BinOp::Eq, MirValue::Bool(a), MirValue::Bool(b)) => Ok((MirValue::Bool(a == b), None, false)),
                    (BinOp::Ne, MirValue::Int(a), MirValue::Int(b)) => Ok((MirValue::Bool(a != b), None, false)),
                    (BinOp::Ne, MirValue::Bool(a), MirValue::Bool(b)) => Ok((MirValue::Bool(a != b), None, false)),
                    (BinOp::Lt, MirValue::Int(a), MirValue::Int(b)) => Ok((MirValue::Bool(a < b), None, false)),
                    (BinOp::Le, MirValue::Int(a), MirValue::Int(b)) => Ok((MirValue::Bool(a <= b), None, false)),
                    (BinOp::Gt, MirValue::Int(a), MirValue::Int(b)) => Ok((MirValue::Bool(a > b), None, false)),
                    (BinOp::Ge, MirValue::Int(a), MirValue::Int(b)) => Ok((MirValue::Bool(a >= b), None, false)),
                    _ => Err(ConcreteEvalErr::Unsupported),
                }
            }
        },
        ExprKind::If { cond, then_block, else_branch } => {
            if !then_block.stmts.is_empty() {
                return Err(ConcreteEvalErr::Unsupported);
            }
            let c = match eval_contract_expr_concrete(cond, scope, ctx)? {
                MirValue::Bool(b) => b,
                _ => return Err(ConcreteEvalErr::Unsupported),
            };
            if c {
                let tail = then_block.tail.as_deref().ok_or(ConcreteEvalErr::Unsupported)?;
                eval_contract_expr_concrete_typed(tail, scope, ctx)
            } else {
                let eb = else_branch.as_deref().ok_or(ConcreteEvalErr::Unsupported)?;
                eval_contract_expr_concrete_typed(eb, scope, ctx)
            }
        }
        ExprKind::Block(b) if b.stmts.is_empty() => {
            let tail = b.tail.as_deref().ok_or(ConcreteEvalErr::Unsupported)?;
            eval_contract_expr_concrete_typed(tail, scope, ctx)
        }
        _ => Err(ConcreteEvalErr::Unsupported),
    }
}

fn eval_contract_expr_concrete(
    expr: &Expr,
    scope: ConcreteScope<'_>,
    ctx: &MirVerifyCtx<'_>,
) -> Result<MirValue, ConcreteEvalErr> {
    eval_contract_expr_concrete_typed(expr, scope, ctx).map(|(v, _, _)| v)
}

#[derive(Debug)]
enum ConcreteTraceOutcome {
    Returned(MirValue),
    DivFault(DivCheckSite),
    LoopBaseFailed { loop_idx: usize, inv_idx: usize },
    DecreasesNonNegFailed { loop_idx: usize },
    DecreasesStrictFailed { loop_idx: usize },
    LoopStepFailed { loop_idx: usize, inv_idx: usize },
    CallPrecondFailed {
        bb: usize,
        inst_idx: usize,
        kind: CallPrecondKind,
        idx: usize,
    },
    Aborted,
}

fn scalar_val_in_spec_range(val: &MirValue, spec: ScalarSpec) -> bool {
    match (val, spec) {
        (MirValue::Bool(_), ScalarSpec::Bool) => true,
        (MirValue::Int(n), ScalarSpec::Int { bits, signed }) => {
            eval_cast_int(*n, bits, signed).ok() == Some(*n)
        }
        _ => false,
    }
}

/// Executes a Milestone-3 MIR function concretely with loop-specification and call-precondition
/// monitoring so any reported `MirVerifyOutcome::Refuted` counterexample on a function with loop
/// or interprocedural call abstractions is confirmed to correspond to an actual reachable execution.
fn run_concrete_mir_trace(
    mf: &MirFunction,
    loop_by_hdr: &BTreeMap<usize, usize>,
    args: &[MirValue],
    local_shapes: &BTreeMap<String, MirValShape>,
    ctx: &MirVerifyCtx<'_>,
    steps_left: &mut usize,
    monitor_specs: bool,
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

    loop {
        if *steps_left == 0 {
            return ConcreteTraceOutcome::Aborted;
        }
        *steps_left -= 1;

        if monitor_specs {
            if let Some(&loop_idx) = loop_by_hdr.get(&cur_bb) {
                let lp = &mf.loops[loop_idx];
                let is_backedge = prev_bb.is_some_and(|p| {
                    lp.loop_blocks.contains(&BlockId(p as u32))
                });
                let lscope = ConcreteScope::LoopSpec {
                    entry_var_map: &lp.entry_var_map,
                    locals: &locals,
                    local_shapes,
                    global_consts: ctx.global_consts,
                };
                if !is_backedge {
                    for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
                        match eval_contract_expr_concrete(inv_expr, lscope, ctx) {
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
                            let post_dec = match eval_contract_expr_concrete(dec_expr, lscope, ctx) {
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
                        match eval_contract_expr_concrete(inv_expr, lscope, ctx) {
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
                    let dec_res = match eval_contract_expr_concrete(dec_expr, lscope, ctx) {
                        Ok(MirValue::Int(d)) => Ok(d),
                        Err(e @ ConcreteEvalErr::DivFault { .. }) => Err(e),
                        _ => Err(ConcreteEvalErr::Unsupported),
                    };
                    active_loop_dec = Some((loop_idx, dec_res));
                } else {
                    active_loop_dec = None;
                }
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
                MirInst::CastInt { dst, operand, bits, signed } => {
                    let Some(MirValue::Int(n)) = vals.get(operand) else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    let Ok(res) = eval_cast_int(*n, *bits, *signed) else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    vals.insert(*dst, MirValue::Int(res));
                }
                MirInst::AllocRecord { dst, record, fields, .. } => {
                    let mut map = BTreeMap::new();
                    for (fname, fval) in fields {
                        let Some(v) = vals.get(fval).cloned() else {
                            return ConcreteTraceOutcome::Aborted;
                        };
                        map.insert(fname.clone(), v);
                    }
                    vals.insert(
                        *dst,
                        MirValue::Record {
                            name: record.clone(),
                            fields: map,
                        },
                    );
                }
                MirInst::FieldLoad { dst, target, field, .. } => {
                    let Some(MirValue::Record { fields, .. }) = vals.get(target) else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    let Some(fv) = fields.get(field).cloned() else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    vals.insert(*dst, fv);
                }
                MirInst::FieldStore { dst, target, field, val } => {
                    let Some(MirValue::Record { name, fields }) = vals.get(target).cloned() else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    let Some(nv) = vals.get(val).cloned() else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    let mut fields = fields;
                    if !fields.contains_key(field) {
                        return ConcreteTraceOutcome::Aborted;
                    }
                    fields.insert(field.clone(), nv);
                    vals.insert(*dst, MirValue::Record { name, fields });
                }
                MirInst::Call { dst, callee, args: cargs, .. } => {
                    let mut eval_args = Vec::with_capacity(cargs.len());
                    for a in cargs {
                        let Some(v) = vals.get(a).cloned() else {
                            return ConcreteTraceOutcome::Aborted;
                        };
                        eval_args.push(v);
                    }
                    let (Some(callee_decl), Some(callee_mf)) = (
                        ctx.decl_map.get(callee).copied(),
                        ctx.mir_fn_map.get(callee).copied(),
                    ) else {
                        return ConcreteTraceOutcome::Aborted;
                    };
                    if callee_decl.params.len() != eval_args.len() {
                        return ConcreteTraceOutcome::Aborted;
                    }
                    if monitor_specs {
                        let mut callee_param_map = BTreeMap::new();
                        let mut callee_param_shapes = BTreeMap::new();
                        for (pidx, (p, av)) in callee_decl.params.iter().zip(eval_args.iter()).enumerate() {
                            callee_param_map.insert(p.name.clone(), av.clone());
                            let Ok(resolved_p) = resolve_milestone3_type(&p.ty, ctx.type_aliases, ctx.records) else {
                                return ConcreteTraceOutcome::Aborted;
                            };
                            if let MirValShape::Scalar(spec) = resolved_p.shape {
                                if !scalar_val_in_spec_range(av, spec) {
                                    return ConcreteTraceOutcome::CallPrecondFailed {
                                        bb: cur_bb,
                                        inst_idx,
                                        kind: CallPrecondKind::NarrowArgRange,
                                        idx: pidx,
                                    };
                                }
                            }
                            callee_param_shapes.insert(p.name.clone(), resolved_p.shape);
                        }
                        let mut alias_idx = 0usize;
                        for (p, av) in callee_decl.params.iter().zip(eval_args.iter()) {
                            let Ok(resolved_p) = resolve_milestone3_type(&p.ty, ctx.type_aliases, ctx.records) else {
                                return ConcreteTraceOutcome::Aborted;
                            };
                            for pred in &resolved_p.predicates {
                                match eval_contract_expr_concrete(
                                    pred,
                                    ConcreteScope::AliasDecl {
                                        global_consts: ctx.global_consts,
                                        self_val: av,
                                        self_shape: &resolved_p.shape,
                                    },
                                    ctx,
                                ) {
                                    Ok(MirValue::Bool(true)) => {}
                                    Ok(MirValue::Bool(false)) => {
                                        return ConcreteTraceOutcome::CallPrecondFailed {
                                            bb: cur_bb,
                                            inst_idx,
                                            kind: CallPrecondKind::AliasParamPred,
                                            idx: alias_idx,
                                        };
                                    }
                                    Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                                        return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                            origin: DivOrigin::CallPrecond {
                                                bb: cur_bb,
                                                inst_idx,
                                                kind: CallPrecondKind::AliasParamPred,
                                                idx: alias_idx,
                                            },
                                            span_start,
                                            span_end,
                                        });
                                    }
                                    _ => return ConcreteTraceOutcome::Aborted,
                                }
                                alias_idx += 1;
                            }
                        }
                        let mut inline_idx = 0usize;
                        for (p, av) in callee_decl.params.iter().zip(eval_args.iter()) {
                            if let Some(ipred) = &p.predicate {
                                let Some(pshape) = callee_param_shapes.get(&p.name) else {
                                    return ConcreteTraceOutcome::Aborted;
                                };
                                match eval_contract_expr_concrete(
                                    ipred,
                                    ConcreteScope::FnContract {
                                        params: &callee_param_map,
                                        param_shapes: &callee_param_shapes,
                                        global_consts: ctx.global_consts,
                                        result_val: None,
                                        self_val: Some((av, pshape)),
                                    },
                                    ctx,
                                ) {
                                    Ok(MirValue::Bool(true)) => {}
                                    Ok(MirValue::Bool(false)) => {
                                        return ConcreteTraceOutcome::CallPrecondFailed {
                                            bb: cur_bb,
                                            inst_idx,
                                            kind: CallPrecondKind::InlineParamPred,
                                            idx: inline_idx,
                                        };
                                    }
                                    Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                                        return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                            origin: DivOrigin::CallPrecond {
                                                bb: cur_bb,
                                                inst_idx,
                                                kind: CallPrecondKind::InlineParamPred,
                                                idx: inline_idx,
                                            },
                                            span_start,
                                            span_end,
                                        });
                                    }
                                    _ => return ConcreteTraceOutcome::Aborted,
                                }
                                inline_idx += 1;
                            }
                        }
                        for (ridx, req) in callee_decl.requires.iter().enumerate() {
                            match eval_contract_expr_concrete(
                                req,
                                ConcreteScope::FnContract {
                                    params: &callee_param_map,
                                    param_shapes: &callee_param_shapes,
                                    global_consts: ctx.global_consts,
                                    result_val: None,
                                    self_val: None,
                                },
                                ctx,
                            ) {
                                Ok(MirValue::Bool(true)) => {}
                                Ok(MirValue::Bool(false)) => {
                                    return ConcreteTraceOutcome::CallPrecondFailed {
                                        bb: cur_bb,
                                        inst_idx,
                                        kind: CallPrecondKind::Requires,
                                        idx: ridx,
                                    };
                                }
                                Err(ConcreteEvalErr::DivFault { span_start, span_end }) => {
                                    return ConcreteTraceOutcome::DivFault(DivCheckSite {
                                        origin: DivOrigin::CallPrecond {
                                            bb: cur_bb,
                                            inst_idx,
                                            kind: CallPrecondKind::Requires,
                                            idx: ridx,
                                        },
                                        span_start,
                                        span_end,
                                    });
                                }
                                _ => return ConcreteTraceOutcome::Aborted,
                            }
                        }
                    }
                    let empty_loops = BTreeMap::new();
                    let empty_lshapes = BTreeMap::new();
                    match run_concrete_mir_trace(callee_mf, &empty_loops, &eval_args, &empty_lshapes, ctx, steps_left, false) {
                        ConcreteTraceOutcome::Returned(rv) => {
                            vals.insert(*dst, rv);
                        }
                        _ => return ConcreteTraceOutcome::Aborted,
                    }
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
    param_shapes: &BTreeMap<String, MirValShape>,
    alias_param_preds: &[(String, Expr)],
    inline_param_preds: &[(String, Expr)],
    ctx: &MirVerifyCtx<'_>,
) -> ConcretePrecondStatus {
    let mut faults: Vec<DivCheckSite> = Vec::new();
    for (idx, (pname, pred)) in alias_param_preds.iter().enumerate() {
        let (Some(sv), Some(ssh)) = (param_map.get(pname), param_shapes.get(pname)) else {
            return ConcretePrecondStatus::Violated;
        };
        match eval_contract_expr_concrete(
            pred,
            ConcreteScope::AliasDecl {
                global_consts: ctx.global_consts,
                self_val: sv,
                self_shape: ssh,
            },
            ctx,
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
    for (idx, (pname, pred)) in inline_param_preds.iter().enumerate() {
        let (Some(sv), Some(ssh)) = (param_map.get(pname), param_shapes.get(pname)) else {
            return ConcretePrecondStatus::Violated;
        };
        match eval_contract_expr_concrete(
            pred,
            ConcreteScope::FnContract {
                params: param_map,
                param_shapes,
                global_consts: ctx.global_consts,
                result_val: None,
                self_val: Some((sv, ssh)),
            },
            ctx,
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
                param_shapes,
                global_consts: ctx.global_consts,
                result_val: None,
                self_val: None,
            },
            ctx,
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
    CallPrecond {
        bb: usize,
        inst_idx: usize,
        kind: CallPrecondKind,
        idx: usize,
    },
    Ensures(&'a Expr),
    ReturnAliasPred(&'a Expr),
}

#[allow(clippy::too_many_arguments)]
fn confirm_or_unknown_with_abstraction(
    clause: String,
    raw_model: BTreeMap<String, String>,
    check: ConcreteGoalCheck<'_>,
    fdecl: &FnDecl,
    mf: &MirFunction,
    loop_by_hdr: &BTreeMap<usize, usize>,
    param_shapes: &BTreeMap<String, MirValShape>,
    local_shapes: &BTreeMap<String, MirValShape>,
    ret_shape: &MirValShape,
    alias_param_preds: &[(String, Expr)],
    inline_param_preds: &[(String, Expr)],
    ctx: &MirVerifyCtx<'_>,
) -> MirVerifyOutcome {
    let Some((args, param_map)) = extract_concrete_params(fdecl, param_shapes, &raw_model) else {
        return MirVerifyOutcome::Unknown(format!(
            "{} could not be proved from loop/call abstraction (concrete input extraction failed)",
            clause
        ));
    };
    match concrete_entry_preconditions_status(
        fdecl,
        &param_map,
        param_shapes,
        alias_param_preds,
        inline_param_preds,
        ctx,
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
                "{} could not be proved from loop/call abstraction (entry precondition division fault at different site)",
                clause
            ));
        }
        ConcretePrecondStatus::Violated => {
            return MirVerifyOutcome::Unknown(format!(
                "{} could not be proved from loop/call abstraction (model does not satisfy entry preconditions)",
                clause
            ));
        }
    }
    let mut steps_left = 200_000usize;
    let trace = run_concrete_mir_trace(mf, loop_by_hdr, &args, local_shapes, ctx, &mut steps_left, true);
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
                param_shapes,
                global_consts: ctx.global_consts,
                result_val: Some((&actual_ret, ret_shape)),
                self_val: None,
            };
            if eval_contract_expr_concrete(expr, scope, ctx)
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
                    "{} could not be proved from loop/call abstraction (concrete execution did not fault at same site)",
                    clause
                ))
            }
        }
        (
            ConcreteGoalCheck::ReturnAliasDivSafety { pred, site },
            ConcreteTraceOutcome::Returned(actual_ret),
        ) => {
            let scope = ConcreteScope::AliasDecl {
                global_consts: ctx.global_consts,
                self_val: &actual_ret,
                self_shape: ret_shape,
            };
            if eval_contract_expr_concrete(pred, scope, ctx)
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
                    "{} could not be proved from loop/call abstraction (concrete execution did not fault at same site)",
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
        (
            ConcreteGoalCheck::CallPrecond { bb, inst_idx, kind, idx },
            ConcreteTraceOutcome::CallPrecondFailed {
                bb: fbb,
                inst_idx: fii,
                kind: fk,
                idx: fi,
            },
        ) if fbb == bb && fii == inst_idx && fk == kind && fi == idx => MirVerifyOutcome::Refuted {
            clause,
            counterexample: concrete_param_counterexample(&param_map, None),
        },
        (ConcreteGoalCheck::Ensures(expr), ConcreteTraceOutcome::Returned(actual_ret)) => {
            let scope = ConcreteScope::FnContract {
                params: &param_map,
                param_shapes,
                global_consts: ctx.global_consts,
                result_val: Some((&actual_ret, ret_shape)),
                self_val: None,
            };
            if eval_contract_expr_concrete(expr, scope, ctx) == Ok(MirValue::Bool(false)) {
                MirVerifyOutcome::Refuted {
                    clause,
                    counterexample: concrete_param_counterexample(&param_map, Some(&actual_ret)),
                }
            } else {
                MirVerifyOutcome::Unknown(format!(
                    "{} could not be proved from loop/call abstraction (concrete execution satisfied contract)",
                    clause
                ))
            }
        }
        (ConcreteGoalCheck::ReturnAliasPred(pred), ConcreteTraceOutcome::Returned(actual_ret)) => {
            let scope = ConcreteScope::AliasDecl {
                global_consts: ctx.global_consts,
                self_val: &actual_ret,
                self_shape: ret_shape,
            };
            if eval_contract_expr_concrete(pred, scope, ctx) == Ok(MirValue::Bool(false)) {
                MirVerifyOutcome::Refuted {
                    clause,
                    counterexample: concrete_param_counterexample(&param_map, Some(&actual_ret)),
                }
            } else {
                MirVerifyOutcome::Unknown(format!(
                    "{} could not be proved from loop/call abstraction (concrete execution satisfied refinement)",
                    clause
                ))
            }
        }
        _ => MirVerifyOutcome::Unknown(format!(
            "{} could not be proved from loop/call abstraction (solver model not confirmed on concrete execution)",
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
    entry_locals: &BTreeMap<String, SymVal>,
    outer_val_smt: &BTreeMap<MirVal, SymVal>,
    outer_val_shapes: &BTreeMap<MirVal, MirValShape>,
    local_shapes: &BTreeMap<String, MirValShape>,
    ctx: &MirVerifyCtx<'_>,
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
    let mut sub_val_smt: BTreeMap<MirVal, SymVal> = outer_val_smt.clone();
    let mut sub_val_shapes: BTreeMap<MirVal, MirValShape> = outer_val_shapes.clone();
    let mut sub_local_shapes: BTreeMap<String, MirValShape> = local_shapes.clone();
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
                let shapes: Vec<&MirValShape> = edges.iter().map(|e| &e.arg_shapes[pi]).collect();
                let unified = unify_mir_val_shapes(&shapes)?;
                let pairs: Vec<(&str, &SymVal)> = edges
                    .iter()
                    .map(|e| (e.edge_cond.as_str(), &e.args[pi]))
                    .collect();
                let vsym = format!("__mir_le_{}_v_{}", loop_idx, bp.val.0);
                let merged = merge_sym_vals(&vsym, &rc_sym, &unified, &pairs, decls, assertions)?;
                sub_val_smt.insert(bp.val, merged);
                sub_val_shapes.insert(bp.val, unified);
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
                    let Some(shape) = sub_local_shapes.get(&slot).cloned() else {
                        return Err(format!("local slot `{}` has unsupported MIR type", slot));
                    };
                    let msym = format!("__mir_le_{}_slot_{}_{}", loop_idx, bi, sub_merge_counter);
                    sub_merge_counter += 1;
                    let pairs: Vec<(&str, &SymVal)> = edges
                        .iter()
                        .map(|e| (e.edge_cond.as_str(), &e.locals[&slot]))
                        .collect();
                    let merged = merge_sym_vals(&msym, &rc_sym, &shape, &pairs, decls, assertions)?;
                    merged_locals.insert(slot, merged);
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
                    sub_val_smt.insert(*dst, SymVal::Scalar(lit));
                    sub_val_shapes.insert(*dst, MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }));
                }
                MirInst::ConstBool { dst, val } => {
                    sub_val_smt.insert(*dst, SymVal::Scalar(if *val { "true".into() } else { "false".into() }));
                    sub_val_shapes.insert(*dst, MirValShape::Scalar(ScalarSpec::Bool));
                }
                MirInst::ConstUnit { .. } | MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. } => return Err(reason.clone()),
                MirInst::LoadLocal { dst, name, ty, .. } => {
                    let Some(cur) = cur_locals.get(name).cloned() else {
                        return Err(format!("load of uninitialized/external local `{}` in loop cond", name));
                    };
                    let shape = if let Some(sh) = sub_local_shapes.get(name).cloned() {
                        sh
                    } else {
                        MirValShape::Scalar(mir_ty_to_scalar_spec(*ty)?)
                    };
                    sub_val_smt.insert(*dst, cur);
                    sub_val_shapes.insert(*dst, shape);
                }
                MirInst::StoreLocal { name, val } => {
                    let (Some(v), Some(sh)) = (sub_val_smt.get(val).cloned(), sub_val_shapes.get(val).cloned()) else {
                        return Err(format!("store of unsupported value %{} in loop cond", val.0));
                    };
                    sub_local_shapes.entry(name.clone()).or_insert(sh);
                    cur_locals.insert(name.clone(), v);
                }
                MirInst::CastInt { dst, operand, bits, signed } => {
                    let Some(ov) = sub_val_smt.get(operand).and_then(SymVal::as_scalar) else {
                        return Err("missing cast operand in loop cond".into());
                    };
                    if !matches!(sub_val_shapes.get(operand), Some(MirValShape::Scalar(ScalarSpec::Int { .. }))) {
                        return Err("cast requires integer operand in loop cond".into());
                    }
                    let expr_s = encode_cast_int_smt(ov, *bits, *signed)?;
                    let vsym = format!("__mir_le_{}_v_{}", loop_idx, dst.0);
                    decls.push(format!("(declare-const {} Int)", vsym));
                    assertions.push(assert_under_cond(&rc, &format!("(= {} {})", vsym, expr_s)));
                    sub_val_smt.insert(*dst, SymVal::Scalar(vsym));
                    sub_val_shapes.insert(
                        *dst,
                        MirValShape::Scalar(ScalarSpec::Int { bits: *bits, signed: *signed }),
                    );
                }
                MirInst::AllocRecord { dst, record, fields, .. } => {
                    let Some(rdecl) = ctx.records.get(record).copied() else {
                        return Err(format!("unknown record `{}` in loop cond", record));
                    };
                    let MirValShape::Record { name, fields: expected } =
                        resolve_flat_scalar_record(rdecl, ctx.type_aliases)?
                    else {
                        return Err(format!("record `{}` is not flat scalar in loop cond", record));
                    };
                    if fields.len() != expected.len() {
                        return Err(format!("incomplete record `{}` in loop cond", record));
                    }
                    let mut fvals = BTreeMap::new();
                    for (fnm, fv) in fields {
                        let Some(fs) = sub_val_smt.get(fv).and_then(SymVal::as_scalar) else {
                            return Err(format!("non-scalar field `{}` in loop cond", fnm));
                        };
                        if !expected.contains_key(fnm) {
                            return Err(format!("unknown field `{}` in loop cond", fnm));
                        }
                        fvals.insert(fnm.clone(), fs.to_string());
                    }
                    sub_val_smt.insert(*dst, SymVal::Record { name: name.clone(), fields: fvals });
                    sub_val_shapes.insert(*dst, MirValShape::Record { name, fields: expected });
                }
                MirInst::FieldLoad { dst, target, field, .. } => {
                    let (
                        Some(SymVal::Record { fields, .. }),
                        Some(MirValShape::Record { fields: fshapes, .. }),
                    ) = (sub_val_smt.get(target), sub_val_shapes.get(target))
                    else {
                        return Err("field load on non-record in loop cond".into());
                    };
                    let (Some(fv), Some(&fspec)) = (fields.get(field), fshapes.get(field)) else {
                        return Err(format!("missing field `{}` in loop cond", field));
                    };
                    sub_val_smt.insert(*dst, SymVal::Scalar(fv.clone()));
                    sub_val_shapes.insert(*dst, MirValShape::Scalar(fspec));
                }
                MirInst::FieldStore { dst, target, field, val } => {
                    let (
                        Some(SymVal::Record { name, fields }),
                        Some(MirValShape::Record { fields: fshapes, .. }),
                    ) = (sub_val_smt.get(target).cloned(), sub_val_shapes.get(target).cloned())
                    else {
                        return Err("field store on non-record in loop cond".into());
                    };
                    let Some(nv) = sub_val_smt.get(val).and_then(SymVal::as_scalar) else {
                        return Err("non-scalar field store value in loop cond".into());
                    };
                    if !fshapes.contains_key(field) {
                        return Err(format!("unknown field `{}` in loop cond", field));
                    }
                    let mut fields = fields;
                    fields.insert(field.clone(), nv.to_string());
                    sub_val_smt.insert(*dst, SymVal::Record { name: name.clone(), fields });
                    sub_val_shapes.insert(*dst, MirValShape::Record { name, fields: fshapes });
                }
                MirInst::UnaryOp { dst, op, operand, ty } => {
                    let Some(ov) = sub_val_smt.get(operand).and_then(SymVal::as_scalar) else {
                        return Err("missing unary operand in loop cond".into());
                    };
                    let spec = mir_ty_to_scalar_spec(*ty)?;
                    let expr_s = match op.as_str() {
                        "Neg" => encode_wrap64_neg(ov),
                        "Not" => format!("(not {})", ov),
                        other => return Err(format!("unary op `{}` not supported in loop cond", other)),
                    };
                    let vsym = format!("__mir_le_{}_v_{}", loop_idx, dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, spec.smt_ty()));
                    assertions.push(assert_under_cond(&rc, &format!("(= {} {})", vsym, expr_s)));
                    sub_val_smt.insert(*dst, SymVal::Scalar(vsym));
                    sub_val_shapes.insert(*dst, MirValShape::Scalar(spec));
                }
                MirInst::BinOp { dst, op, lhs, rhs, ty, .. } => {
                    let (Some(lv), Some(rv)) = (
                        sub_val_smt.get(lhs).and_then(SymVal::as_scalar),
                        sub_val_smt.get(rhs).and_then(SymVal::as_scalar),
                    ) else {
                        return Err("missing binop operand in loop cond".into());
                    };
                    let spec = mir_ty_to_scalar_spec(*ty)?;
                    let expr_s = match op.as_str() {
                        "Add" => encode_wrap64_add(lv, rv),
                        "Sub" => encode_wrap64_sub(lv, rv),
                        "Mul" => {
                            *has_nonlinear = true;
                            mul_overflow_checks.push((rc.clone(), lv.to_string(), rv.to_string()));
                            format!("(* {} {})", lv, rv)
                        }
                        "Div" => {
                            *has_nonlinear = true;
                            div_checks.push(TaggedDivCheck {
                                guard: rc.clone(),
                                lhs: lv.to_string(),
                                denom: rv.to_string(),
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
                                lhs: lv.to_string(),
                                denom: rv.to_string(),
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
                    decls.push(format!("(declare-const {} {})", vsym, spec.smt_ty()));
                    assertions.push(assert_under_cond(&rc, &format!("(= {} {})", vsym, expr_s)));
                    sub_val_smt.insert(*dst, SymVal::Scalar(vsym));
                    sub_val_shapes.insert(*dst, MirValShape::Scalar(spec));
                }
                other => {
                    return Err(format!("MIR instruction `{:?}` not supported in loop cond", other));
                }
            }
        }

        let mut dispatch_edge = |target: BlockId, edge_cond: String, args: &[MirVal], locs: BTreeMap<String, SymVal>| -> Result<(), String> {
            let ti = target.0 as usize;
            if Some(ti) == body_idx {
                enter_conds.push(edge_cond);
                Ok(())
            } else if Some(ti) == exit_idx {
                zero_exit_conds.push(edge_cond);
                Ok(())
            } else if lp.cond_blocks.contains(&target) {
                let mut eargs = Vec::with_capacity(args.len());
                let mut eshapes = Vec::with_capacity(args.len());
                for a in args {
                    let s = sub_val_smt
                        .get(a)
                        .cloned()
                        .ok_or_else(|| format!("missing edge arg %{} in loop cond", a.0))?;
                    let sh = sub_val_shapes
                        .get(a)
                        .cloned()
                        .ok_or_else(|| format!("missing edge arg shape %{} in loop cond", a.0))?;
                    eargs.push(s);
                    eshapes.push(sh);
                }
                sub_incoming.entry(ti).or_default().push(IncomingEdge {
                    edge_cond,
                    args: eargs,
                    arg_shapes: eshapes,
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
                    .and_then(SymVal::as_scalar)
                    .ok_or_else(|| "missing branch cond in loop cond".to_string())?
                    .to_string();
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
    ctx: &MirVerifyCtx<'_>,
) -> MirVerifyOutcome {
    // 0. Pre-lowering AST subset check (Fail-Closed BEFORE any semantic detail can be lost!).
    if let Err(reason) = check_ast_milestone3_subset(fdecl, ctx) {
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
    let resolved_ret = match resolve_milestone3_type(ret_ty_ast, ctx.type_aliases, ctx.records) {
        Ok(r) => r,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };
    let ret_shape = resolved_ret.shape.clone();
    let ret_sym_val = match &ret_shape {
        MirValShape::Scalar(_) => SymVal::Scalar("__mir_result".into()),
        MirValShape::Record { name, fields } => {
            let mut fs = BTreeMap::new();
            for fname in fields.keys() {
                fs.insert(fname.clone(), format!("__mir_result__fld__{}", smt_ident(fname)));
            }
            SymVal::Record {
                name: name.clone(),
                fields: fs,
            }
        }
    };

    let (topo, loop_by_hdr) = match topological_order_without_backedges(mf) {
        Ok(o) => o,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };

    // 3. Build shared SMT header, exact integer bounds, declaration-scoped alias predicates,
    //    function-scoped inline parameter predicates, and `requires`.
    let mut decls: Vec<String> = Vec::new();
    let mut assertions: Vec<String> = Vec::new();
    let mut model_vars: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut param_vals: BTreeMap<String, (SymVal, MirValShape)> = BTreeMap::new();
    let mut param_shapes: BTreeMap<String, MirValShape> = BTreeMap::new();
    let mut init_locals: BTreeMap<String, SymVal> = BTreeMap::new();
    let mut local_shapes: BTreeMap<String, MirValShape> = BTreeMap::new();
    let mut alias_param_preds: Vec<(String, Expr)> = Vec::new();
    let mut inline_param_preds: Vec<(String, Expr)> = Vec::new();

    for p in &fdecl.params {
        let resolved_p = match resolve_milestone3_type(&p.ty, ctx.type_aliases, ctx.records) {
            Ok(r) => r,
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        };
        let pfx = format!("__mir_param_{}", smt_ident(&p.name));
        let psym = declare_shape_symbols(
            &pfx,
            &resolved_p.shape,
            &mut decls,
            &mut assertions,
            &mut model_vars,
            true,
        );
        param_vals.insert(p.name.clone(), (psym.clone(), resolved_p.shape.clone()));
        param_shapes.insert(p.name.clone(), resolved_p.shape.clone());
        init_locals.insert(p.name.clone(), psym);
        local_shapes.insert(p.name.clone(), resolved_p.shape);
        for pred in resolved_p.predicates {
            alias_param_preds.push((p.name.clone(), pred));
        }
        if let Some(inline_pred) = &p.predicate {
            inline_param_preds.push((p.name.clone(), inline_pred.clone()));
        }
    }

    for (slot, &lty) in &mf.local_types {
        if !local_shapes.contains_key(slot) {
            if let Ok(spec) = mir_ty_to_scalar_spec(lty) {
                local_shapes.insert(slot.clone(), MirValShape::Scalar(spec));
            }
        }
    }

    let mut entry_div_checks: Vec<TaggedDivCheck> = Vec::new();
    let mut entry_mul_checks: Vec<(String, String, String)> = Vec::new();
    let mut has_nonlinear = false;

    // 3a. Encode type-alias parameter predicates strictly at declaration scope (`AliasDecl`)!
    for (idx, (pname, pred)) in alias_param_preds.iter().enumerate() {
        let Some((psym, pshape)) = param_vals.get(pname) else {
            return MirVerifyOutcome::Unsupported(format!("missing param `{}`", pname));
        };
        let mut pacc = ContractEncodeAcc::default();
        let scope = ContractScope::AliasDecl {
            self_val: Some((psym, pshape)),
            global_consts: ctx.global_consts,
        };
        match encode_contract_bool(pred, scope, ctx.type_aliases, ctx.records, "true", &mut pacc) {
            Ok(s) => assertions.push(format!("(assert {})", s)),
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        }
        has_nonlinear |= pacc.has_nonlinear;
        entry_div_checks.extend(tag_contract_divs(&pacc.div_checks, DivOrigin::EntryAliasPred(idx)));
        entry_mul_checks.extend(pacc.mul_overflow_checks);
    }

    // 3b. Encode inline parameter predicates (`x Int where self > y`) at function scope.
    for (idx, (pname, pred)) in inline_param_preds.iter().enumerate() {
        let Some((psym, pshape)) = param_vals.get(pname) else {
            return MirVerifyOutcome::Unsupported(format!("missing param `{}`", pname));
        };
        let mut pacc = ContractEncodeAcc::default();
        let scope = ContractScope::FnContract {
            params: &param_vals,
            global_consts: ctx.global_consts,
            result_val: None,
            self_val: Some((psym, pshape)),
        };
        match encode_contract_bool(pred, scope, ctx.type_aliases, ctx.records, "true", &mut pacc) {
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
            params: &param_vals,
            global_consts: ctx.global_consts,
            result_val: None,
            self_val: None,
        };
        match encode_contract_bool(req, scope, ctx.type_aliases, ctx.records, "true", &mut racc) {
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
    let mut val_smt: BTreeMap<MirVal, SymVal> = BTreeMap::new();
    let mut val_shapes: BTreeMap<MirVal, MirValShape> = BTreeMap::new();
    let mut return_sites: Vec<(String, Option<SymVal>)> = Vec::new();
    let mut div_checks: Vec<TaggedDivCheck> = entry_div_checks;
    let mut mul_overflow_checks: Vec<(String, String, String)> = entry_mul_checks;
    let mut loop_states: Vec<Option<LoopIterState>> = (0..mf.loops.len()).map(|_| None).collect();
    let mut loop_backedges: Vec<LoopBackedge> = Vec::new();
    let mut merge_sym_counter = 0usize;
    let mut call_id_counter = 0usize;
    let mut saw_any_loop = false;
    let mut saw_any_call = false;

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

            // Bind each block parameter via linear `ite` over incoming edges (scalar or record).
            for (pi, bp) in bb.params.iter().enumerate() {
                let shapes: Vec<&MirValShape> = edges.iter().map(|e| &e.arg_shapes[pi]).collect();
                let unified = match unify_mir_val_shapes(&shapes) {
                    Ok(u) => u,
                    Err(e) => return MirVerifyOutcome::Unsupported(e),
                };
                let pairs: Vec<(&str, &SymVal)> = edges
                    .iter()
                    .map(|e| (e.edge_cond.as_str(), &e.args[pi]))
                    .collect();
                let vsym = format!("__mir_v_{}", bp.val.0);
                let merged = match merge_sym_vals(
                    &vsym,
                    &rc_sym,
                    &unified,
                    &pairs,
                    &mut decls,
                    &mut assertions,
                ) {
                    Ok(m) => m,
                    Err(e) => return MirVerifyOutcome::Unsupported(e),
                };
                val_smt.insert(bp.val, merged);
                val_shapes.insert(bp.val, unified);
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
                    let Some(shape) = local_shapes.get(&slot).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "local slot `{}` has unsupported MIR type",
                            slot
                        ));
                    };
                    let msym = format!("__mir_slot_{}_{}", bi, merge_sym_counter);
                    merge_sym_counter += 1;
                    let pairs: Vec<(&str, &SymVal)> = edges
                        .iter()
                        .map(|e| (e.edge_cond.as_str(), &e.locals[&slot]))
                        .collect();
                    let merged = match merge_sym_vals(
                        &msym,
                        &rc_sym,
                        &shape,
                        &pairs,
                        &mut decls,
                        &mut assertions,
                    ) {
                        Ok(m) => m,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    merged_locals.insert(slot, merged);
                }
            }
            (rc_sym, merged_locals)
        };

        // 4a. Inductive loop header entry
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
                    local_shapes: &local_shapes,
                    global_consts: ctx.global_consts,
                };
                let inv_smt = match encode_contract_bool(
                    inv_expr,
                    scope,
                    ctx.type_aliases,
                    ctx.records,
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
                    if saw_any_loop || saw_any_call {
                        if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                            return confirm_or_unknown_with_abstraction(
                                clause,
                                counterexample,
                                ConcreteGoalCheck::DivSafety(div_site),
                                fdecl,
                                mf,
                                &loop_by_hdr,
                                &param_shapes, &local_shapes, &ret_shape,
                                &alias_param_preds,
                                &inline_param_preds,
                                ctx,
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
                        if saw_any_loop || saw_any_call {
                            return confirm_or_unknown_with_abstraction(
                                label,
                                m,
                                ConcreteGoalCheck::LoopBase { loop_idx, inv_idx },
                                fdecl,
                                mf,
                                &loop_by_hdr,
                                &param_shapes, &local_shapes, &ret_shape,
                                &alias_param_preds,
                                &inline_param_preds,
                                ctx,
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
                &val_shapes,
                &local_shapes,
                ctx,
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
                        arg_shapes: Vec::new(),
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
                let Some(shape) = local_shapes.get(slot).cloned() else {
                    return MirVerifyOutcome::Unsupported(format!(
                        "loop-modified local slot `{}` has unsupported MIR type",
                        slot
                    ));
                };
                let pfx = format!("__mir_loop_{}_{}", loop_idx, smt_ident(slot));
                let isym = declare_shape_symbols(
                    &pfx,
                    &shape,
                    &mut decls,
                    &mut assertions,
                    &mut model_vars,
                    true,
                );
                iter_locals.insert(slot.clone(), isym);
            }

            // Step C: Assume `enter_rc => inv(iter_locals)` sequentially.
            for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
                let mut inv_iter_acc = ContractEncodeAcc::default();
                let scope = ContractScope::LoopSpec {
                    entry_var_map: &lp.entry_var_map,
                    locals: &iter_locals,
                    local_shapes: &local_shapes,
                    global_consts: ctx.global_consts,
                };
                let inv_iter_smt = match encode_contract_bool(
                    inv_expr,
                    scope,
                    ctx.type_aliases,
                    ctx.records,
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
                            return confirm_or_unknown_with_abstraction(
                                clause,
                                counterexample,
                                ConcreteGoalCheck::DivSafety(div_site),
                                fdecl,
                                mf,
                                &loop_by_hdr,
                                &param_shapes, &local_shapes, &ret_shape,
                                &alias_param_preds,
                                &inline_param_preds,
                                ctx,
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
                local_shapes: &local_shapes,
                global_consts: ctx.global_consts,
            };
            let dec_pre_smt = match encode_contract_int(
                dec_expr,
                scope,
                ctx.type_aliases,
                ctx.records,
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
                    val_smt.insert(*dst, SymVal::Scalar(lit));
                    val_shapes.insert(*dst, MirValShape::Scalar(ScalarSpec::Int { bits: 64, signed: true }));
                }
                MirInst::ConstBool { dst, val } => {
                    val_smt.insert(*dst, SymVal::Scalar(if *val { "true".into() } else { "false".into() }));
                    val_shapes.insert(*dst, MirValShape::Scalar(ScalarSpec::Bool));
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
                    let shape = if let Some(sh) = local_shapes.get(name).cloned() {
                        sh
                    } else {
                        match mir_ty_to_scalar_spec(*ty) {
                            Ok(sp) => MirValShape::Scalar(sp),
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        }
                    };
                    val_smt.insert(*dst, cur);
                    val_shapes.insert(*dst, shape);
                }
                MirInst::StoreLocal { name, val } => {
                    let (Some(v), Some(sh)) = (val_smt.get(val).cloned(), val_shapes.get(val).cloned()) else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "store of unsupported value %{}",
                            val.0
                        ));
                    };
                    local_shapes.entry(name.clone()).or_insert(sh);
                    cur_locals.insert(name.clone(), v);
                }
                MirInst::CastInt { dst, operand, bits, signed } => {
                    let Some(ov) = val_smt.get(operand).and_then(SymVal::as_scalar) else {
                        return MirVerifyOutcome::Unsupported("missing cast operand".into());
                    };
                    if !matches!(val_shapes.get(operand), Some(MirValShape::Scalar(ScalarSpec::Int { .. }))) {
                        return MirVerifyOutcome::Unsupported("cast requires integer operand".into());
                    }
                    let expr_s = match encode_cast_int_smt(ov, *bits, *signed) {
                        Ok(s) => s,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} Int)", vsym));
                    assertions.push(assert_under_cond(&reach_cond, &format!("(= {} {})", vsym, expr_s)));
                    val_smt.insert(*dst, SymVal::Scalar(vsym));
                    val_shapes.insert(
                        *dst,
                        MirValShape::Scalar(ScalarSpec::Int { bits: *bits, signed: *signed }),
                    );
                }
                MirInst::AllocRecord { dst, record, fields, .. } => {
                    let Some(rdecl) = ctx.records.get(record).copied() else {
                        return MirVerifyOutcome::Unsupported(format!("unknown record `{}`", record));
                    };
                    let rec_shape = match resolve_flat_scalar_record(rdecl, ctx.type_aliases) {
                        Ok(sh) => sh,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    let MirValShape::Record { name, fields: expected } = rec_shape else {
                        return MirVerifyOutcome::Unsupported(format!("record `{}` is not flat scalar", record));
                    };
                    if fields.len() != expected.len() {
                        return MirVerifyOutcome::Unsupported(format!(
                            "record `{}` missing fields in AllocRecord",
                            record
                        ));
                    }
                    let mut fvals = BTreeMap::new();
                    for (fnm, fv) in fields {
                        let Some(&fspec) = expected.get(fnm) else {
                            return MirVerifyOutcome::Unsupported(format!("unknown field `{}`", fnm));
                        };
                        let (Some(fs), Some(fsh)) = (
                            val_smt.get(fv).and_then(SymVal::as_scalar),
                            val_shapes.get(fv),
                        ) else {
                            return MirVerifyOutcome::Unsupported(format!("non-scalar field `{}`", fnm));
                        };
                        let sort_ok = match (fspec, fsh) {
                            (ScalarSpec::Int { .. }, MirValShape::Scalar(ScalarSpec::Int { .. }))
                            | (ScalarSpec::Bool, MirValShape::Scalar(ScalarSpec::Bool)) => true,
                            _ => false,
                        };
                        if !sort_ok {
                            return MirVerifyOutcome::Unsupported(format!(
                                "field `{}` of `{}` sort mismatch",
                                fnm, name
                            ));
                        }
                        fvals.insert(fnm.clone(), fs.to_string());
                    }
                    val_smt.insert(*dst, SymVal::Record { name: name.clone(), fields: fvals });
                    val_shapes.insert(*dst, MirValShape::Record { name, fields: expected });
                }
                MirInst::FieldLoad { dst, target, field, .. } => {
                    let (
                        Some(SymVal::Record { fields, .. }),
                        Some(MirValShape::Record { fields: fshapes, .. }),
                    ) = (val_smt.get(target), val_shapes.get(target))
                    else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "field load `.{}` on non-record value",
                            field
                        ));
                    };
                    let (Some(fv), Some(&fspec)) = (fields.get(field), fshapes.get(field)) else {
                        return MirVerifyOutcome::Unsupported(format!("unknown record field `{}`", field));
                    };
                    val_smt.insert(*dst, SymVal::Scalar(fv.clone()));
                    val_shapes.insert(*dst, MirValShape::Scalar(fspec));
                }
                MirInst::FieldStore { dst, target, field, val } => {
                    let (
                        Some(SymVal::Record { name, fields }),
                        Some(MirValShape::Record { fields: fshapes, .. }),
                    ) = (val_smt.get(target).cloned(), val_shapes.get(target).cloned())
                    else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "field store `.{}` on non-record value",
                            field
                        ));
                    };
                    let Some(&fspec) = fshapes.get(field) else {
                        return MirVerifyOutcome::Unsupported(format!("unknown record field `{}`", field));
                    };
                    let (Some(nv), Some(nsh)) = (
                        val_smt.get(val).and_then(SymVal::as_scalar),
                        val_shapes.get(val),
                    ) else {
                        return MirVerifyOutcome::Unsupported("non-scalar field store value".into());
                    };
                    let sort_ok = match (fspec, nsh) {
                        (ScalarSpec::Int { .. }, MirValShape::Scalar(ScalarSpec::Int { .. }))
                        | (ScalarSpec::Bool, MirValShape::Scalar(ScalarSpec::Bool)) => true,
                        _ => false,
                    };
                    if !sort_ok {
                        return MirVerifyOutcome::Unsupported(format!(
                            "field store `.{}` type mismatch",
                            field
                        ));
                    }
                    let mut fields = fields;
                    fields.insert(field.clone(), nv.to_string());
                    val_smt.insert(*dst, SymVal::Record { name: name.clone(), fields });
                    val_shapes.insert(*dst, MirValShape::Record { name, fields: fshapes });
                }
                MirInst::Call { dst, callee, args, .. } => {
                    let Some(callee_decl) = ctx.decl_map.get(callee).copied() else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "call to unknown/external function `{}`",
                            callee
                        ));
                    };
                    if !callee_decl.is_pure || callee_decl.params.len() != args.len() {
                        return MirVerifyOutcome::Unsupported(format!(
                            "call to `{}` outside Milestone-3 pure-call subset",
                            callee
                        ));
                    }
                    let Some(callee_ret_ast) = &callee_decl.ret_ty else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "call to unit-returning function `{}`",
                            callee
                        ));
                    };
                    let resolved_callee_ret = match resolve_milestone3_type(
                        callee_ret_ast,
                        ctx.type_aliases,
                        ctx.records,
                    ) {
                        Ok(r) => r,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };

                    let mut callee_param_vals: BTreeMap<String, (SymVal, MirValShape)> = BTreeMap::new();
                    let mut callee_alias_preds: Vec<(String, Expr)> = Vec::new();
                    let mut callee_inline_preds: Vec<(String, Expr)> = Vec::new();
                    let mut narrow_arg_checks: Vec<(usize, String, &'static str, &'static str, String)> = Vec::new();

                    for (pidx, (cp, arg_v)) in callee_decl.params.iter().zip(args.iter()).enumerate() {
                        let resolved_cp = match resolve_milestone3_type(&cp.ty, ctx.type_aliases, ctx.records) {
                            Ok(r) => r,
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        };
                        let (Some(av), Some(ash)) = (val_smt.get(arg_v).cloned(), val_shapes.get(arg_v).cloned()) else {
                            return MirVerifyOutcome::Unsupported(format!(
                                "call `{}` arg #{} has unsupported value",
                                callee, pidx
                            ));
                        };
                        match (&resolved_cp.shape, &ash) {
                            (MirValShape::Scalar(ScalarSpec::Bool), MirValShape::Scalar(ScalarSpec::Bool)) => {}
                            (
                                MirValShape::Scalar(pspec @ ScalarSpec::Int { bits: pb, signed: ps }),
                                MirValShape::Scalar(ScalarSpec::Int { bits: ab, signed: as_ }),
                            ) => {
                                if (*pb, *ps) != (*ab, *as_) && !(*pb == 64 && *ps) {
                                    if let (Some((lo, hi)), Some(asmt)) = (pspec.int_bounds_smt(), av.as_scalar()) {
                                        narrow_arg_checks.push((pidx, asmt.to_string(), lo, hi, cp.name.clone()));
                                    }
                                }
                            }
                            (
                                MirValShape::Record { name: pn, .. },
                                MirValShape::Record { name: an, .. },
                            ) if pn == an => {}
                            _ => {
                                return MirVerifyOutcome::Unsupported(format!(
                                    "call `{}` arg #{} shape mismatch",
                                    callee, pidx
                                ));
                            }
                        }
                        callee_param_vals.insert(cp.name.clone(), (av, resolved_cp.shape));
                        for pred in resolved_cp.predicates {
                            callee_alias_preds.push((cp.name.clone(), pred));
                        }
                        if let Some(ip) = &cp.predicate {
                            callee_inline_preds.push((cp.name.clone(), ip.clone()));
                        }
                    }

                    // Snapshot assertions BEFORE assuming callee's `ensures` (conservative extension!).
                    let pre_call_prefix = build_smt_prefix(&decls, &assertions, None);

                    // 1) Check narrow-integer argument range if caller passed a wider Int expression.
                    for (pidx, asmt, lo, hi, pname) in narrow_arg_checks {
                        let label = format!("call `{}` arg `{}` narrow integer range", callee, pname);
                        let mut script = pre_call_prefix.clone();
                        if reach_cond != "true" {
                            script.push_str(&format!("(assert {})\n", reach_cond));
                        }
                        script.push_str(&format!(
                            "(assert (not (and (>= {} {}) (<= {} {}))))\n(check-sat)\n",
                            asmt, lo, asmt, hi
                        ));
                        match solve_mir_smt(&script, &model_vars, has_nonlinear) {
                            SmtOutcome::Proved => {}
                            SmtOutcome::Counterexample(m) => {
                                if saw_any_loop || saw_any_call {
                                    return confirm_or_unknown_with_abstraction(
                                        label,
                                        m,
                                        ConcreteGoalCheck::CallPrecond {
                                            bb: bi,
                                            inst_idx,
                                            kind: CallPrecondKind::NarrowArgRange,
                                            idx: pidx,
                                        },
                                        fdecl,
                                        mf,
                                        &loop_by_hdr,
                                        &param_shapes, &local_shapes, &ret_shape,
                                        &alias_param_preds,
                                        &inline_param_preds,
                                        ctx,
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

                    // 2) Discharge callee's alias param preds, inline param preds, and `requires`.
                    let mut precond_items: Vec<(CallPrecondKind, usize, String, String, ContractEncodeAcc)> = Vec::new();
                    for (idx, (pname, pred)) in callee_alias_preds.iter().enumerate() {
                        let Some((psym, pshape)) = callee_param_vals.get(pname) else {
                            return MirVerifyOutcome::Unsupported("missing callee param".into());
                        };
                        let mut pacc = ContractEncodeAcc::default();
                        let scope = ContractScope::AliasDecl {
                            self_val: Some((psym, pshape)),
                            global_consts: ctx.global_consts,
                        };
                        let smt = match encode_contract_bool(pred, scope, ctx.type_aliases, ctx.records, &reach_cond, &mut pacc) {
                            Ok(s) => s,
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        };
                        precond_items.push((
                            CallPrecondKind::AliasParamPred,
                            idx,
                            format!("call `{}` parameter `{}` alias refinement", callee, pname),
                            smt,
                            pacc,
                        ));
                    }
                    for (idx, (pname, pred)) in callee_inline_preds.iter().enumerate() {
                        let Some((psym, pshape)) = callee_param_vals.get(pname) else {
                            return MirVerifyOutcome::Unsupported("missing callee param".into());
                        };
                        let mut pacc = ContractEncodeAcc::default();
                        let scope = ContractScope::FnContract {
                            params: &callee_param_vals,
                            global_consts: ctx.global_consts,
                            result_val: None,
                            self_val: Some((psym, pshape)),
                        };
                        let smt = match encode_contract_bool(pred, scope, ctx.type_aliases, ctx.records, &reach_cond, &mut pacc) {
                            Ok(s) => s,
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        };
                        precond_items.push((
                            CallPrecondKind::InlineParamPred,
                            idx,
                            format!("call `{}` parameter `{}` refinement", callee, pname),
                            smt,
                            pacc,
                        ));
                    }
                    for (idx, req) in callee_decl.requires.iter().enumerate() {
                        let mut racc = ContractEncodeAcc::default();
                        let scope = ContractScope::FnContract {
                            params: &callee_param_vals,
                            global_consts: ctx.global_consts,
                            result_val: None,
                            self_val: None,
                        };
                        let smt = match encode_contract_bool(req, scope, ctx.type_aliases, ctx.records, &reach_cond, &mut racc) {
                            Ok(s) => s,
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        };
                        precond_items.push((
                            CallPrecondKind::Requires,
                            idx,
                            format!("call `{}` requires #{} (span {}..{})", callee, idx + 1, req.span.start, req.span.end),
                            smt,
                            racc,
                        ));
                    }

                    for (kind, idx, label, pre_smt, pacc) in precond_items {
                        let pre_divs = tag_contract_divs(
                            &pacc.div_checks,
                            DivOrigin::CallPrecond {
                                bb: bi,
                                inst_idx,
                                kind,
                                idx,
                            },
                        );
                        if let Some((fail, div_site)) = discharge_div_checks(
                            &pre_call_prefix,
                            &pre_divs,
                            None,
                            &label,
                            &model_vars,
                        ) {
                            if saw_any_loop || saw_any_call {
                                if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                                    return confirm_or_unknown_with_abstraction(
                                        clause,
                                        counterexample,
                                        ConcreteGoalCheck::DivSafety(div_site),
                                        fdecl,
                                        mf,
                                        &loop_by_hdr,
                                        &param_shapes, &local_shapes, &ret_shape,
                                        &alias_param_preds,
                                        &inline_param_preds,
                                        ctx,
                                    );
                                }
                            }
                            return fail;
                        }
                        if let Some(fail) = discharge_mul_checks(
                            &pre_call_prefix,
                            &pacc.mul_overflow_checks,
                            None,
                            &label,
                            &model_vars,
                        ) {
                            return fail;
                        }
                        let mut cscript = pre_call_prefix.clone();
                        if reach_cond != "true" {
                            cscript.push_str(&format!("(assert {})\n", reach_cond));
                        }
                        cscript.push_str(&format!("(assert (not {}))\n(check-sat)\n", pre_smt));
                        match solve_mir_smt(&cscript, &model_vars, has_nonlinear || pacc.has_nonlinear) {
                            SmtOutcome::Proved => {}
                            SmtOutcome::Counterexample(m) => {
                                if saw_any_loop || saw_any_call {
                                    return confirm_or_unknown_with_abstraction(
                                        label,
                                        m,
                                        ConcreteGoalCheck::CallPrecond {
                                            bb: bi,
                                            inst_idx,
                                            kind,
                                            idx,
                                        },
                                        fdecl,
                                        mf,
                                        &loop_by_hdr,
                                        &param_shapes, &local_shapes, &ret_shape,
                                        &alias_param_preds,
                                        &inline_param_preds,
                                        ctx,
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

                    // 3) Introduce fresh call result symbol(s) bounded by callee's return shape.
                    let cid = call_id_counter;
                    call_id_counter += 1;
                    let call_ret_val = declare_shape_symbols(
                        &format!("__mir_call_{}", cid),
                        &resolved_callee_ret.shape,
                        &mut decls,
                        &mut assertions,
                        &mut model_vars,
                        true,
                    );

                    // 4) Assume callee return-type refinements & `ensures` under `reach_cond`.
                    for rpred in &resolved_callee_ret.predicates {
                        let mut eacc = ContractEncodeAcc::default();
                        let scope = ContractScope::AliasDecl {
                            self_val: Some((&call_ret_val, &resolved_callee_ret.shape)),
                            global_consts: ctx.global_consts,
                        };
                        match encode_contract_bool(rpred, scope, ctx.type_aliases, ctx.records, &reach_cond, &mut eacc) {
                            Ok(s) => assertions.push(assert_under_cond(&reach_cond, &s)),
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        }
                        has_nonlinear |= eacc.has_nonlinear;
                        div_checks.extend(tag_contract_divs(
                            &eacc.div_checks,
                            DivOrigin::CallPostcond { bb: bi, inst_idx },
                        ));
                        mul_overflow_checks.extend(eacc.mul_overflow_checks);
                    }
                    for ens in &callee_decl.ensures {
                        let mut eacc = ContractEncodeAcc::default();
                        let scope = ContractScope::FnContract {
                            params: &callee_param_vals,
                            global_consts: ctx.global_consts,
                            result_val: Some((&call_ret_val, &resolved_callee_ret.shape)),
                            self_val: None,
                        };
                        match encode_contract_bool(ens, scope, ctx.type_aliases, ctx.records, &reach_cond, &mut eacc) {
                            Ok(s) => assertions.push(assert_under_cond(&reach_cond, &s)),
                            Err(e) => return MirVerifyOutcome::Unsupported(e),
                        }
                        has_nonlinear |= eacc.has_nonlinear;
                        div_checks.extend(tag_contract_divs(
                            &eacc.div_checks,
                            DivOrigin::CallPostcond { bb: bi, inst_idx },
                        ));
                        mul_overflow_checks.extend(eacc.mul_overflow_checks);
                    }

                    val_smt.insert(*dst, call_ret_val);
                    val_shapes.insert(*dst, resolved_callee_ret.shape);
                    saw_any_call = true;
                }
                MirInst::UnaryOp { dst, op, operand, ty } => {
                    let Some(ov) = val_smt.get(operand).and_then(SymVal::as_scalar) else {
                        return MirVerifyOutcome::Unsupported("missing unary operand".into());
                    };
                    let spec = match mir_ty_to_scalar_spec(*ty) {
                        Ok(p) => p,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    let expr_s = match op.as_str() {
                        "Neg" => encode_wrap64_neg(ov),
                        "Not" => format!("(not {})", ov),
                        other => {
                            return MirVerifyOutcome::Unsupported(format!(
                                "unary op `{}` not supported in Milestone-3 MIR verifier",
                                other
                            ));
                        }
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, spec.smt_ty()));
                    assertions.push(assert_under_cond(&reach_cond, &format!("(= {} {})", vsym, expr_s)));
                    val_smt.insert(*dst, SymVal::Scalar(vsym));
                    val_shapes.insert(*dst, MirValShape::Scalar(spec));
                }
                MirInst::BinOp { dst, op, lhs, rhs, ty, .. } => {
                    let (Some(lv), Some(rv)) = (
                        val_smt.get(lhs).and_then(SymVal::as_scalar),
                        val_smt.get(rhs).and_then(SymVal::as_scalar),
                    ) else {
                        return MirVerifyOutcome::Unsupported("missing binop operand".into());
                    };
                    let spec = match mir_ty_to_scalar_spec(*ty) {
                        Ok(p) => p,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    };
                    let expr_s = match op.as_str() {
                        "Add" => encode_wrap64_add(lv, rv),
                        "Sub" => encode_wrap64_sub(lv, rv),
                        "Mul" => {
                            has_nonlinear = true;
                            mul_overflow_checks.push((reach_cond.clone(), lv.to_string(), rv.to_string()));
                            format!("(* {} {})", lv, rv)
                        }
                        "Div" => {
                            has_nonlinear = true;
                            div_checks.push(TaggedDivCheck {
                                guard: reach_cond.clone(),
                                lhs: lv.to_string(),
                                denom: rv.to_string(),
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
                                lhs: lv.to_string(),
                                denom: rv.to_string(),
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
                                "binary op `{}` not supported in Milestone-3 MIR verifier",
                                other
                            ));
                        }
                    };
                    let vsym = format!("__mir_v_{}", dst.0);
                    decls.push(format!("(declare-const {} {})", vsym, spec.smt_ty()));
                    assertions.push(assert_under_cond(&reach_cond, &format!("(= {} {})", vsym, expr_s)));
                    val_smt.insert(*dst, SymVal::Scalar(vsym));
                    val_shapes.insert(*dst, MirValShape::Scalar(spec));
                }
                other => {
                    return MirVerifyOutcome::Unsupported(format!(
                        "MIR instruction `{:?}` not yet supported in Milestone-3 MIR verifier",
                        other
                    ));
                }
            }
        }

        match &bb.term {
            MirTerminator::Jump { target, args } => {
                let mut eargs = Vec::with_capacity(args.len());
                let mut eshapes = Vec::with_capacity(args.len());
                for a in args {
                    let (Some(s), Some(sh)) = (val_smt.get(a).cloned(), val_shapes.get(a).cloned()) else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "jump arg %{} has unsupported value",
                            a.0
                        ));
                    };
                    eargs.push(s);
                    eshapes.push(sh);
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
                        arg_shapes: eshapes,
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
                let Some(cs) = val_smt.get(cond).and_then(SymVal::as_scalar).map(str::to_string) else {
                    return MirVerifyOutcome::Unsupported("missing branch cond".into());
                };
                let mut targs = Vec::with_capacity(then_args.len());
                let mut tshapes = Vec::with_capacity(then_args.len());
                for a in then_args {
                    let (Some(s), Some(sh)) = (val_smt.get(a).cloned(), val_shapes.get(a).cloned()) else {
                        return MirVerifyOutcome::Unsupported("missing then edge arg".into());
                    };
                    targs.push(s);
                    tshapes.push(sh);
                }
                let mut eargs = Vec::with_capacity(else_args.len());
                let mut eshapes = Vec::with_capacity(else_args.len());
                for a in else_args {
                    let (Some(s), Some(sh)) = (val_smt.get(a).cloned(), val_shapes.get(a).cloned()) else {
                        return MirVerifyOutcome::Unsupported("missing else edge arg".into());
                    };
                    eargs.push(s);
                    eshapes.push(sh);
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
                        arg_shapes: tshapes,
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
                        arg_shapes: eshapes,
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
    let has_abstraction = !mf.loops.is_empty() || saw_any_call;
    let base_prefix = build_smt_prefix(&decls, &assertions, Some(&ret_shape));

    if let Some((fail, div_site)) =
        discharge_div_checks(&base_prefix, &div_checks, None, "body", &model_vars)
    {
        if has_abstraction {
            if let MirVerifyOutcome::Refuted { clause, counterexample } = fail {
                return confirm_or_unknown_with_abstraction(
                    clause,
                    counterexample,
                    ConcreteGoalCheck::DivSafety(div_site),
                    fdecl,
                    mf,
                    &loop_by_hdr,
                    &param_shapes, &local_shapes, &ret_shape,
                    &alias_param_preds,
                    &inline_param_preds,
                    ctx,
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
                return confirm_or_unknown_with_abstraction(
                    clause,
                    counterexample,
                    ConcreteGoalCheck::DivSafety(div_site),
                    fdecl,
                    mf,
                    &loop_by_hdr,
                    &param_shapes, &local_shapes, &ret_shape,
                    &alias_param_preds,
                    &inline_param_preds,
                    ctx,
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
                    return confirm_or_unknown_with_abstraction(
                        format!("{} non-negative check", dec_label),
                        m,
                        ConcreteGoalCheck::DecreasesNonNeg {
                            loop_idx: be.loop_idx,
                        },
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_shapes, &local_shapes, &ret_shape,
                        &alias_param_preds,
                        &inline_param_preds,
                        ctx,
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
            local_shapes: &local_shapes,
            global_consts: ctx.global_consts,
        };
        let dec_post_smt = match encode_contract_int(
            dec_expr,
            post_scope,
            ctx.type_aliases,
            ctx.records,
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
                return confirm_or_unknown_with_abstraction(
                    clause,
                    counterexample,
                    ConcreteGoalCheck::DivSafety(div_site),
                    fdecl,
                    mf,
                    &loop_by_hdr,
                    &param_shapes, &local_shapes, &ret_shape,
                    &alias_param_preds,
                    &inline_param_preds,
                    ctx,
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
                    return confirm_or_unknown_with_abstraction(
                        format!("{} strict decrease check", dec_label),
                        m,
                        ConcreteGoalCheck::DecreasesStrict {
                            loop_idx: be.loop_idx,
                        },
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_shapes, &local_shapes, &ret_shape,
                        &alias_param_preds,
                        &inline_param_preds,
                        ctx,
                    );
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }

        // Check inductive preservation of every `invariant`
        for (inv_idx, inv_expr) in lp.invariants.iter().enumerate() {
            let mut inv_post_acc = ContractEncodeAcc::default();
            let inv_post_smt = match encode_contract_bool(
                inv_expr,
                post_scope,
                ctx.type_aliases,
                ctx.records,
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
                    return confirm_or_unknown_with_abstraction(
                        clause,
                        counterexample,
                        ConcreteGoalCheck::DivSafety(div_site),
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_shapes, &local_shapes, &ret_shape,
                        &alias_param_preds,
                        &inline_param_preds,
                        ctx,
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
                    return confirm_or_unknown_with_abstraction(
                        inv_label,
                        m,
                        ConcreteGoalCheck::LoopStep {
                            loop_idx: be.loop_idx,
                            inv_idx,
                        },
                        fdecl,
                        mf,
                        &loop_by_hdr,
                        &param_shapes, &local_shapes, &ret_shape,
                        &alias_param_preds,
                        &inline_param_preds,
                        ctx,
                    );
                }
                SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
            }
        }
    }

    // 6. Encode & discharge every `ensures` clause (function scope) AND every return-type alias
    //    refinement (declaration scope!) across all reachable return sites.
    let mut query_vars = model_vars.clone();
    match &ret_shape {
        MirValShape::Scalar(spec) => {
            query_vars.insert("__mir_result".into(), spec.smt_sort());
        }
        MirValShape::Record { fields, .. } => {
            for (fname, &fspec) in fields {
                query_vars.insert(
                    format!("__mir_result__fld__{}", smt_ident(fname)),
                    fspec.smt_sort(),
                );
            }
        }
    }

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
            params: &param_vals,
            global_consts: ctx.global_consts,
            result_val: Some((&ret_sym_val, &ret_shape)),
            self_val: None,
        };
        match encode_contract_bool(ens, scope, ctx.type_aliases, ctx.records, "true", &mut gacc) {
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
            self_val: Some((&ret_sym_val, &ret_shape)),
            global_consts: ctx.global_consts,
        };
        match encode_contract_bool(rpred, scope, ctx.type_aliases, ctx.records, "true", &mut gacc) {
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
                match (&ret_sym_val, rv) {
                    (SymVal::Scalar(rsym), SymVal::Scalar(vs)) => {
                        site_prefix.push_str(&format!("(assert (= {} {}))\n", rsym, vs));
                    }
                    (
                        SymVal::Record { name: rn, fields: rfs },
                        SymVal::Record { name: vn, fields: vfs },
                    ) if rn == vn => {
                        for (fname, rsym) in rfs {
                            let Some(vs) = vfs.get(fname) else {
                                return MirVerifyOutcome::Unsupported(format!(
                                    "returned record missing field `{}`",
                                    fname
                                ));
                            };
                            site_prefix.push_str(&format!("(assert (= {} {}))\n", rsym, vs));
                        }
                    }
                    _ => {
                        return MirVerifyOutcome::Unsupported(
                            "return value shape mismatch with declared return type".into(),
                        );
                    }
                }
            }
            // Check any `Mul` overflow or `Div`/`Mod` safety inside the contract/refinement itself!
            if let Some((fail, div_site)) = discharge_div_checks(
                &site_prefix,
                &goal.div_checks,
                None,
                &goal.label,
                &query_vars,
            ) {
                if has_abstraction {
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
                        return confirm_or_unknown_with_abstraction(
                            clause,
                            counterexample,
                            div_check,
                            fdecl,
                            mf,
                            &loop_by_hdr,
                            &param_shapes, &local_shapes, &ret_shape,
                            &alias_param_preds,
                            &inline_param_preds,
                            ctx,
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
                    if has_abstraction {
                        return confirm_or_unknown_with_abstraction(
                            goal.label.clone(),
                            m,
                            goal.concrete_check,
                            fdecl,
                            mf,
                            &loop_by_hdr,
                            &param_shapes, &local_shapes, &ret_shape,
                            &alias_param_preds,
                            &inline_param_preds,
                            ctx,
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

#[cfg(test)]
mod hybrid_tests {
    use super::*;
    use tenon_syntax::parse;

    #[test]
    fn hybrid_mir_verifier_proves_valid_and_refutes_buggy_contracts() {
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
        let (rep, summary) = verify_program_hybrid(&ok_prog);
        assert!(rep.ok, "expected valid program to pass hybrid verification: {:?}", rep.diagnostics);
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
        let (bad_rep, bad_sum) = verify_program_hybrid(&bad_prog);
        assert!(!bad_rep.ok, "buggy_abs (INT64_MIN overflow) must be refuted fail-closed");
        assert_eq!(bad_sum.mir_refuted, 1);
        assert!(bad_rep.diagnostics.iter().any(|d| d.code == "M0401"));
    }
}
