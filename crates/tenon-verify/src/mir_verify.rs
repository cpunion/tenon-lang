//! Parallel MIR-Based Control-Flow Verifier (Milestone 1).
//!
//! Consumes pure base MIR (`tenon_mir::lower_program_to_mir`) — with zero dependency on the
//! legacy AST verifier — checks IR well-formedness via `verify_mir_program`, and verifies
//! function contracts (`requires`/`ensures`) over acyclic CFGs with MLIR-style block arguments,
//! short-circuit `&&`/`||`/`=>`, local `var` mutations, and early `return`.
//!
//! Outcomes are strictly Fail-Closed:
//! - `Proved`: all return paths and division safety obligations proved `unsat` by Z3.
//! - `Refuted`: Z3 found a concrete counterexample violating an `ensures` clause or div-by-zero.
//! - `Unsupported(reason)`: function uses constructs outside Milestone 1's subset (e.g. loops,
//!   floats, lists, records, calls, `inout`) — explicitly reported as undetermined, NEVER passed!
//! - `Unknown(reason)`: Z3 returned `unknown` / timeout / error — explicitly undetermined.
//! - `IrInvalid(errors)`: static MIR IR Verifier rejected the CFG.

use crate::smt::{SmtOutcome, SmtSort, encode_smt_tdiv, encode_smt_tmod, smt_ident, solve_raw_smtlib};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use tenon_mir::{
    BlockId, MirFunction, MirInst, MirProgram, MirTerminator, MirType, MirVal, lower_program_to_mir,
    verify::terminator_edges, verify_mir_fn,
};
use tenon_syntax::*;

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

/// Verifies all eligible functions in `program` via the new base-MIR CFG pipeline.
pub fn verify_program_via_mir(program: &Program) -> MirVerifyReport {
    let mir: MirProgram = lower_program_to_mir(program);
    let mut decl_map: BTreeMap<String, &FnDecl> = BTreeMap::new();
    for item in &program.items {
        if let Item::Fn(f) = item {
            decl_map.insert(f.name.clone(), f);
        }
    }
    let mut results = Vec::new();
    for mf in &mir.functions {
        let Some(fdecl) = decl_map.get(&mf.name).copied() else {
            continue;
        };
        if fdecl.ensures.is_empty() {
            continue;
        }
        let outcome = verify_single_fn_via_mir(fdecl, mf);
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

fn encode_contract_expr(
    expr: &Expr,
    param_sorts: &BTreeMap<String, SmtSort>,
    ret_sort: SmtSort,
    allow_result: bool,
) -> Result<String, String> {
    match &expr.kind {
        ExprKind::Int(n) => {
            if *n < 0 {
                Ok(format!("(- {})", -(*n as i128)))
            } else {
                Ok(n.to_string())
            }
        }
        ExprKind::Bool(b) => Ok(if *b { "true".into() } else { "false".into() }),
        ExprKind::Ident(s) => {
            if allow_result && s == "result" {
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
            let s = encode_contract_expr(inner, param_sorts, ret_sort, allow_result)?;
            match op {
                UnOp::Neg => Ok(format!("(- {})", s)),
                UnOp::Not => Ok(format!("(not {})", s)),
                UnOp::BitNot => Err("bitwise not not supported in Milestone-1 MIR verifier".into()),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let l = encode_contract_expr(left, param_sorts, ret_sort, allow_result)?;
            let r = encode_contract_expr(right, param_sorts, ret_sort, allow_result)?;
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

fn verify_single_fn_via_mir(fdecl: &FnDecl, mf: &MirFunction) -> MirVerifyOutcome {
    // 1. Static MIR IR verification comes first (Fail-Closed).
    if let Err(errs) = verify_mir_fn(mf) {
        return MirVerifyOutcome::IrInvalid(errs.into_iter().map(|e| e.to_string()).collect());
    }

    // 2. Reject unsupported signature shapes explicitly.
    for p in &fdecl.params {
        if p.is_inout {
            return MirVerifyOutcome::Unsupported(format!(
                "`inout` parameter `{}` not yet supported in Milestone-1 MIR verifier",
                p.name
            ));
        }
        if p.predicate.is_some() {
            return MirVerifyOutcome::Unsupported(format!(
                "inline parameter predicate on `{}` not yet supported in Milestone-1 MIR verifier",
                p.name
            ));
        }
    }
    let (ret_smt_ty, ret_sort) = match mir_ty_to_smt_sort(mf.ret_mir_ty) {
        Ok(x) => x,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };
    let topo = match topological_order(mf) {
        Ok(o) => o,
        Err(e) => return MirVerifyOutcome::Unsupported(e),
    };

    // 3. Build shared SMT header & declarations for parameters + `requires`.
    let mut decls: Vec<String> = Vec::new();
    let mut assertions: Vec<String> = Vec::new();
    let mut model_vars: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut param_sorts: BTreeMap<String, SmtSort> = BTreeMap::new();
    let mut init_locals: BTreeMap<String, String> = BTreeMap::new();
    let mut local_sorts: BTreeMap<String, (&'static str, SmtSort)> = BTreeMap::new();

    for ((pname, _), &pty) in mf.params.iter().zip(mf.param_types.iter()) {
        let (smt_ty, sort) = match mir_ty_to_smt_sort(pty) {
            Ok(x) => x,
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        };
        let sym = format!("__mir_param_{}", smt_ident(pname));
        decls.push(format!("(declare-const {} {})", sym, smt_ty));
        model_vars.insert(sym.clone(), sort);
        param_sorts.insert(pname.clone(), sort);
        init_locals.insert(pname.clone(), sym);
        local_sorts.insert(pname.clone(), (smt_ty, sort));
    }

    for (slot, &lty) in &mf.local_types {
        if !local_sorts.contains_key(slot) {
            if let Ok(pair) = mir_ty_to_smt_sort(lty) {
                local_sorts.insert(slot.clone(), pair);
            }
        }
    }

    for req in &fdecl.requires {
        match encode_contract_expr(req, &param_sorts, ret_sort, false) {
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
    let mut div_checks: Vec<(String, String)> = Vec::new();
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
                        "Neg" => format!("(- {})", ov),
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
                        "Add" => format!("(+ {} {})", lv, rv),
                        "Sub" => format!("(- {} {})", lv, rv),
                        "Mul" => format!("(* {} {})", lv, rv),
                        "Div" => {
                            div_checks.push((reach_cond.clone(), rv.clone()));
                            encode_smt_tdiv(lv, rv)
                        }
                        "Mod" => {
                            div_checks.push((reach_cond.clone(), rv.clone()));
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

    // 5. Discharge division-by-zero checks first.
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

    for (rc, denom) in &div_checks {
        let mut script = base_prefix.clone();
        script.push_str(&format!("(assert {})\n(assert (= {} 0))\n(check-sat)\n", rc, denom));
        match solve_raw_smtlib(&script, &model_vars) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(m) => {
                return MirVerifyOutcome::Refuted {
                    clause: format!("division by zero ({} != 0)", denom),
                    counterexample: clean_model(m),
                };
            }
            SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
        }
    }

    // 6. Discharge every `ensures` clause across all reachable return sites!
    let mut query_vars = model_vars.clone();
    query_vars.insert("__mir_result".into(), ret_sort);

    for ens in &fdecl.ensures {
        let ens_smt = match encode_contract_expr(ens, &param_sorts, ret_sort, true) {
            Ok(s) => s,
            Err(e) => return MirVerifyOutcome::Unsupported(e),
        };
        for (rc, rv_opt) in &return_sites {
            let mut script = base_prefix.clone();
            script.push_str(&format!("(assert {})\n", rc));
            if let Some(rv) = rv_opt {
                script.push_str(&format!("(assert (= __mir_result {}))\n", rv));
            }
            script.push_str(&format!("(assert (not {}))\n(check-sat)\n", ens_smt));
            match solve_raw_smtlib(&script, &query_vars) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(m) => {
                    return MirVerifyOutcome::Refuted {
                        clause: format!("ensures (span {}..{})", ens.span.start, ens.span.end),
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
