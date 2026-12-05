use super::*;

pub(super) fn clean_mir_model(raw: BTreeMap<String, String>) -> BTreeMap<String, String> {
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

pub(super) fn parse_smt_model_val(raw: &str, sort: SmtSort) -> Option<MirValue> {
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

pub(super) fn format_mir_value(v: &MirValue) -> String {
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
        other => other.format_taut_expr(),
    }
}

pub(super) fn extract_concrete_scalar(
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

pub(super) fn extract_concrete_params(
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
pub(super) enum ConcreteScope<'a> {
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
pub(super) enum ConcreteEvalErr {
    DivFault { span_start: usize, span_end: usize },
    Unsupported,
}

pub(super) fn eval_contract_expr_concrete_typed(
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

pub(super) fn eval_contract_expr_concrete(
    expr: &Expr,
    scope: ConcreteScope<'_>,
    ctx: &MirVerifyCtx<'_>,
) -> Result<MirValue, ConcreteEvalErr> {
    eval_contract_expr_concrete_typed(expr, scope, ctx).map(|(v, _, _)| v)
}

#[derive(Debug)]
pub(super) enum ConcreteTraceOutcome {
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

pub(super) fn scalar_val_in_spec_range(val: &MirValue, spec: ScalarSpec) -> bool {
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
pub(super) fn run_concrete_mir_trace(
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
pub(super) enum ConcretePrecondStatus {
    Satisfied,
    DivFaults(Vec<DivCheckSite>),
    Violated,
}

pub(super) fn concrete_entry_preconditions_status(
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

pub(super) fn concrete_param_counterexample(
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
pub(super) enum ConcreteGoalCheck<'a> {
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
pub(super) fn confirm_or_unknown_with_abstraction(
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
