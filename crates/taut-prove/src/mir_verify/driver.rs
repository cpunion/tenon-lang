use super::*;


/// Symbolically evaluates a `while` loop's pure `cond_blocks` DAG on `entry_locals` under
/// `entry_rc`, returning `(enter_rc, zero_exit_rc)`:
/// - `enter_rc` holds iff control enters the loop body for iteration 1 (`entry_rc && cond(entry)`).
/// - `zero_exit_rc` holds iff control skips the loop in 0 iterations (`entry_rc && !cond(entry)`),
///   preserving exact `entry_locals` on the exit edge!
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_loop_entry_cond_smt(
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

pub(super) fn discharge_div_checks(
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

pub(super) fn discharge_mul_checks(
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

pub(super) fn verify_single_fn_via_mir(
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

