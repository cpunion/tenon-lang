use super::*;

impl CheckerCtx {
    pub(super) fn check_ensures(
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

    pub(super) fn compute_elem_abs_int(&self, elem_ty: &TypeExpr, base_env: &L0Env) -> Option<AbsInt> {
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

    pub(super) fn record_farkas_audit(
        &mut self,
        obligation: impl Into<String>,
        rule: taut_prove::proof_kernel::KernelRule,
    ) {
        self.farkas_kernel_audited += 1;
        if self.record_kernel_witnesses {
            self.kernel_witnesses.push((obligation.into(), rule));
        }
    }

    /// Audits an L0-discharged list bounds proof (`0 <= index < len(lpath)`) directly with the
    /// minimal-TCB in-process `FarkasUnsat` integer kernel (no Z3 trust required).
    /// Supports bitwise-masked indices, affine offset indices (`xs[lo + 7]`, `xs[j - 1]`),
    /// multi-hop difference-bound witness chains (up to 4 hops), relational lower bounds,
    /// and exact interval proofs. Returns the verified upper-bound `KernelRule::FarkasUnsat`.
    pub(super) fn try_audit_list_bounds_farkas(
        &self,
        lpath: &str,
        index: &Expr,
        env: &L0Env,
    ) -> Option<taut_prove::proof_kernel::KernelRule> {
        use taut_prove::proof_kernel::{FarkasLinearLe, KernelRule, verify_kernel_rule};

        if let ExprKind::Binary {
            op: BinOp::BitAnd,
            left,
            right,
        } = &index.kind
        {
            return self
                .try_audit_list_bounds_farkas(lpath, right, env)
                .or_else(|| self.try_audit_list_bounds_farkas(lpath, left, env));
        }

        let var_offset = env.expr_var_offset(index, None);
        let idx_iv = env.eval_abs_int(index, None).interval;

        // 1. Farkas refutation of `index <= -1`:
        let lower_ok = if idx_iv.min >= 0 {
            let lo = idx_iv.min.min(i64::MAX as i128) as i64;
            verify_kernel_rule(
                &KernelRule::FarkasUnsat {
                    constraints: vec![
                        FarkasLinearLe { terms: vec![("idx".into(), -1)], rhs: -lo },
                        FarkasLinearLe { terms: vec![("idx".into(), 1)], rhs: -1 },
                    ],
                    multipliers: vec![1, 1],
                },
                None,
            )
            .is_ok()
        } else if let Some((ref idx_var, offset)) = var_offset {
            let mut found = false;
            if let Some(neg_rhs) = (-1i128).checked_sub(offset) {
                if (i64::MIN as i128..=i64::MAX as i128).contains(&neg_rhs) {
                    for (base, base_abs) in &env.ints {
                        let base_min = base_abs.interval.min;
                        if base_min < 0 {
                            continue;
                        }
                        let Some((d_bv, edges)) = env.diff_path_upper_bound(base, idx_var, 4) else {
                            continue;
                        };
                        let Some(lb) = base_min.checked_sub(d_bv).and_then(|v| v.checked_add(offset))
                        else {
                            continue;
                        };
                        if lb < 0 {
                            continue;
                        }
                        let b_lo = base_min.min(i64::MAX as i128) as i64;
                        let mut constraints = Vec::with_capacity(edges.len() + 2);
                        constraints.push(FarkasLinearLe {
                            terms: vec![(base.clone(), -1)],
                            rhs: -b_lo,
                        });
                        let mut edges_ok = true;
                        for (eu, ev, w) in &edges {
                            if !(i64::MIN as i128..=i64::MAX as i128).contains(w) {
                                edges_ok = false;
                                break;
                            }
                            constraints.push(FarkasLinearLe {
                                terms: vec![(eu.clone(), 1), (ev.clone(), -1)],
                                rhs: *w as i64,
                            });
                        }
                        if !edges_ok {
                            continue;
                        }
                        constraints.push(FarkasLinearLe {
                            terms: vec![(idx_var.clone(), 1)],
                            rhs: neg_rhs as i64,
                        });
                        let multipliers = vec![1; constraints.len()];
                        if verify_kernel_rule(
                            &KernelRule::FarkasUnsat {
                                constraints,
                                multipliers,
                            },
                            None,
                        )
                        .is_ok()
                        {
                            found = true;
                            break;
                        }
                    }
                }
            }
            found
        } else {
            false
        };
        if !lower_ok {
            return None;
        }

        // 2. Farkas refutation of `len - index <= 0` from multi-hop DBM chains (including offsets)
        //    or exact intervals:
        let len_key = format!("__len__{}", lpath.replace('.', "__"));
        if let Some((idx_var, offset)) = var_offset {
            if let Some((d, edges)) = env.diff_path_upper_bound(&idx_var, &len_key, 4) {
                if d.checked_add(offset).is_some_and(|s| s <= -1)
                    && (i64::MIN as i128..=i64::MAX as i128).contains(&offset)
                {
                    if edges.is_empty() {
                        // Direct `len(xs) + offset` with `offset <= -1`
                        let rule = KernelRule::FarkasUnsat {
                            constraints: vec![
                                FarkasLinearLe {
                                    terms: vec![("idx".into(), 1), (len_key.clone(), -1)],
                                    rhs: offset as i64,
                                },
                                FarkasLinearLe {
                                    terms: vec![(len_key.clone(), 1), ("idx".into(), -1)],
                                    rhs: 0,
                                },
                            ],
                            multipliers: vec![1, 1],
                        };
                        if verify_kernel_rule(&rule, None).is_ok() {
                            return Some(rule);
                        }
                    } else {
                        let mut constraints = Vec::with_capacity(edges.len() + 1);
                        let mut edges_ok = true;
                        for (eu, ev, w) in edges {
                            if !(i64::MIN as i128..=i64::MAX as i128).contains(&w) {
                                edges_ok = false;
                                break;
                            }
                            constraints.push(FarkasLinearLe {
                                terms: vec![(eu, 1), (ev, -1)],
                                rhs: w as i64,
                            });
                        }
                        if edges_ok {
                            // Negation of `idx_var + offset < len_key` is `len_key - idx_var <= offset`
                            constraints.push(FarkasLinearLe {
                                terms: vec![(len_key.clone(), 1), (idx_var, -1)],
                                rhs: offset as i64,
                            });
                            let multipliers = vec![1; constraints.len()];
                            let rule = KernelRule::FarkasUnsat {
                                constraints,
                                multipliers,
                            };
                            if verify_kernel_rule(&rule, None).is_ok() {
                                return Some(rule);
                            }
                        }
                    }
                }
            }
        }
        let len_iv = env.get_int(&len_key).interval;
        if idx_iv.max < len_iv.min
            && (i64::MIN as i128..=i64::MAX as i128).contains(&idx_iv.max)
            && (i64::MIN as i128..=i64::MAX as i128).contains(&len_iv.min)
            && len_iv.min > i64::MIN as i128
        {
            let rule = KernelRule::FarkasUnsat {
                constraints: vec![
                    FarkasLinearLe { terms: vec![("idx".into(), 1)], rhs: idx_iv.max as i64 },
                    FarkasLinearLe { terms: vec![("len".into(), -1)], rhs: -(len_iv.min as i64) },
                    FarkasLinearLe {
                        terms: vec![("len".into(), 1), ("idx".into(), -1)],
                        rhs: 0,
                    },
                ],
                multipliers: vec![1, 1, 1],
            };
            if verify_kernel_rule(&rule, None).is_ok() {
                return Some(rule);
            }
        }
        None
    }

    /// Audits an L0-proved overflow-free integer operation (`+`, `-`, linear `*`) with the
    /// minimal-TCB in-process `FarkasUnsat` kernel.
    pub(super) fn try_audit_overflow_farkas(
        &self,
        op: BinOp,
        left: &Expr,
        right: &Expr,
        target_sk: Option<ScalarKind>,
        env: &L0Env,
    ) -> Option<taut_prove::proof_kernel::KernelRule> {
        use taut_prove::proof_kernel::{FarkasLinearLe, KernelRule, verify_kernel_rule};

        let (ty_min, ty_max) = crate::mir::scalar_int_bounds(target_sk);
        if ty_min < i64::MIN as i128 || ty_max > i64::MAX as i128 {
            return None;
        }
        let neg_ty_max_p1 = -(ty_max + 1); // `i64::MIN` when `ty_max == i64::MAX` (exact i64!)
        if !(i64::MIN as i128..=i64::MAX as i128).contains(&neg_ty_max_p1) {
            return None;
        }
        let li = env.eval_abs_int(left, None).interval;
        let ri = env.eval_abs_int(right, None).interval;
        let in_i64_neg = |v: i128| v > i64::MIN as i128 && v <= i64::MAX as i128;

        match op {
            BinOp::Add => {
                // 1. Exact interval proof for `a + b in [ty_min, ty_max]`:
                if in_i64_neg(li.min)
                    && in_i64_neg(li.max)
                    && in_i64_neg(ri.min)
                    && in_i64_neg(ri.max)
                {
                    if let (Some(lo), Some(hi)) =
                        (li.min.checked_add(ri.min), li.max.checked_add(ri.max))
                    {
                        if lo >= ty_min && hi <= ty_max {
                            let upper_rule = KernelRule::FarkasUnsat {
                                constraints: vec![
                                    FarkasLinearLe { terms: vec![("a".into(), 1)], rhs: li.max as i64 },
                                    FarkasLinearLe { terms: vec![("b".into(), 1)], rhs: ri.max as i64 },
                                    FarkasLinearLe {
                                        terms: vec![("a".into(), -1), ("b".into(), -1)],
                                        rhs: neg_ty_max_p1 as i64,
                                    },
                                ],
                                multipliers: vec![1, 1, 1],
                            };
                            let lower_rhs = if lo >= 0 {
                                Some(-1i64)
                            } else if ty_min > i64::MIN as i128 {
                                Some((ty_min - 1) as i64)
                            } else {
                                None
                            };
                            if let Some(lrhs) = lower_rhs {
                                let lower_rule = KernelRule::FarkasUnsat {
                                    constraints: vec![
                                        FarkasLinearLe { terms: vec![("a".into(), -1)], rhs: -(li.min as i64) },
                                        FarkasLinearLe { terms: vec![("b".into(), -1)], rhs: -(ri.min as i64) },
                                        FarkasLinearLe {
                                            terms: vec![("a".into(), 1), ("b".into(), 1)],
                                            rhs: lrhs,
                                        },
                                    ],
                                    multipliers: vec![1, 1, 1],
                                };
                                if verify_kernel_rule(&upper_rule, None).is_ok()
                                    && verify_kernel_rule(&lower_rule, None).is_ok()
                                {
                                    return Some(upper_rule);
                                }
                            }
                        }
                    }
                }
                // 2. Symbolic relational `Int` proof: `x + c` where `x >= 0`, `c > 0`, `x - y <= -c`:
                if matches!(target_sk, None | Some(ScalarKind::I64)) {
                    let check_rel = |var_expr: &Expr, c_val: i64, v_min: i128| -> Option<KernelRule> {
                        if c_val <= 0 || v_min < 0 {
                            return None;
                        }
                        let v = expr_simple_path(var_expr)?;
                        let ((_, y), &d) = env
                            .diffs
                            .iter()
                            .find(|((a, _), d)| a == &v && **d <= -(c_val as i128) && **d >= i64::MIN as i128)?;
                        let neg_rhs = (i64::MIN as i128).checked_add(c_val as i128)?;
                        if !(i64::MIN as i128..=i64::MAX as i128).contains(&neg_rhs) {
                            return None;
                        }
                        // Refute `v + c >= i64::MAX + 1` <=> `-v <= i64::MIN + c`:
                        let upper_rule = KernelRule::FarkasUnsat {
                            constraints: vec![
                                FarkasLinearLe {
                                    terms: vec![(v.clone(), 1), (y.clone(), -1)],
                                    rhs: d as i64,
                                },
                                FarkasLinearLe {
                                    terms: vec![(y.clone(), 1)],
                                    rhs: i64::MAX,
                                },
                                FarkasLinearLe {
                                    terms: vec![(v, -1)],
                                    rhs: neg_rhs as i64,
                                },
                            ],
                            multipliers: vec![1, 1, 1],
                        };
                        if verify_kernel_rule(&upper_rule, None).is_ok() {
                            return Some(upper_rule);
                        }
                        None
                    };
                    if let ExprKind::Int(c) = right.kind {
                        if let Some(r) = check_rel(left, c, li.min) {
                            return Some(r);
                        }
                    }
                    if let ExprKind::Int(c) = left.kind {
                        if let Some(r) = check_rel(right, c, ri.min) {
                            return Some(r);
                        }
                    }
                }
                None
            }
            BinOp::Sub => {
                // 1. Exact interval proof for `a - b in [ty_min, ty_max]`:
                if in_i64_neg(li.min)
                    && in_i64_neg(li.max)
                    && in_i64_neg(ri.min)
                    && in_i64_neg(ri.max)
                {
                    if let (Some(lo), Some(hi)) =
                        (li.min.checked_sub(ri.max), li.max.checked_sub(ri.min))
                    {
                        if lo >= ty_min && hi <= ty_max {
                            let upper_rule = KernelRule::FarkasUnsat {
                                constraints: vec![
                                    FarkasLinearLe { terms: vec![("a".into(), 1)], rhs: li.max as i64 },
                                    FarkasLinearLe { terms: vec![("b".into(), -1)], rhs: -(ri.min as i64) },
                                    FarkasLinearLe {
                                        terms: vec![("a".into(), -1), ("b".into(), 1)],
                                        rhs: neg_ty_max_p1 as i64,
                                    },
                                ],
                                multipliers: vec![1, 1, 1],
                            };
                            let lower_rhs = if lo >= 0 {
                                Some(-1i64)
                            } else if ty_min > i64::MIN as i128 {
                                Some((ty_min - 1) as i64)
                            } else {
                                None
                            };
                            if let Some(lrhs) = lower_rhs {
                                let lower_rule = KernelRule::FarkasUnsat {
                                    constraints: vec![
                                        FarkasLinearLe { terms: vec![("a".into(), -1)], rhs: -(li.min as i64) },
                                        FarkasLinearLe { terms: vec![("b".into(), 1)], rhs: ri.max as i64 },
                                        FarkasLinearLe {
                                            terms: vec![("a".into(), 1), ("b".into(), -1)],
                                            rhs: lrhs,
                                        },
                                    ],
                                    multipliers: vec![1, 1, 1],
                                };
                                if verify_kernel_rule(&upper_rule, None).is_ok()
                                    && verify_kernel_rule(&lower_rule, None).is_ok()
                                {
                                    return Some(upper_rule);
                                }
                            }
                        }
                    }
                }
                // 2. Symbolic relational `Int` proof: `y - x` where `0 <= x <= y`:
                if matches!(target_sk, None | Some(ScalarKind::I64)) {
                    if let (Some(y), Some(x)) = (expr_simple_path(left), expr_simple_path(right)) {
                        if li.min >= 0 && ri.min >= 0 {
                            if let Some((d, edges)) = env.diff_path_upper_bound(&x, &y, 4) {
                                if d <= 0 && !edges.is_empty() {
                                    let mut lower_constraints = Vec::with_capacity(edges.len() + 1);
                                    let mut edges_ok = true;
                                    for (eu, ev, w) in edges {
                                        if !(i64::MIN as i128..=i64::MAX as i128).contains(&w) {
                                            edges_ok = false;
                                            break;
                                        }
                                        lower_constraints.push(FarkasLinearLe {
                                            terms: vec![(eu, 1), (ev, -1)],
                                            rhs: w as i64,
                                        });
                                    }
                                    if edges_ok {
                                        lower_constraints.push(FarkasLinearLe {
                                            terms: vec![(y.clone(), 1), (x.clone(), -1)],
                                            rhs: -1,
                                        });
                                        let lower_rule = KernelRule::FarkasUnsat {
                                            multipliers: vec![1; lower_constraints.len()],
                                            constraints: lower_constraints,
                                        };
                                        let upper_rule = KernelRule::FarkasUnsat {
                                            constraints: vec![
                                                FarkasLinearLe { terms: vec![(y.clone(), 1)], rhs: i64::MAX },
                                                FarkasLinearLe { terms: vec![(x.clone(), -1)], rhs: 0 },
                                                FarkasLinearLe {
                                                    terms: vec![(y, -1), (x, 1)],
                                                    rhs: i64::MIN,
                                                },
                                            ],
                                            multipliers: vec![1, 1, 1],
                                        };
                                        if verify_kernel_rule(&lower_rule, None).is_ok()
                                            && verify_kernel_rule(&upper_rule, None).is_ok()
                                        {
                                            return Some(lower_rule);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // `x - c` where `x >= 0` and `0 <= c <= i64::MAX`:
                    if let ExprKind::Int(c) = right.kind {
                        if c >= 0 && li.min >= 0 && li.max <= i64::MAX as i128 {
                            let rhs_up = (i64::MIN as i128).saturating_sub(c as i128);
                            let _ = rhs_up;
                            // Upper: `x <= i64::MAX` and `-x <= i64::MIN` (since `c >= 0`, `x - c >= i64::MAX + 1 => x >= i64::MAX + 1`)
                            let upper_rule = KernelRule::FarkasUnsat {
                                constraints: vec![
                                    FarkasLinearLe { terms: vec![("x".into(), 1)], rhs: i64::MAX },
                                    FarkasLinearLe { terms: vec![("x".into(), -1)], rhs: i64::MIN },
                                ],
                                multipliers: vec![1, 1],
                            };
                            // Lower: `-x <= 0` and `x <= -1` (since `x >= 0`, `x - c <= -c - 1 => x <= -1`, and `-c >= -i64::MAX > i64::MIN`)
                            let lower_rule = KernelRule::FarkasUnsat {
                                constraints: vec![
                                    FarkasLinearLe { terms: vec![("x".into(), -1)], rhs: 0 },
                                    FarkasLinearLe { terms: vec![("x".into(), 1)], rhs: -1 },
                                ],
                                multipliers: vec![1, 1],
                            };
                            if verify_kernel_rule(&upper_rule, None).is_ok()
                                && verify_kernel_rule(&lower_rule, None).is_ok()
                            {
                                return Some(upper_rule);
                            }
                        }
                    }
                }
                None
            }
            BinOp::Mul => {
                // Linear constant multiplication `k * x` or `x * k` with `k > 0`:
                let (k_opt, x_iv) = if li.min == li.max && li.min > 0 && li.min <= i64::MAX as i128 {
                    (Some(li.min as i64), ri)
                } else if ri.min == ri.max && ri.min > 0 && ri.min <= i64::MAX as i128 {
                    (Some(ri.min as i64), li)
                } else {
                    (None, li)
                };
                if let Some(k) = k_opt {
                    if in_i64_neg(x_iv.min) && in_i64_neg(x_iv.max) {
                        if let (Some(lo), Some(hi)) = (
                            (k as i128).checked_mul(x_iv.min),
                            (k as i128).checked_mul(x_iv.max),
                        ) {
                            if lo >= ty_min && hi <= ty_max {
                                let upper_rule = KernelRule::FarkasUnsat {
                                    constraints: vec![
                                        FarkasLinearLe { terms: vec![("x".into(), 1)], rhs: x_iv.max as i64 },
                                        FarkasLinearLe {
                                            terms: vec![("x".into(), -k)],
                                            rhs: neg_ty_max_p1 as i64,
                                        },
                                    ],
                                    multipliers: vec![k, 1],
                                };
                                let lower_rhs = if lo >= 0 {
                                    Some(-1i64)
                                } else if ty_min > i64::MIN as i128 {
                                    Some((ty_min - 1) as i64)
                                } else {
                                    None
                                };
                                if let Some(lrhs) = lower_rhs {
                                    let lower_rule = KernelRule::FarkasUnsat {
                                        constraints: vec![
                                            FarkasLinearLe {
                                                terms: vec![("x".into(), -1)],
                                                rhs: -(x_iv.min as i64),
                                            },
                                            FarkasLinearLe { terms: vec![("x".into(), k)], rhs: lrhs },
                                        ],
                                        multipliers: vec![k, 1],
                                    };
                                    if verify_kernel_rule(&upper_rule, None).is_ok()
                                        && verify_kernel_rule(&lower_rule, None).is_ok()
                                    {
                                        return Some(upper_rule);
                                    }
                                }
                            }
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Audits an L0-proved NonZero integer division/modulo denominator with `FarkasUnsat`.
    pub(super) fn try_audit_nonzero_div_farkas(
        &self,
        denom: &Expr,
        env: &L0Env,
    ) -> Option<taut_prove::proof_kernel::KernelRule> {
        use taut_prove::proof_kernel::{FarkasLinearLe, KernelRule, verify_kernel_rule};

        let iv = env.eval_abs_int(denom, None).interval;
        let rule = if iv.min >= 1 {
            let lo = iv.min.min(i64::MAX as i128) as i64;
            KernelRule::FarkasUnsat {
                constraints: vec![
                    FarkasLinearLe { terms: vec![("denom".into(), -1)], rhs: -lo },
                    FarkasLinearLe { terms: vec![("denom".into(), 1)], rhs: 0 },
                ],
                multipliers: vec![1, 1],
            }
        } else if iv.max <= -1 {
            let hi = iv.max.max(i64::MIN as i128) as i64;
            KernelRule::FarkasUnsat {
                constraints: vec![
                    FarkasLinearLe { terms: vec![("denom".into(), 1)], rhs: hi },
                    FarkasLinearLe { terms: vec![("denom".into(), -1)], rhs: 0 },
                ],
                multipliers: vec![1, 1],
            }
        } else {
            return None;
        };
        if verify_kernel_rule(&rule, None).is_ok() {
            Some(rule)
        } else {
            None
        }
    }

    pub(super) fn try_prove_list_index_in_bounds(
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
        q.speculative = true;
        q.rlimit = 60_000;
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

    pub(super) fn resolve_alias_predicate(&self, ty: &TypeExpr) -> Option<Expr> {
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

    pub(super) fn eval_type_subsumption(&self, src_ty: &TypeExpr, dst_ty: &TypeExpr) -> CastVerdict {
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

    pub(super) fn assume_type_facts_readonly(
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

    pub(super) fn eval_refinement_cast(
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
    pub(super) fn track_let_list_length(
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
                } else if self.expr_smt_encodable(&args[0].value) {
                    // Runtime `list_filled(n, v)` clamps negative `n` to length 0:
                    // `len(xs) == (if n >= 0 { n } else { 0 })`.
                    // Recording this exact piecewise equality lets downstream loops like
                    // `while i <= limit { flags[i] = ... }` automatically prove `limit >= 0`
                    // and `i < len(flags)` even without an explicit `requires limit >= 0`!
                    let clamped_rhs = Expr {
                        kind: ExprKind::If {
                            cond: Box::new(Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Ge,
                                    left: Box::new(args[0].value.clone()),
                                    right: Box::new(Expr { kind: ExprKind::Int(0), span }),
                                },
                                span,
                            }),
                            then_block: Block {
                                stmts: Vec::new(),
                                tail: Some(Box::new(args[0].value.clone())),
                                span,
                            },
                            else_branch: Some(Box::new(Expr { kind: ExprKind::Int(0), span })),
                        },
                        span,
                    };
                    smt_premises.push((
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Eq,
                                left: Box::new(Expr { kind: ExprKind::Ident(lk), span }),
                                right: Box::new(clamped_rhs),
                            },
                            span,
                        },
                        BTreeMap::new(),
                    ));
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

    pub(super) fn transfer_call_ret_sym(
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
    pub(super) fn apply_call_postconditions(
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

    pub(super) fn resolve_target_type(&self, target: &str, var_types: &BTreeMap<String, TypeExpr>) -> Option<TypeExpr> {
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

    pub(super) fn assume_target_type_facts(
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

    pub(super) fn widen_mutated_targets(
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
    pub(super) fn rename_expr_with_pre_ssa(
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
    pub(super) fn extract_scalar_phi_from_if(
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
    pub(super) fn extract_scalar_phi_from_expr(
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
    pub(super) fn extract_scalar_phi_from_block(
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

    pub(super) fn merge_mutated_targets_after_branches(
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

    pub(super) fn collect_mutated_targets_in_block(
        &self,
        blk: &Block,
        var_types: &BTreeMap<String, TypeExpr>,
        out: &mut BTreeSet<String>,
    ) {
        self.collect_mutated_targets_in_block_opt(blk, Some(var_types), out);
    }

    pub(super) fn collect_mutated_targets_in_expr(
        &self,
        expr: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
        out: &mut BTreeSet<String>,
    ) {
        self.collect_mutated_targets_in_expr_opt(expr, Some(var_types), out);
    }

    pub(super) fn collect_mutated_targets_in_block_opt(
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
                Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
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

    pub(super) fn collect_mutated_targets_in_expr_opt(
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
