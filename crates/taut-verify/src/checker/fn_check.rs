use super::*;

impl CheckerCtx {
    pub(super) fn check_fn(&mut self, f: &FnDecl) {
        let named = graph_calls::named_graph_calls(f, |op| self.all_fns.get(op)
            .is_some_and(|d|d.is_pure && d.params.iter().all(|p|!p.is_inout)));
        if f.is_evolution_lens_fn() {
            return;
        }
        let f = named.as_ref().unwrap_or(f);
        let prev_tp = self.cur_type_params.clone();
        let prev_bounds = self.cur_type_param_bounds.clone();
        let prev_unsafe = self.in_unsafe;
        let prev_ghost = self.in_ghost;
        let prev_floats = std::mem::take(&mut self.cur_float_sorts);
        let prev_bools = std::mem::take(&mut self.cur_bool_vars);
        let prev_shadowed_consts = std::mem::take(&mut self.cur_shadowed_consts);
        let prev_used_idents = std::mem::take(&mut self.cur_used_idents);
        let prev_call_ret_syms = std::mem::take(&mut self.cur_call_ret_syms);
        let prev_resolved_calls = std::mem::take(&mut self.cur_resolved_calls);
        let prev_outer_mutable_vars = std::mem::take(&mut self.cur_outer_mutable_vars);
        let prev_closure_mutated_vars = std::mem::take(&mut self.cur_closure_mutated_vars);
        let prev_file_id = self.cur_file_id;
        let prev_ssa_counter = self.ssa_counter;
        self.ssa_counter = 0;
        self.in_unsafe = f.is_unsafe;
        self.in_ghost = f.is_ghost;
        if f.span.file_id != 0 {
            self.cur_file_id = f.span.file_id;
        }
        for tp in &f.type_params {
            self.cur_type_params.insert(tp.clone());
        }
        for (k, v) in &f.type_param_bounds {
            self.cur_type_param_bounds.insert(k.clone(), v.clone());
        }
        for p in &f.params {
            self.check_type_bounds(&p.ty, p.span);
        }
        if let Some(rt) = &f.ret_ty {
            self.check_type_bounds(rt, f.span);
        }

        // Pre-populate `cur_used_idents` BEFORE creating ANY verifier-synthesized symbols
        // (`old__*`, `__len__*`, `__arr__*`, `__up_*`, `__uc_*`, `__sh_*`, `__ssa_*`, `__call_ret_*`)!
        for p in &f.params {
            self.cur_used_idents.insert(p.name.clone());
            if let Some(pred) = &p.predicate {
                collect_all_idents_expr(pred, &mut self.cur_used_idents);
            }
        }
        for cname in self.consts.keys() {
            self.cur_used_idents.insert(cname.clone());
        }
        for req in &f.requires {
            collect_all_idents_expr(req, &mut self.cur_used_idents);
        }
        for ens in &f.ensures {
            collect_all_idents_expr(ens, &mut self.cur_used_idents);
        }
        collect_all_idents_block(&f.body, &mut self.cur_used_idents);

        let mut env = L0Env {
            pure_fns: self.pure_fns.clone(),
            pure_fn_overloads: self.pure_fn_overloads.clone(),
            type_aliases: self.type_aliases.clone(),
            ..Default::default()
        };
        let mut smt_premises: Vec<(Expr, BTreeMap<String, String>)> = Vec::new();
        let mut smt_int_vars: BTreeSet<String> = BTreeSet::new();
        let mut var_types: BTreeMap<String, TypeExpr> = BTreeMap::new();
        let mut mutable_vars: BTreeSet<String> = BTreeSet::new();
        let raw_param_names: BTreeSet<String> = f.params.iter().map(|p| p.name.clone()).collect();

        // Canonicalize user parameters and constants whose names collide with verifier-reserved
        // namespaces (`result` or any name containing `__`, e.g. `old__x`, `__len__xs`, `p__f`,
        // `__sh_x_0`). Keep receiver `"self"` intact so method `self` resolution is preserved.
        let mut canon_map: BTreeMap<String, String> = BTreeMap::new();
        for p in &f.params {
            if p.name != "self" && (p.name == "result" || p.name.contains("__")) {
                let fresh = self.fresh_internal_name("__up");
                canon_map.insert(p.name.clone(), fresh);
            }
        }
        let const_entries: Vec<(String, ConstDecl, Option<i64>, Option<f64>)> = self
            .consts
            .iter()
            .map(|(k, (c, iv, fv))| (k.clone(), c.clone(), *iv, *fv))
            .collect();
        for (cname, cdecl, iv, fv) in const_entries {
            let def_pkg = self
                .file_packages
                .get(cdecl.span.file_id as usize)
                .copied()
                .unwrap_or(0);
            let reachable = self.is_symbol_visible_quiet(&cname, cdecl.span.file_id, Span::default())
                || self
                    .file_visibility
                    .get(self.cur_file_id as usize)
                    .is_some_and(|vis| vis.qualified_spans.values().any(|pkgs| pkgs.contains(&def_pkg)));
            if !reachable {
                continue;
            }
            if raw_param_names.contains(&cname) {
                self.cur_shadowed_consts.insert(cname);
                continue;
            }
            let eff_cname = if cname == "result" || cname.contains("__") {
                self.cur_shadowed_consts.insert(cname.clone());
                let fresh = self.fresh_internal_name("__uc");
                canon_map.insert(cname, fresh.clone());
                fresh
            } else {
                cname
            };
            let was_canonicalized = eff_cname.starts_with("__uc_");
            var_types.insert(eff_cname.clone(), cdecl.ty.clone());
            if let Some(n) = iv {
                env.set_int(&eff_cname, AbsInt::exact(n as i128));
                smt_int_vars.insert(eff_cname.clone());
                smt_premises.push((
                    Self::make_bind_eq(
                        eff_cname.clone(),
                        Expr { kind: ExprKind::Int(n), span: cdecl.span },
                        cdecl.span,
                    ),
                    BTreeMap::new(),
                ));
            }
            if let Some(x) = fv {
                env.set_float(&eff_cname, x, x);
                if let Some(sk) = self.float_scalar_of_ty(&cdecl.ty) {
                    env.float_precisions.insert(eff_cname.clone(), sk);
                }
                let fsort = self
                    .float_sort_of_ty(&cdecl.ty)
                    .unwrap_or(crate::smt::SmtSort::Float64);
                self.cur_float_sorts.insert(eff_cname.clone(), fsort);
                if was_canonicalized {
                    smt_premises.push((
                        Self::make_bind_eq(
                            eff_cname.clone(),
                            Expr { kind: ExprKind::Float(x), span: cdecl.span },
                            cdecl.span,
                        ),
                        BTreeMap::new(),
                    ));
                }
            }
            if self.is_bool_ty(&cdecl.ty) {
                self.cur_bool_vars.insert(eff_cname.clone());
                if was_canonicalized {
                    if let ExprKind::Bool(b) = cdecl.value.kind {
                        env.bools.insert(eff_cname.clone(), b);
                        smt_premises.push((
                            Self::make_bind_eq(
                                eff_cname.clone(),
                                Expr { kind: ExprKind::Bool(b), span: cdecl.span },
                                cdecl.span,
                            ),
                            BTreeMap::new(),
                        ));
                    }
                }
            }
        }

        let mut f_canon = f.clone();
        if !canon_map.is_empty() {
            let empty_scope = BTreeSet::new();
            let mut pred_canon = canon_map.clone();
            pred_canon.remove("self");
            for p in &mut f_canon.params {
                if let Some(new_name) = canon_map.get(&p.name) {
                    p.name = new_name.clone();
                }
                if let Some(pred) = &mut p.predicate {
                    *pred = self.alpha_rename_expr_with_init(
                        pred,
                        &empty_scope,
                        &pred_canon,
                        &pred_canon,
                    );
                }
            }
            for req in &mut f_canon.requires {
                *req = self.alpha_rename_expr_with_init(
                    req,
                    &empty_scope,
                    &canon_map,
                    &canon_map,
                );
            }
            // In `ensures`, `result` ALWAYS denotes the function's return value, NEVER a parameter/const!
            let mut ens_canon = canon_map.clone();
            ens_canon.remove("result");
            if !ens_canon.is_empty() {
                for ens in &mut f_canon.ensures {
                    *ens = self.alpha_rename_expr_with_init(
                        ens,
                        &empty_scope,
                        &ens_canon,
                        &ens_canon,
                    );
                }
            }
        }
        let param_names: BTreeSet<String> = f_canon.params.iter().map(|p| p.name.clone()).collect();
        collect_lambda_mutated_vars_block(&f_canon.body, &mut self.cur_closure_mutated_vars);

        // 0b. Validate parameter default expressions in isolated const-only scope (no param/local capture)
        for p in &f_canon.params {
            if let Some(def) = &p.default {
                if p.is_inout {
                    self.diagnostics.push(Diagnostic {
                        code: "E0202".into(),
                        message: format!(
                            "`inout` parameter `{}` of `{}` cannot have a default value",
                            p.name, f.name
                        ),
                        span: def.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                } else {
                    let mut def_env = env.clone();
                    let mut def_smt_vars = smt_int_vars.clone();
                    let mut def_smt_premises = smt_premises.clone();
                    let def_var_types = var_types.clone();
                    let def_mut = BTreeSet::new();
                    let mut def_ret = false;
                    self.check_expr(
                        def,
                        &f_canon,
                        &mut def_env,
                        &mut def_smt_vars,
                        &mut def_smt_premises,
                        &def_var_types,
                        &def_mut,
                        &None,
                        &mut def_ret,
                    );
                    let def_ty = self.infer_expr_type_expected(def, Some(&p.ty), &def_var_types);
                    if !self.types_compatible(&p.ty, &def_ty) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0205".into(),
                            message: format!(
                                "default value for parameter `{}` of `{}`: expected `{}`, found `{}`",
                                p.name,
                                f.name,
                                p.ty.display_name(),
                                def_ty.display_name()
                            ),
                            span: def.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    self.check_expr_satisfies_type(
                        def,
                        &p.ty,
                        &def_env,
                        &def_smt_vars,
                        &def_smt_premises,
                        &format!("default value for parameter `{}` of `{}`", p.name, f.name),
                        def.span,
                    );
                }
            }
        }

        // 1. Register parameters, mutability, dyn object-safety, refinements, `old(...)` snapshots & record invariants
        {
            let fn_scope_span = Span {
                file_id: f.span.file_id,
                start: f.span.start,
                end: f.body.span.end.max(f.span.end),
                line: f.span.line,
                col: f.span.col,
            };
            let mut fn_param_scope = BTreeMap::new();
            for p in &f.params {
                if let Some(clean_name) = unshadow_semantic_name(&p.name) {
                    if let Some(disp) = semantic_display_type(&p.effective_type()) {
                        fn_param_scope.insert(clean_name.clone(), disp);
                    }
                    self.push_semantic_binding_def(fn_scope_span, clean_name, p.span);
                }
            }
            self.push_semantic_scope(fn_scope_span, fn_param_scope);
        }
        for p in &f_canon.params {
            let eff_ty = p.effective_type();
            self.check_dyn_type_valid(&eff_ty, p.span);
            var_types.insert(p.name.clone(), eff_ty.clone());
            if p.is_inout {
                mutable_vars.insert(p.name.clone());
            }
            self.assume_type_facts(
                &p.name,
                &eff_ty,
                &mut env,
                &mut smt_int_vars,
                &mut smt_premises,
            );
            if let Some(pred) = &p.predicate {
                env.assume_expr(pred, Some(&p.name));
                if self.is_float_ty(&p.ty) {
                    env.assume_float_expr(pred, Some(&p.name));
                }
                let mut subst = BTreeMap::new();
                subst.insert("self".into(), p.name.clone());
                smt_premises.push((pred.clone(), subst));
            }
            // Snapshot entry state `old__p` (and `old__p__field`) for `inout` parameters so `ensures` can prove `old(...)`!
            if p.is_inout {
                let old_k = format!("old__{}", p.name);
                self.cur_used_idents.insert(old_k.clone());
                if self.is_int_type_name(&p.ty.display_name()) {
                    let cur_abs = env.get_int(&p.name);
                    env.set_int(old_k.clone(), cur_abs);
                    env.diffs.insert((p.name.clone(), old_k.clone()), 0);
                    env.diffs.insert((old_k.clone(), p.name.clone()), 0);
                    smt_int_vars.insert(old_k.clone());
                    smt_premises.push((
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Eq,
                                left: Box::new(Expr { kind: ExprKind::Ident(old_k), span: p.span }),
                                right: Box::new(Expr { kind: ExprKind::Ident(p.name.clone()), span: p.span }),
                            },
                            span: p.span,
                        },
                        BTreeMap::new(),
                    ));
                } else if let Some(fsort) = self.float_sort_of_ty(&p.ty) {
                    if let Some((lo, hi)) = env.floats.get(&p.name).copied() {
                        env.set_float(old_k.clone(), lo, hi);
                    }
                    self.cur_float_sorts.insert(old_k.clone(), fsort);
                    smt_premises.push((
                        Self::make_bind_eq(
                            old_k,
                            Expr { kind: ExprKind::Ident(p.name.clone()), span: p.span },
                            p.span,
                        ),
                        BTreeMap::new(),
                    ));
                } else if self.is_bool_ty(&p.ty) {
                    self.cur_bool_vars.insert(old_k.clone());
                    smt_premises.push((
                        Self::make_bind_eq(
                            old_k,
                            Expr { kind: ExprKind::Ident(p.name.clone()), span: p.span },
                            p.span,
                        ),
                        BTreeMap::new(),
                    ));
                } else if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(&p.ty) {
                    if let Some(rec) = self.records.get(&rname).cloned() {
                        for fld in &rec.fields {
                            let fk = format!("{}.{}", p.name, fld.name);
                            let ok = format!("old__{}__{}", p.name, fld.name);
                            self.cur_used_idents.insert(ok.clone());
                            if self.is_int_type_name(&fld.ty.display_name()) {
                                let cur_abs = env.get_int(&fk);
                                env.set_int(ok.clone(), cur_abs);
                                smt_int_vars.insert(ok.clone());
                                smt_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr { kind: ExprKind::Ident(ok), span: p.span }),
                                            right: Box::new(Expr { kind: ExprKind::Ident(fk), span: p.span }),
                                        },
                                        span: p.span,
                                    },
                                    BTreeMap::new(),
                                ));
                            }
                        }
                    }
                }
            }
        }
        if let Some(rt) = &f_canon.ret_ty {
            self.check_dyn_type_valid(rt, f_canon.span);
        }

        // 2. Assume function `requires`
        for req in &f_canon.requires {
            env.assume_expr(req, None);
            env.assume_float_expr(req, None);
            smt_premises.push((req.clone(), BTreeMap::new()));
        }

        // 3. Static Effect, Purity & Memory Contract Checks (`async`, `pure`, `@mem.no_heap`, `@mem.fip`, `@mem.arena`, Tier-2 Escape & Stack Promotion)
        let no_heap = f.attrs.iter().any(|a| a.name == "mem.no_heap");
        let is_fip = f.attrs.iter().any(|a| a.name == "mem.fip");
        let is_arena = f.attrs.iter().any(|a| a.name == "mem.arena");
        let non_esc = if f.is_ghost {
            BTreeSet::new()
        } else {
            analyze_function_escapes(f)
        };
        if !non_esc.is_empty() {
            self.non_escaping_vars.insert(f.name.clone(), non_esc.clone());
        }
        let scalar_only_records: BTreeSet<String> = self
            .records
            .iter()
            .filter(|(_, r)| {
                !r.attrs.iter().any(|a| a.name == "ffi.repr" || a.name == "ffi.packed")
                    && r.fields.iter().all(|fl| {
                        let base = self.resolve_base_type(&fl.ty);
                        matches!(
                            base,
                            TypeExpr::Named { name, .. }
                            if matches!(
                                name.as_str(),
                                "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                                | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                                | "CInt" | "CUInt" | "CSize" | "Float" | "Float32" | "Float64" | "Bool"
                            )
                        )
                    })
            })
            .map(|(k, _)| k.clone())
            .collect();
        let stack_promo = if f.is_ghost {
            BTreeSet::new()
        } else {
            compute_stack_promotable_vars(f, &non_esc, &scalar_only_records)
        };
        if !stack_promo.is_empty() {
            self.stack_promotable_vars
                .insert(f.name.clone(), stack_promo.clone());
        }
        let is_checkfree = f.attrs.iter().any(|a| a.name == "verify.checkfree");
        self.fn_summaries.insert(
            f.name.clone(),
            MirFnSummary {
                name: f.name.clone(),
                is_pure: f.is_pure,
                is_ghost: f.is_ghost,
                is_fip,
                is_arena,
                is_no_heap_alloc: no_heap,
                is_checkfree,
                param_count: f.params.len(),
                non_escaping_locals: non_esc.into_iter().collect(),
                stack_promotable_locals: stack_promo.into_iter().collect(),
                inferred_ret_interval: None,
            },
        );
        if !f.is_ghost {
            let prev_io_caps = self.cur_io_caps.clone();
            self.cur_io_caps = f.declared_io_caps();
            self.check_block_effects(&f.body, f.is_async, f.is_pure, no_heap, &f.name, false);
            self.cur_io_caps = prev_io_caps;
            if is_fip {
                let non_alloc_builtins: BTreeSet<&str> = BUILTIN_SIGS
                    .iter()
                    .filter(|b| !b.allocates)
                    .map(|b| b.name)
                    .collect();
                let fip_diags = verify_fip_function(f, &self.fip_fns, &self.no_heap_fns, &non_alloc_builtins);
                if fip_diags.is_empty() {
                    self.fip_verified_fns.insert(f.name.clone());
                    self.proofs.push(ProofRecord {
                        obligation: format!("@mem.fip zero-net-alloc proof for `{}`", f.name),
                        tier: ProofTier::L0Fast,
                        span: f.span,
                    });
                } else {
                    self.diagnostics.extend(fip_diags);
                }
            }
            if is_arena {
                let is_rc_ty = |t: &TypeExpr| -> bool {
                    let base = self.resolve_base_type(t);
                    !matches!(
                        base,
                        TypeExpr::Named { name, .. }
                            if matches!(
                                name.as_str(),
                                "Unit" | "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                                | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                                | "CInt" | "CUInt" | "CSize" | "Float" | "Float32" | "Float64" | "Bool"
                            )
                    )
                };
                let arena_diags = verify_arena_function(f, &is_rc_ty);
                if arena_diags.is_empty() {
                    self.arena_verified_fns.insert(f.name.clone());
                    self.proofs.push(ProofRecord {
                        obligation: format!("@mem.arena Tier-2 slab scope safety proof for `{}`", f.name),
                        tier: ProofTier::L0Fast,
                        span: f.span,
                    });
                } else {
                    self.diagnostics.extend(arena_diags);
                }
            }
        }

        // 4. Walk statements & tail expression checking types, exhaustiveness, requires, div-by-zero, mutate & early returns.
        // Alpha-rename any shadowed local/pattern/for bindings in a cloned body (preserving ALL spans
        // and keeping function parameters untouched!) so:
        //   - `ensures` contracts ALWAYS refer to the original function parameters (not shadowed locals),
        //   - self-shadowing (`let x = x + 1`, `let p = R { v = p.v + 1 }`, `let a = list_filled(len(a)+1, 0)`,
        //     `let x = f(x)`) NEVER generates contradictory SMT equations,
        //   - cross-type shadowing (`x Float` -> `let x = i Int`) NEVER collides in SMT variable sorts, and
        //   - shadowed global `const` names NEVER inherit global constant values!
        let mut initial_scope = param_names.clone();
        for k in raw_param_names {
            initial_scope.insert(k);
        }
        for cname in self.consts.keys() {
            initial_scope.insert(cname.clone());
        }
        for v in canon_map.values() {
            initial_scope.insert(v.clone());
        }
        // Reserve contract/verifier special symbols so local bindings like `let result = 1`
        // or `let __val = 1` are alpha-renamed and never collide with `ensures result` or `__val`!
        for reserved in ["result", "__val", "self", "__elem__"] {
            initial_scope.insert(reserved.to_string());
        }
        let alpha_body =
            self.alpha_rename_body_with_init(&f.body, &initial_scope, &canon_map, &canon_map);
        let mut active_mutate: Option<String> = None;
        let mut saw_return = false;
        let tail_expr = self.check_block(
            &alpha_body,
            &f_canon,
            &mut env,
            &mut smt_int_vars,
            &mut smt_premises,
            &mut var_types,
            &mut mutable_vars,
            &mut active_mutate,
            &mut saw_return,
        );

        // 5. Verify return type & refinement on final tail expression (early `Stmt::Return` paths were already checked!)
        if let Some(ret_expr) = &tail_expr {
            let is_unit_fn = match &f_canon.ret_ty {
                None => true,
                Some(rt) => matches!(
                    self.resolve_base_type(rt),
                    TypeExpr::Named { name, .. } if name == "Unit"
                ),
            };
            if is_unit_fn {
                // Default implicit discard in `Unit`-returning functions: non-`@must_use` tail values
                // are silently discarded; `@must_use` (including `Result`) must be handled or `discard`ed!
                self.check_unused_must_use_expr(ret_expr, &f_canon.name, &var_types, ret_expr.span);
            } else if let Some(ret_ty) = &f_canon.ret_ty {
                let actual_ty = self.infer_expr_type_expected(ret_expr, Some(ret_ty), &var_types);
                if !self.types_compatible(ret_ty, &actual_ty) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "return type mismatch in `{}`: expected `{}`, found `{}`",
                            f_canon.name,
                            ret_ty.display_name(),
                            actual_ty.display_name()
                        ),
                        span: ret_expr.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_satisfies_type(
                    ret_expr,
                    ret_ty,
                    &env,
                    &smt_int_vars,
                    &smt_premises,
                    &format!("return value of `{}`", f_canon.name),
                    ret_expr.span,
                );
            }
            for ens in &f_canon.ensures {
                self.check_ensures(&f_canon, ens, Some(ret_expr), &env, &smt_int_vars, &smt_premises, &var_types);
            }
            // I4: Interprocedural Pure Return Summary Inference — automatically infer `[lo, hi]`
            // return bounds for pure integer functions without explicit `ensures` so callers benefit!
            if !saw_return && self.may_infer_pure_int_ensures(f) {
                {
                    {
                        let abs = eval_abs_int_branch_sensitive(&env, ret_expr);
                        let has_lo = abs.interval.min > (i64::MIN as i128) / 2
                            && abs.interval.min <= i64::MAX as i128;
                        let has_hi = abs.interval.max < (i64::MAX as i128) / 2
                            && abs.interval.max >= i64::MIN as i128;
                        if has_lo || has_hi {
                            let res_id = Expr {
                                kind: ExprKind::Ident("result".into()),
                                span: f.span,
                            };
                            let mut inferred_ens = Vec::new();
                            if has_lo {
                                inferred_ens.push(Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Ge,
                                        left: Box::new(res_id.clone()),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(abs.interval.min as i64),
                                            span: f.span,
                                        }),
                                    },
                                    span: f.span,
                                });
                            }
                            if has_hi {
                                inferred_ens.push(Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Le,
                                        left: Box::new(res_id),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(abs.interval.max as i64),
                                            span: f.span,
                                        }),
                                    },
                                    span: f.span,
                                });
                            }
                            if let Some(af) = Arc::make_mut(&mut self.all_fns).get_mut(&f.name) {
                                if af.span == f.span {
                                    af.ensures.extend(inferred_ens.clone());
                                }
                            }
                            if let Some(ov) = Arc::make_mut(&mut self.fn_overloads).get_mut(&f.name) {
                                for cand in ov.iter_mut() {
                                    if cand.span == f.span {
                                        cand.ensures.extend(inferred_ens.clone());
                                    }
                                }
                            }
                            // Drop `env` first so `Arc::strong_count == 1` and `Arc::make_mut` mutates in-place (zero clone!).
                            drop(env);
                            if let Some(pf) = Arc::make_mut(&mut self.pure_fns).get_mut(&f.name) {
                                if pf.span == f.span {
                                    pf.ensures.extend(inferred_ens.clone());
                                }
                            }
                            if let Some(pov) = Arc::make_mut(&mut self.pure_fn_overloads).get_mut(&f.name) {
                                for cand in pov.iter_mut() {
                                    if cand.span == f.span {
                                        cand.ensures.extend(inferred_ens.clone());
                                    }
                                }
                            }
                            if has_lo && has_hi {
                                if let Some(sum) = self.fn_summaries.get_mut(&f.name) {
                                    sum.inferred_ret_interval =
                                        Some((abs.interval.min as i64, abs.interval.max as i64));
                                }
                            }
                        }
                    }
                }
            }
        } else if !saw_return {
            for ens in &f_canon.ensures {
                self.check_ensures(&f_canon, ens, None, &env, &smt_int_vars, &smt_premises, &var_types);
            }
        }
        // 6. Post-checking contracts: `@verify.checkfree` (E0622) and `@linear`/`@must_use` resource tokens (E0821)
        if !f.is_ghost {
            if is_checkfree {
                let is_flt_expr = |e: &Expr| -> bool {
                    let t = self.infer_expr_type(e, &var_types);
                    matches!(
                        self.resolve_base_type(&t),
                        TypeExpr::Named { name, .. } if matches!(name.as_str(), "Float" | "Float32" | "Float64")
                    )
                };
                let cf_diags = verify_checkfree_function(
                    f,
                    &self.proved_safe_indices,
                    &self.proved_no_overflow,
                    &self.proved_nonzero_divs,
                    &self.infallible_casts,
                    &is_flt_expr,
                );
                if cf_diags.is_empty() {
                    self.checkfree_verified_fns.insert(f.name.clone());
                    self.proofs.push(ProofRecord {
                        obligation: format!("@verify.checkfree zero-runtime-checks proof for `{}`", f.name),
                        tier: ProofTier::L0Fast,
                        span: f.span,
                    });
                } else {
                    self.diagnostics.extend(cf_diags);
                }
            }
            if !self.linear_records.is_empty() {
                let infer_linear_ty = |e: &Expr, lmap: &BTreeMap<String, String>| -> Option<String> {
                    match &e.kind {
                        ExprKind::RecordLit { name, .. } => Some(name.clone()),
                        ExprKind::Ident(v) => lmap.get(v).cloned().or_else(|| {
                            var_types
                                .get(v)
                                .and_then(|t| type_expr_to_linear_name(t, &self.linear_records))
                        }),
                        ExprKind::Try(inner) => {
                            let base = match &inner.kind {
                                ExprKind::Ident(v) => lmap.get(v).cloned(),
                                _ => {
                                    let t = self.infer_expr_type(inner, &var_types);
                                    type_expr_to_linear_name(&t, &self.linear_records)
                                }
                            }?;
                            base.strip_prefix("Result[")
                                .or_else(|| base.strip_prefix("Option["))
                                .and_then(|s| s.strip_suffix(']'))
                                .map(|s| s.to_string())
                        }
                        ExprKind::Call { callee, args } => {
                            match &callee.kind {
                                ExprKind::Ident(fnm) => {
                                    if (fnm == "Ok" || fnm == "Some") && args.len() == 1 {
                                        let arg_t = self.infer_expr_type(&args[0].value, &var_types);
                                        if let Some(an) = type_expr_to_linear_name(&arg_t, &self.linear_records) {
                                            if self.linear_records.contains(&an) {
                                                let wrap = if fnm == "Ok" { "Result" } else { "Option" };
                                                return Some(format!("{}[{}]", wrap, an));
                                            }
                                        }
                                    }
                                    self.all_fns.get(fnm).and_then(|fd| {
                                        fd.ret_ty
                                            .as_ref()
                                            .and_then(|rt| type_expr_to_linear_name(rt, &self.linear_records))
                                    })
                                }
                                ExprKind::Field { target, field } => {
                                    // Enum variant ctor `Result.Ok(tok)` / `Option.Some(tok)`
                                    if (field == "Ok" || field == "Some") && args.len() == 1 {
                                        let arg_t = self.infer_expr_type(&args[0].value, &var_types);
                                        if let Some(an) = type_expr_to_linear_name(&arg_t, &self.linear_records) {
                                            if self.linear_records.contains(&an) {
                                                let wrap = if field == "Ok" { "Result" } else { "Option" };
                                                return Some(format!("{}[{}]", wrap, an));
                                            }
                                        }
                                    }
                                    // Inherent method call `recv.method(...)` or assoc `Type.new(...)`
                                    let recv_name = match &target.kind {
                                        ExprKind::Ident(s) => lmap
                                            .get(s)
                                            .cloned()
                                            .or_else(|| {
                                                var_types.get(s).and_then(|t| {
                                                    type_expr_to_linear_name(t, &self.linear_records)
                                                })
                                            })
                                            .or_else(|| Some(s.clone())),
                                        _ => {
                                            let rt = self.infer_expr_type(target, &var_types);
                                            type_expr_to_linear_name(&rt, &self.linear_records)
                                        }
                                    };
                                    recv_name.and_then(|rty| {
                                        self.resolve_method_sig(&named_ty(&rty), field)
                                            .or_else(|| self.resolve_assoc_method_sig(&rty, field))
                                            .or_else(|| self.all_fns.get(&format!("{}::{}", rty, field)).cloned())
                                            .or_else(|| self.all_fns.get(&format!("{}.{}", rty, field)).cloned())
                                            .and_then(|fd| {
                                                fd.ret_ty.as_ref().and_then(|rt| {
                                                    type_expr_to_linear_name(rt, &self.linear_records)
                                                })
                                            })
                                    })
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                };
                let is_param_borrowing =
                    |call_expr: &Expr, param_idx: usize, lmap: &BTreeMap<String, String>| -> bool {
                        let ExprKind::Call { callee, .. } = &call_expr.kind else {
                            return false;
                        };
                        let fd_opt: Option<FnDecl> = match &callee.kind {
                            ExprKind::Ident(fnm) => self.all_fns.get(fnm).cloned(),
                            ExprKind::Field { target, field } => {
                                let rty = match &target.kind {
                                    ExprKind::Ident(s) => lmap
                                        .get(s)
                                        .cloned()
                                        .or_else(|| {
                                            var_types.get(s).and_then(|t| {
                                                type_expr_to_linear_name(t, &self.linear_records)
                                            })
                                        })
                                        .or_else(|| Some(s.clone())),
                                    _ => {
                                        let rt = self.infer_expr_type(target, &var_types);
                                        type_expr_to_linear_name(&rt, &self.linear_records)
                                    }
                                };
                                rty.and_then(|r| {
                                    self.resolve_method_sig(&named_ty(&r), field)
                                        .or_else(|| self.resolve_assoc_method_sig(&r, field))
                                        .or_else(|| self.all_fns.get(&format!("{}::{}", r, field)).cloned())
                                        .or_else(|| self.all_fns.get(&format!("{}.{}", r, field)).cloned())
                                })
                            }
                            _ => None,
                        };
                        let Some(fd) = fd_opt else {
                            return false;
                        };
                        if fd.attrs.iter().any(|a| a.name == "borrow") {
                            return true;
                        }
                        fd.params.get(param_idx).is_some_and(|p| p.is_inout)
                    };
                let lin_diags = verify_linear_tokens(
                    f,
                    &self.linear_records,
                    &infer_linear_ty,
                    &is_param_borrowing,
                );
                self.diagnostics.extend(lin_diags);
            }
            if crate::gpu_graph::has_kernel_attr(&f.attrs) {
                for p in &f.params { self.check_kernel_precision(f, &p.ty, p.span); }
                if let Some(ret) = &f.ret_ty { self.check_kernel_precision(f, ret, f.span); }
                let (k_diags, k_proofs) = crate::gpu_graph::verify_gpu_kernel_safety(f);
                self.diagnostics.extend(k_diags);
                self.proofs.extend(k_proofs);
            }
            if crate::gpu_graph::has_gpu_graph_attr(&f.attrs) {
                let (plan, g_diags, g_proofs) =
                    crate::gpu_graph::analyze_gpu_graph_fn(f, &self.all_fns);
                self.diagnostics.extend(g_diags);
                self.proofs.extend(g_proofs);
                self.gpu_graphs.push(plan);
            }
        }
        self.cur_type_params = prev_tp;
        self.cur_type_param_bounds = prev_bounds;
        self.in_unsafe = prev_unsafe;
        self.in_ghost = prev_ghost;
        self.cur_float_sorts = prev_floats;
        self.cur_bool_vars = prev_bools;
        self.cur_shadowed_consts = prev_shadowed_consts;
        self.cur_used_idents = prev_used_idents;
        self.cur_call_ret_syms = prev_call_ret_syms;
        self.cur_resolved_calls = prev_resolved_calls;
        self.cur_outer_mutable_vars = prev_outer_mutable_vars;
        self.cur_closure_mutated_vars = prev_closure_mutated_vars;
        self.cur_file_id = prev_file_id;
        self.ssa_counter = prev_ssa_counter;
    }

    pub(super) fn check_block_effects(
        &mut self,
        blk: &Block,
        in_async: bool,
        in_pure: bool,
        no_heap: bool,
        fn_name: &str,
        inside_block_on: bool,
    ) {
        let saved_crit = self.in_critical_section;
        let mut lock_depth = 0usize;
        for s in &blk.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                    self.check_expr_effects(value, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Assign { target, value, span, .. } => {
                    if !self.active_phases.is_empty() {
                        if let Some(root) = expr_root_ident(target) {
                            if self.active_phases.iter().any(|p| p == root) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0862".into(),
                                    message: format!(
                                        "cannot reassign or structurally mutate pinned store `{}` inside `phase({})` block in `{}`",
                                        root, root, fn_name
                                    ),
                                    span: *span,
                                    notes: vec![
                                        "complete the `phase(...)` access block before reassigning or mutating the store handle".into(),
                                    ],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    self.check_expr_effects(value, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Return { value: Some(e), .. } => {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Expr { expr: e, .. } => {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    if is_lock_acquire_expr(e) {
                        lock_depth += 1;
                        if self.in_critical_section.is_none() {
                            self.in_critical_section = Some("mutex lock");
                        }
                    } else if is_lock_release_expr(e) {
                        lock_depth = lock_depth.saturating_sub(1);
                        if lock_depth == 0 {
                            self.in_critical_section = saved_crit;
                        }
                    }
                }
                Stmt::Assert { cond, .. } => {
                    self.check_expr_effects(cond, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Mutate { body, .. } => {
                    let prev = self.in_critical_section;
                    self.in_critical_section = Some("mutate");
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.in_critical_section = prev;
                }
                Stmt::Phase { target, body, .. } => {
                    let prev = self.in_critical_section;
                    self.in_critical_section = Some("phase");
                    self.active_phases.push(target.clone());
                    self.check_phase_escape(body, target, fn_name);
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.active_phases.pop();
                    self.in_critical_section = prev;
                }
                Stmt::Defer { body, .. } => {
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::Ghost { .. } => {
                    // Ghost blocks are erased before codegen -> zero runtime effect or heap allocation!
                }
                Stmt::While { cond, body, .. } => {
                    self.check_expr_effects(cond, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                Stmt::For { iter, body, .. } => {
                    self.check_expr_effects(iter, in_async, in_pure, no_heap, fn_name, inside_block_on);
                    self.check_block_effects(body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
                _ => {}
            }
        }
        if let Some(t) = &blk.tail {
            self.check_expr_effects(t, in_async, in_pure, no_heap, fn_name, inside_block_on);
        }
        self.in_critical_section = saved_crit;
    }

    pub(super) fn check_expr_effects(
        &mut self,
        expr: &Expr,
        in_async: bool,
        in_pure: bool,
        no_heap: bool,
        fn_name: &str,
        inside_block_on: bool,
    ) {
        match &expr.kind {
            ExprKind::Await(inner) => {
                if let Some(crit) = self.in_critical_section {
                    let (code, msg, note) = if crit == "phase" {
                        (
                            "E0861",
                            format!(
                                "cannot suspend with `await` inside `phase(...)` short access block in `{}`",
                                fn_name
                            ),
                            "exit the `phase(...)` block before awaiting to preserve handle stability and prevent view invalidation",
                        )
                    } else {
                        (
                            "E0603",
                            format!(
                                "cannot suspend with `await` inside `{}` critical section in `{}`",
                                crit, fn_name
                            ),
                            "release locks or complete `mutate` before awaiting to prevent deadlocks and broken invariants",
                        )
                    };
                    self.diagnostics.push(Diagnostic {
                        code: code.into(),
                        message: msg,
                        span: expr.span,
                        notes: vec![note.into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                if in_pure {
                    self.diagnostics.push(Diagnostic {
                        code: "E0602".into(),
                        message: format!("pure function `{}` cannot use `await`", fn_name),
                        span: expr.span,
                        notes: vec!["remove `pure` or move suspension to an `async fn`".into()],
                        counterexample: BTreeMap::new(),
                    });
                } else if !in_async {
                    self.diagnostics.push(Diagnostic {
                        code: "E0601".into(),
                        message: format!(
                            "async effect violation: `await` used inside synchronous function `{}`",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec![
                            "mark the enclosing function `async fn` or drive futures via `block_on(...)`".into(),
                        ],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_effects(inner, in_async, in_pure, no_heap, fn_name, true);
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: record allocation `{}`",
                            fn_name, name
                        ),
                        span: expr.span,
                        notes: vec!["functions annotated `@mem.no_heap` must stay strictly stack/register-only".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for (_, v) in fields {
                    self.check_expr_effects(v, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::List(elems) => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: heap list allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid dynamic `List` literals inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for e in elems {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::Str(_) => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: heap Text allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid dynamic `Text` allocations inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
            ExprKind::Call { callee, args } => {
                let is_block_on = matches!(&callee.kind, ExprKind::Ident(s) if s == "block_on" || s == "async_task");
                if let ExprKind::Ident(fname) = &callee.kind {
                    let is_overloaded_user_fn = self.fn_overloads.get(fname).is_some_and(|v| v.len() > 1);
                    if !is_overloaded_user_fn {
                        if self.async_fns.contains(fname) && !in_async && !inside_block_on {
                            self.diagnostics.push(Diagnostic {
                                code: "E0601".into(),
                                message: format!(
                                    "async effect violation: `{}` is `async` and cannot be called directly from sync fn `{}`",
                                    fname, fn_name
                                ),
                                span: expr.span,
                                notes: vec![format!("use `await {}(...)` inside an `async fn` or `block_on({}(...))`", fname, fname)],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        // Purity enforcement: `pure fn` cannot call impure user functions or impure OS syscalls!
                        if in_pure {
                            if let Some(target_fn) = self.all_fns.get(fname) {
                                let eff_params = target_fn.effect_params();
                                let decl_effs = target_fn.declared_effects();
                                let is_effect_poly_pure = !eff_params.is_empty()
                                    && decl_effs
                                        .iter()
                                        .all(|e| e == "pure" || eff_params.contains(e));
                                let has_impure_decl = decl_effs
                                    .iter()
                                    .any(|e| matches!(e.as_str(), "io" | "net" | "db" | "async"));
                                if has_impure_decl || (!target_fn.is_pure && !is_effect_poly_pure) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0610".into(),
                                        message: format!(
                                            "purity violation: `pure fn {}` cannot call non-pure function `{}`",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("mark `{}` as `pure fn`, make it effect-polymorphic `[effect E] / E`, or remove `pure` from `{}`", fname, fn_name)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            } else if let Some(b) = lookup_builtin(fname) {
                                if !b.is_pure {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0610".into(),
                                        message: format!(
                                            "purity violation: `pure fn {}` cannot call impure builtin/syscall `{}`",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec!["remove `pure` or move I/O effects out of pure functions".into()],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                        // Fine-grained `io[Cap]` capability enforcement (`E0860`, docs/05 §2.1 & ADR-0001 D04)
                        if let Some(allowed_caps) = self.cur_io_caps.clone() {
                            self.check_call_io_caps(fname, args, &allowed_caps, fn_name, expr.span);
                        }
                        // Phase structural mutation guard (`E0862`) for `store_remove`/`store_clear`/`store_compact`
                        if !self.active_phases.is_empty()
                            && matches!(
                                fname.as_str(),
                                "store_remove" | "store_clear" | "store_compact"
                            )
                        {
                            if let Some(first_arg) = args.first() {
                                if let Some(root) = expr_root_ident(&first_arg.value) {
                                    if self.active_phases.iter().any(|p| p == root) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0862".into(),
                                            message: format!(
                                                "cannot call structural mutation `{}` on pinned store `{}` inside `phase({})` block in `{}`",
                                                fname, root, root, fn_name
                                            ),
                                            span: expr.span,
                                            notes: vec![
                                                "defer store removal/clearing until after the `phase(...)` block exits".into(),
                                            ],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                        // `@mem.no_heap` enforcement on calls!
                        if no_heap {
                            if self.all_fns.contains_key(fname) {
                                if !self.no_heap_fns.contains(fname) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0701".into(),
                                        message: format!(
                                            "`@mem.no_heap` contract violated in `{}`: callee `{}` is not annotated `@mem.no_heap`",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("annotate `{}` with `@mem.no_heap` to call it from a no-alloc hot path", fname)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            } else if let Some(b) = lookup_builtin(fname) {
                                if b.allocates {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0701".into(),
                                        message: format!(
                                            "`@mem.no_heap` contract violated in `{}`: `{}(...)` allocates on the heap",
                                            fn_name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            } else if self.enum_variants.contains_key(fname) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0701".into(),
                                    message: format!(
                                        "`@mem.no_heap` contract violated in `{}`: enum allocation `{}(...)`",
                                        fn_name, fname
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                }
                if let ExprKind::Field { target: recv, field } = &callee.kind {
                    if !self.active_phases.is_empty()
                        && matches!(
                            field.as_str(),
                            "remove" | "clear" | "compact" | "swap_remove" | "truncate" | "drain"
                        )
                    {
                        if let Some(root) = expr_root_ident(recv) {
                            if self.active_phases.iter().any(|p| p == root) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0862".into(),
                                    message: format!(
                                        "cannot call structural mutation `{}.{}(...)` inside `phase({})` block in `{}`",
                                        root, field, root, fn_name
                                    ),
                                    span: expr.span,
                                    notes: vec![
                                        "structural removal/compaction is forbidden during an active `phase(...)` access window; perform it after exiting the block".into(),
                                    ],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if let Some(allowed_caps) = self.cur_io_caps.clone() {
                        if let Some(req_cap) = builtin_required_io_cap(field) {
                            if !allowed_caps.contains(req_cap) {
                                let allowed_str = format_io_caps(&allowed_caps);
                                self.diagnostics.push(Diagnostic {
                                    code: "E0860".into(),
                                    message: format!(
                                        "capability violation in `{}`: method `.{}()` requires `io[{}]`, but function declares `{}`",
                                        fn_name, field, req_cap, allowed_str
                                    ),
                                    span: expr.span,
                                    notes: vec![format!("add `{}` to the function's `/ io[...]` capability list", req_cap)],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if no_heap && field == "parse" {
                        self.diagnostics.push(Diagnostic {
                            code: "E0701".into(),
                            message: format!(
                                "`@mem.no_heap` contract violated in `{}`: `.parse(...)` allocates a Result/Record",
                                fn_name
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                for a in args {
                    self.check_expr_effects(
                        &a.value,
                        in_async,
                        in_pure,
                        no_heap,
                        fn_name,
                        inside_block_on || is_block_on,
                    );
                }
            }
            ExprKind::Binary { op, left, right } => {
                if no_heap && matches!(op, BinOp::Concat) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: string concatenation `++` allocates on the heap",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_effects(left, in_async, in_pure, no_heap, fn_name, inside_block_on);
                self.check_expr_effects(right, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Unary { expr: inner, .. } => {
                self.check_expr_effects(inner, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.check_expr_effects(cond, in_async, in_pure, no_heap, fn_name, inside_block_on);
                self.check_block_effects(then_block, in_async, in_pure, no_heap, fn_name, inside_block_on);
                if let Some(eb) = else_branch {
                    self.check_expr_effects(eb, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_expr_effects(scrutinee, in_async, in_pure, no_heap, fn_name, inside_block_on);
                for a in arms {
                    self.check_expr_effects(&a.body, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::Block(b) => {
                self.check_block_effects(b, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Tuple(elems) => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: heap tuple allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid tuple allocations inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                for e in elems {
                    self.check_expr_effects(e, in_async, in_pure, no_heap, fn_name, inside_block_on);
                }
            }
            ExprKind::TupleIndex { target, .. } | ExprKind::Try(target) => {
                self.check_expr_effects(target, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Range { start, end } => {
                self.check_expr_effects(start, in_async, in_pure, no_heap, fn_name, inside_block_on);
                self.check_expr_effects(end, in_async, in_pure, no_heap, fn_name, inside_block_on);
            }
            ExprKind::Lambda { body, .. } => {
                if no_heap {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: closure allocation",
                            fn_name
                        ),
                        span: expr.span,
                        notes: vec!["avoid closures inside `@mem.no_heap` functions".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
                self.check_expr_effects(body, false, in_pure, no_heap, fn_name, false);
            }
            _ => {}
        }
    }

    pub(super) fn push_elem_bounds_quantifier(
        var_name: &str,
        eabs: AbsInt,
        span: Span,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        if var_name.contains('.') {
            return;
        }
        let has_lo = eabs.interval.min > i64::MIN as i128 && eabs.interval.min <= i64::MAX as i128;
        let has_hi = eabs.interval.max < i64::MAX as i128 && eabs.interval.max >= i64::MIN as i128;
        if !has_lo && !has_hi {
            return;
        }
        let idx_expr = Expr {
            kind: ExprKind::Index {
                target: Box::new(Expr {
                    kind: ExprKind::Ident(var_name.to_string()),
                    span,
                }),
                index: Box::new(Expr {
                    kind: ExprKind::Ident("__q_elem_i".into()),
                    span,
                }),
            },
            span,
        };
        let lo_cond = if has_lo {
            Some(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(Expr {
                        kind: ExprKind::Int(eabs.interval.min as i64),
                        span,
                    }),
                    right: Box::new(idx_expr.clone()),
                },
                span,
            })
        } else {
            None
        };
        let hi_cond = if has_hi {
            Some(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(idx_expr),
                    right: Box::new(Expr {
                        kind: ExprKind::Int(eabs.interval.max as i64),
                        span,
                    }),
                },
                span,
            })
        } else {
            None
        };
        let body = match (lo_cond, hi_cond) {
            (Some(a), Some(b)) => Expr {
                kind: ExprKind::Binary {
                    op: BinOp::And,
                    left: Box::new(a),
                    right: Box::new(b),
                },
                span,
            },
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return,
        };
        let q = Expr {
            kind: ExprKind::Quantifier {
                is_forall: true,
                var: "__q_elem_i".into(),
                lo: Box::new(Expr { kind: ExprKind::Int(0), span }),
                hi: Box::new(Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(Expr { kind: ExprKind::Ident("len".into()), span }),
                        args: vec![CallArg {
                            name: None,
                            value: Expr {
                                kind: ExprKind::Ident(var_name.to_string()),
                                span,
                            },
                        }],
                    },
                    span,
                }),
                body: Box::new(body),
            },
            span,
        };
        smt_premises.push((q, BTreeMap::new()));
    }

    pub(super) fn new_smt_query(&self) -> SmtQuery {
        SmtQuery::new(Arc::clone(&self.smt_pure_fns))
            .with_type_aliases(Arc::clone(&self.type_aliases))
            .with_pure_fn_overloads(Arc::clone(&self.smt_pure_overloads))
            .with_precomputed_sorts(
                Arc::clone(&self.smt_float_fns),
                Arc::clone(&self.smt_fn_param_sorts),
            )
    }

    pub(super) fn float_scalar_of_ty(&self, ty: &TypeExpr) -> Option<ScalarKind> {
        let base = self.resolve_base_type(ty);
        if let TypeExpr::Named { name, .. } = base {
            if let Some(sk) = ScalarKind::from_name(&name) {
                if sk.is_float() {
                    return Some(sk);
                }
            }
        }
        None
    }

    pub(super) fn assume_type_facts(
        &mut self,
        var_name: &str,
        ty: &TypeExpr,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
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
            if name == "Bool" && args.is_empty() {
                if var_name != "_" {
                    self.cur_bool_vars.insert(var_name.to_string());
                }
                return;
            }
            if name == "List" && args.len() == 1 {
                if let Some(eabs) = self.compute_elem_abs_int(&args[0], env) {
                    env.elem_ints.insert(var_name.to_string(), eabs);
                    Self::push_elem_bounds_quantifier(var_name, eabs, *span, smt_premises);
                }
                return;
            }
            if let Some(sk) = ScalarKind::from_name(name) {
                if sk.is_int() {
                    if var_name != "_" {
                        smt_int_vars.insert(var_name.to_string());
                    }
                    if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                        if sk != ScalarKind::I64 {
                            env.set_int(
                                var_name,
                                AbsInt::top().refine_interval(Interval { min: lo, max: hi }),
                            );
                        }
                    }
                } else if sk.is_float() {
                    if var_name != "_" {
                        env.float_precisions.insert(var_name.to_string(), sk);
                        let fsort = if sk == ScalarKind::F32 {
                            crate::smt::SmtSort::Float32
                        } else {
                            crate::smt::SmtSort::Float64
                        };
                        self.cur_float_sorts.insert(var_name.to_string(), fsort);
                    }
                }
            } else if let Some(alias) = self.type_aliases.get(name).cloned() {
                self.assume_type_facts(var_name, &alias.base, env, smt_int_vars, smt_premises);
                let ty_args: &[TypeExpr] = match ty {
                    TypeExpr::Named { args, .. } => args.as_slice(),
                    _ => &[],
                };
                if let Some(pred) = instantiate_alias_predicate(&alias, ty_args) {
                    env.assume_expr(&pred, Some(var_name));
                    if self.is_float_ty(&alias.base) {
                        env.assume_float_expr(&pred, Some(var_name));
                    }
                    let mut subst = BTreeMap::new();
                    subst.insert("self".into(), var_name.to_string());
                    smt_premises.push((pred, subst));
                }
            } else if let Some(rec) = self.records.get(name).cloned() {
                let mut field_subst = BTreeMap::new();
                field_subst.insert("self".into(), var_name.to_string());
                for field in &rec.fields {
                    let fvar = format!("{}.{}", var_name, field.name);
                    field_subst.insert(field.name.clone(), fvar.clone());
                    self.assume_type_facts(&fvar, &field.ty, env, smt_int_vars, smt_premises);
                    if let Some(fpred) = &field.predicate {
                        let rewritten = substitute_field_idents(fpred, &rec.fields, var_name);
                        env.assume_expr(&rewritten, Some(&fvar));
                        let mut s = field_subst.clone();
                        s.insert("self".into(), fvar.clone());
                        smt_premises.push((fpred.clone(), s));
                    }
                }
                for wc in &rec.where_clauses {
                    let rewritten = substitute_field_idents(wc, &rec.fields, var_name);
                    env.assume_expr(&rewritten, Some(var_name));
                    smt_premises.push((rewritten, BTreeMap::new()));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_block(
        &mut self,
        blk: &Block,
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &mut BTreeMap<String, TypeExpr>,
        mutable_vars: &mut BTreeSet<String>,
        active_mutate: &mut Option<String>,
        saw_return: &mut bool,
    ) -> Option<Expr> {
        let saved_outer_mut = self.cur_outer_mutable_vars.clone();
        self.cur_outer_mutable_vars = mutable_vars.clone();
        let mut block_scope_vars: BTreeMap<String, String> = BTreeMap::new();
        for stmt in &blk.stmts {
            self.cur_outer_mutable_vars = mutable_vars.clone();
            if !self.cur_closure_mutated_vars.is_empty() {
                let cmv = self.cur_closure_mutated_vars.clone();
                self.widen_mutated_targets(&cmv, env, smt_int_vars, smt_premises, var_types);
            }
            match stmt {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    let errors_before_value = self.diagnostics.len();
                    let call_ret_sym = if let ExprKind::Lambda { params, ret_ty, body } = &value.kind {
                        self.check_lambda(
                            params,
                            ret_ty.as_ref(),
                            body,
                            ty.as_ref(),
                            var_types,
                            value.span,
                        );
                        None
                    } else {
                        self.check_expr(
                            value,
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        self.cur_call_ret_syms
                            .get(&(value.span.start, value.span.end))
                            .cloned()
                    };
                    let inferred = self.infer_expr_type_expected(value, ty.as_ref(), var_types);
                    let effective_ty = if let Some(t) = ty {
                        self.check_dyn_type_valid(t, *span);
                        self.check_type_bounds(t, *span);
                        if let TypeExpr::Dyn { interface, .. } = t {
                            if !self.type_implements(&inferred, interface) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0505".into(),
                                    message: format!(
                                        "type `{}` does not implement interface `{}` required by `{}`",
                                        inferred.display_name(),
                                        interface,
                                        t.display_name()
                                    ),
                                    span: *span,
                                    notes: vec![format!("add `impl {} for {} {{ ... }}`", interface, inferred.display_name())],
                                    counterexample: BTreeMap::new(),
                                });
                            } else if !matches!(inferred, TypeExpr::Dyn { .. })
                                && cur_fn.attrs.iter().any(|a| a.name == "mem.no_heap")
                            {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0701".into(),
                                    message: format!(
                                        "`@mem.no_heap` contract violated in `{}`: boxing `{}` into `dyn {}` allocates",
                                        cur_fn.name,
                                        inferred.display_name(),
                                        interface
                                    ),
                                    span: *span,
                                    notes: vec!["use static generic parameter `[T Interface]` on `@mem.no_heap` paths".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else if !self.types_compatible(t, &inferred) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch in binding `{}`: expected `{}`, found `{}`",
                                    name,
                                    t.display_name(),
                                    inferred.display_name()
                                ),
                                span: *span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        self.check_expr_satisfies_type(
                            value,
                            t,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("binding `{}`", name),
                            *span,
                        );
                        t.clone()
                    } else {
                        inferred
                    };

                    if self.diagnostics.len() == errors_before_value && crate::gpu_graph::has_kernel_attr(&cur_fn.attrs) {
                        self.check_kernel_precision(cur_fn, &effective_ty, *span);
                    }

                    if call_ret_sym.is_some() {
                        self.cur_call_ret_syms
                            .remove(&(value.span.start, value.span.end));
                    }

                    // Discard binding `let _ = expr`: never declare `_` (reserved SMT-LIB2 keyword!).
                    // Call postconditions were already instantiated ONCE with a fresh isolated
                    // `__call_ret_*` symbol inside `check_expr(value)` -> `apply_call_postconditions`.
                    if name == "_" {
                        let _ = call_ret_sym;
                        continue;
                    }

                    if let Some(clean_name) = unshadow_semantic_name(name) {
                        self.push_semantic_binding_def(blk.span, clean_name.clone(), *span);
                        if let Some(disp) = semantic_display_type(&effective_ty) {
                            self.semantic_local_types
                                .insert(SemanticIndex::span_key(span.file_id, span.start), disp.clone());
                            block_scope_vars.insert(clean_name, disp);
                        }
                    } else if let Some(disp) = semantic_display_type(&effective_ty) {
                        self.semantic_local_types
                            .insert(SemanticIndex::span_key(span.file_id, span.start), disp);
                    }

                    let was_shadowed = var_types.contains_key(name);
                    let old_var_ty = var_types.get(name).cloned();
                    let target_fscalar = self.float_scalar_of_ty(&effective_ty);
                    // Evaluate RHS abstract facts BEFORE clearing shadowed outer `name` / `name.*`!
                    let pre_abs = env.eval_abs_int(value, None);
                    let pre_float_iv = env.eval_abs_float_with_prec(value, None, target_fscalar);
                    let pre_is_finite = env.eval_is_finite_with_prec(value, None, target_fscalar);
                    let mut val_refs = BTreeSet::new();
                    collect_expr_var_refs(value, &BTreeMap::new(), &mut val_refs);
                    let value_mentions_name = val_refs.contains(name);

                    // Snapshot record-literal / copied-record field facts BEFORE clearing shadowed `name.*`.
                    let pre_reclit_fields: Option<Vec<(String, TypeExpr, AbsInt, Option<(f64, f64)>, bool, Option<ScalarKind>, Option<(String, AbsInt, Vec<(String, String)>)>, Expr)>> =
                        if let ExprKind::RecordLit { name: rname, fields, .. } = &value.kind {
                            let rec_decl = self.records.get(rname).cloned();
                            let mut snap = Vec::with_capacity(fields.len());
                            for (fname, fexpr) in fields {
                                let fty = rec_decl
                                    .as_ref()
                                    .and_then(|r| r.fields.iter().find(|f| f.name == *fname))
                                    .map(|f| f.ty.clone())
                                    .unwrap_or_else(|| self.infer_expr_type(fexpr, var_types));
                                let fsk = self.float_scalar_of_ty(&fty);
                                let fabs = env.eval_abs_int(fexpr, None);
                                let fiv = env.eval_abs_float_with_prec(fexpr, None, fsk);
                                let ffin = env.eval_is_finite_with_prec(fexpr, None, fsk);
                                let fp_info = expr_simple_path(fexpr).map(|fp| {
                                    let src_lk = format!("__len__{}", fp.replace('.', "__"));
                                    let labs = env.get_int(&src_lk);
                                    let prods = env.product_lbs.get(&src_lk).cloned().unwrap_or_default();
                                    (fp, labs, prods)
                                });
                                snap.push((fname.clone(), fty, fabs, fiv, ffin, fsk, fp_info, fexpr.clone()));
                            }
                            Some(snap)
                        } else {
                            None
                        };
                    let pre_ident_rec_fields: Option<(String, Vec<(String, TypeExpr, AbsInt, Option<(f64, f64)>, bool, Option<ScalarKind>)>)> =
                        if let ExprKind::Ident(src) = &value.kind {
                            if let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(&effective_ty) {
                                self.records.get(&rname).map(|rec| {
                                    let fs = rec
                                        .fields
                                        .iter()
                                        .map(|f| {
                                            let src_k = format!("{}.{}", src, f.name);
                                            let fabs = env.get_int(&src_k);
                                            let fiv = env.floats.get(&src_k).copied();
                                            let ffin = env.finite_floats.contains(&src_k);
                                            let fsk = self.float_scalar_of_ty(&f.ty);
                                            (f.name.clone(), f.ty.clone(), fabs, fiv, ffin, fsk)
                                        })
                                        .collect();
                                    (src.clone(), fs)
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let pre_list_filled_n: Option<AbsInt> = match &value.kind {
                        ExprKind::Call { callee, args }
                            if matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "list_filled" || fnm == "bytes_filled")
                                && args.len() == 2 =>
                        {
                            Some(env.eval_abs_int(&args[0].value, None))
                        }
                        _ => None,
                    };

                    // When `let name = ...` shadows an existing binding in scope, wipe ALL old
                    // L0 facts (including dotted record fields `name.*`!) and stale SMT premises!
                    let mut rhs_for_smt = value.clone();
                    let mut allow_smt_bind_eq = true;
                    if was_shadowed {
                        env.remove_var_and_fields(name);
                        self.cur_float_sorts.remove(name);
                        self.cur_bool_vars.remove(name);
                        smt_int_vars.remove(name);
                        let dot_pfx = format!("{}.", name);
                        self.cur_float_sorts.retain(|k, _| !k.starts_with(&dot_pfx));
                        self.cur_bool_vars.retain(|k| !k.starts_with(&dot_pfx));
                        smt_int_vars.retain(|k| !k.starts_with(&dot_pfx));
                        let is_scalar_self_shadow = value_mentions_name
                            && self.expr_smt_encodable(value)
                            && old_var_ty.as_ref().is_some_and(|t| {
                                self.is_int_ty(t) || self.is_float_ty(t) || self.is_bool_ty(t)
                            });
                        if is_scalar_self_shadow {
                            let prev_name = self.fresh_internal_name(&format!("__ssa_{}", name));
                            if let Some(ot) = &old_var_ty {
                                if let Some(fsort) = self.float_sort_of_ty(ot) {
                                    self.cur_float_sorts.insert(prev_name.clone(), fsort);
                                } else if self.is_bool_ty(ot) {
                                    self.cur_bool_vars.insert(prev_name.clone());
                                } else {
                                    smt_int_vars.insert(prev_name.clone());
                                }
                            }
                            rename_ident_in_expr(&mut rhs_for_smt, name, &prev_name);
                            rename_ident_in_premises(smt_premises, name, &prev_name);
                        } else {
                            smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, name));
                            if value_mentions_name {
                                allow_smt_bind_eq = false;
                            }
                        }
                    }

                    var_types.insert(name.clone(), effective_ty.clone());
                    if *is_mut {
                        mutable_vars.insert(name.clone());
                    } else {
                        mutable_vars.remove(name);
                    }
                    self.assume_type_facts(name, &effective_ty, env, smt_int_vars, smt_premises);

                    // Propagate concrete RecordLit fields or copied Ident record fields into `env` & `smt_premises`!
                    if let Some(fields_snap) = pre_reclit_fields {
                        for (fname, fty, fabs, fiv, ffin, fsk, fp_info, fexpr) in fields_snap {
                            let fkey = format!("{}.{}", name, fname);
                            env.set_int(fkey.clone(), fabs);
                            if let Some(fsort) = self.float_sort_of_ty(&fty) {
                                self.cur_float_sorts.insert(fkey.clone(), fsort);
                                if let Some(sk) = fsk {
                                    env.float_precisions.insert(fkey.clone(), sk);
                                }
                                if let Some((lo, hi)) = fiv {
                                    env.set_float(fkey.clone(), lo, hi);
                                }
                                if ffin {
                                    env.finite_floats.insert(fkey.clone());
                                }
                            } else if self.is_bool_ty(&fty) {
                                self.cur_bool_vars.insert(fkey.clone());
                            } else if self.is_int_ty(&fty) {
                                smt_int_vars.insert(fkey.clone());
                            }
                            if let Some((fp, labs, prods)) = fp_info {
                                if !was_shadowed || !fp.starts_with(&format!("{}.", name)) && fp != *name {
                                    env.diffs.insert((fkey.clone(), fp.clone()), 0);
                                    env.diffs.insert((fp.clone(), fkey.clone()), 0);
                                    let dst_lk = format!("__len__{}__{}", name, fname);
                                    let src_lk = format!("__len__{}", fp.replace('.', "__"));
                                    env.set_int(dst_lk.clone(), labs);
                                    env.diffs.insert((dst_lk.clone(), src_lk.clone()), 0);
                                    env.diffs.insert((src_lk.clone(), dst_lk.clone()), 0);
                                    for (a, b) in prods {
                                        env.record_product_lb(dst_lk.clone(), a, b);
                                    }
                                    smt_int_vars.insert(dst_lk.clone());
                                    smt_premises.push((
                                        Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Eq,
                                                left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: fexpr.span }),
                                                right: Box::new(Expr { kind: ExprKind::Ident(src_lk), span: fexpr.span }),
                                            },
                                            span: fexpr.span,
                                        },
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if let ExprKind::List(elems) = &fexpr.kind {
                                let dst_lk = format!("__len__{}__{}", name, fname);
                                let n = elems.len() as i64;
                                env.set_int(dst_lk.clone(), AbsInt::exact(n as i128));
                                smt_int_vars.insert(dst_lk.clone());
                                smt_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: fexpr.span }),
                                            right: Box::new(Expr { kind: ExprKind::Int(n), span: fexpr.span }),
                                        },
                                        span: fexpr.span,
                                    },
                                    BTreeMap::new(),
                                ));
                            }
                            if allow_smt_bind_eq
                                && (self.is_int_ty(&fty) || self.is_float_ty(&fty) || self.is_bool_ty(&fty))
                                && self.expr_smt_encodable(&fexpr)
                            {
                                smt_premises.push((
                                    Self::make_bind_eq(fkey, fexpr.clone(), fexpr.span),
                                    BTreeMap::new(),
                                ));
                            }
                        }
                    } else if let Some((src, fields_snap)) = pre_ident_rec_fields {
                        for (fname, fty, fabs, fiv, ffin, fsk) in fields_snap {
                            let src_k = format!("{}.{}", src, fname);
                            let dst_k = format!("{}.{}", name, fname);
                            env.set_int(dst_k.clone(), fabs);
                            if let Some(fsort) = self.float_sort_of_ty(&fty) {
                                self.cur_float_sorts.insert(dst_k.clone(), fsort);
                                if let Some(sk) = fsk {
                                    env.float_precisions.insert(dst_k.clone(), sk);
                                }
                                if let Some((lo, hi)) = fiv {
                                    env.set_float(dst_k.clone(), lo, hi);
                                }
                                if ffin {
                                    env.finite_floats.insert(dst_k.clone());
                                }
                                if src != *name {
                                    smt_premises.push((
                                        Self::make_bind_eq(
                                            dst_k,
                                            Expr { kind: ExprKind::Ident(src_k), span: *span },
                                            *span,
                                        ),
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if self.is_bool_ty(&fty) {
                                self.cur_bool_vars.insert(dst_k.clone());
                                if src != *name {
                                    smt_premises.push((
                                        Self::make_bind_eq(
                                            dst_k,
                                            Expr { kind: ExprKind::Ident(src_k), span: *span },
                                            *span,
                                        ),
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if self.is_int_ty(&fty) {
                                smt_int_vars.insert(dst_k.clone());
                                if src != *name {
                                    smt_premises.push((
                                        Self::make_bind_eq(
                                            dst_k,
                                            Expr { kind: ExprKind::Ident(src_k), span: *span },
                                            *span,
                                        ),
                                        BTreeMap::new(),
                                    ));
                                }
                            }
                        }
                    }

                    // Preserve newly assumed refined type facts when `pre_abs` returns Top!
                    let existing = env.get_int(name);
                    let refined = AbsInt {
                        interval: existing.interval.intersect(pre_abs.interval),
                        cong: existing.cong.meet(pre_abs.cong),
                        non_zero: existing.non_zero || pre_abs.non_zero,
                    };
                    env.set_int(name.clone(), refined);
                    if self.is_int_ty(&effective_ty)
                        && !expr_mentions_ident(value, name)
                    {
                        let bind_eq = Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Eq,
                                left: Box::new(Expr {
                                    kind: ExprKind::Ident(name.clone()),
                                    span: *span,
                                }),
                                right: Box::new(value.clone()),
                            },
                            span: *span,
                        };
                        env.assume_expr(&bind_eq, None);
                    }
                    if let Some(fsort) = self.float_sort_of_ty(&effective_ty) {
                        self.cur_float_sorts.insert(name.clone(), fsort);
                        if let Some(sk) = target_fscalar {
                            env.float_precisions.insert(name.clone(), sk);
                        }
                        if let Some((lo, hi)) = pre_float_iv {
                            env.set_float(name.clone(), lo, hi);
                        }
                        if pre_is_finite {
                            env.finite_floats.insert(name.clone());
                        }
                        if allow_smt_bind_eq && self.expr_smt_encodable(&rhs_for_smt) {
                            smt_premises.push((
                                Self::make_bind_eq(name.clone(), rhs_for_smt.clone(), *span),
                                BTreeMap::new(),
                            ));
                        }
                    } else if self.is_bool_ty(&effective_ty) {
                        self.cur_bool_vars.insert(name.clone());
                        if allow_smt_bind_eq && self.expr_smt_encodable(&rhs_for_smt) {
                            smt_premises.push((
                                Self::make_bind_eq(name.clone(), rhs_for_smt.clone(), *span),
                                BTreeMap::new(),
                            ));
                        }
                    }
                    // Track symbolic List / Bytes lengths `__len__<name>` for bounds-check elimination!
                    self.track_let_list_length(
                        name,
                        value,
                        &effective_ty,
                        pre_list_filled_n,
                        *span,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                    );
                    // Transfer unified call postcondition return symbol (`__call_ret_*` -> `name`)
                    // instantiated ONCE during `check_expr(value)` -> `apply_call_postconditions`.
                    if let Some(crs) = call_ret_sym {
                        self.transfer_call_ret_sym(&crs, name, env, smt_int_vars, smt_premises);
                    }
                    if self.is_int_type_name(&effective_ty.display_name()) {
                        smt_int_vars.insert(name.clone());
                        if allow_smt_bind_eq && self.expr_smt_encodable(&rhs_for_smt) {
                            let eq = Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr {
                                        kind: ExprKind::Ident(name.clone()),
                                        span: *span,
                                    }),
                                    right: Box::new(rhs_for_smt.clone()),
                                },
                                span: *span,
                            };
                            smt_premises.push((eq, BTreeMap::new()));
                        } else {
                            // Bridge sound L0 domain bounds (e.g. `len(x) >= 0`, `byte_at in [-1, 255]`,
                            // callee `ensures` bounds) into L1 SMT premises.
                            if refined.interval.min > i64::MIN as i128
                                && refined.interval.min <= i64::MAX as i128
                            {
                                let ge = Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Ge,
                                        left: Box::new(Expr {
                                            kind: ExprKind::Ident(name.clone()),
                                            span: *span,
                                        }),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(refined.interval.min as i64),
                                            span: *span,
                                        }),
                                    },
                                    span: *span,
                                };
                                smt_premises.push((ge, BTreeMap::new()));
                            }
                            if refined.interval.max < i64::MAX as i128
                                && refined.interval.max >= i64::MIN as i128
                            {
                                let le = Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Le,
                                        left: Box::new(Expr {
                                            kind: ExprKind::Ident(name.clone()),
                                            span: *span,
                                        }),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(refined.interval.max as i64),
                                            span: *span,
                                        }),
                                    },
                                    span: *span,
                                };
                                smt_premises.push((le, BTreeMap::new()));
                            }
                        }
                        self.record_bitand_mask_bounds(
                            name,
                            &rhs_for_smt,
                            *span,
                            env,
                            smt_premises,
                        );
                    }
                }
                Stmt::Assert { cond, span } => {
                    self.check_expr(
                        cond,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    if self.in_ghost || cur_fn.is_ghost {
                        self.check_predicate_obligation(
                            cond,
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("ghost assertion in `{}`", cur_fn.name),
                            "E0434",
                            "E0434",
                            *span,
                        );
                    }
                    env.assume_expr(cond, None);
                    env.assume_float_expr(cond, None);
                    smt_premises.push((cond.clone(), BTreeMap::new()));
                }
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => {
                    self.check_expr(
                        value,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let assign_call_ret_sym = if matches!(op, AssignOp::Set) {
                        self.cur_call_ret_syms
                            .get(&(value.span.start, value.span.end))
                            .cloned()
                    } else {
                        None
                    };
                    match &target.kind {
                        ExprKind::Ident(vname) => {
                            if !mutable_vars.contains(vname) && var_types.contains_key(vname) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0203".into(),
                                    message: format!(
                                        "cannot assign to immutable binding `{}`",
                                        vname
                                    ),
                                    span: *span,
                                    notes: vec![format!("declare `{}` with `var` (or `inout` parameter) to mutate it", vname)],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            if let Some(expected_ty) = var_types.get(vname).cloned() {
                                let rhs_ty = self.infer_expr_type_expected(
                                    value,
                                    Some(&expected_ty),
                                    var_types,
                                );
                                if !self.types_compatible(&expected_ty, &rhs_ty) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0205".into(),
                                        message: format!(
                                            "type mismatch assigning to `{}`: expected `{}`, found `{}`",
                                            vname,
                                            expected_ty.display_name(),
                                            rhs_ty.display_name()
                                        ),
                                        span: *span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            let new_expr = match assign_op_to_binop(*op) {
                                None => value.clone(),
                                Some(bop) => {
                                    if matches!(bop, BinOp::Div) {
                                        let lhs_is_float = var_types
                                            .get(vname)
                                            .is_some_and(|t| self.is_float_ty(t));
                                        if !lhs_is_float {
                                            let denom = env.eval_abs_int(value, None);
                                            if !denom.non_zero {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0430".into(),
                                                    message: "potential division by zero in `/=`: denominator is not proved NonZero".into(),
                                                    span: *span,
                                                    notes: vec!["guard denominator with `if denom != 0`".into()],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            } else {
                                                self.proved_nonzero_divs.insert(span.start);
                                                if let Some(rule) = self.try_audit_nonzero_div_farkas(value, env) {
                                                    self.record_farkas_audit("`/=` denominator != 0", rule);
                                                }
                                            }
                                        }
                                    }
                                    if matches!(bop, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                                        let lhs_ty = var_types.get(vname);
                                        let lhs_is_float = lhs_ty.is_some_and(|t| self.is_float_ty(t));
                                        if !lhs_is_float {
                                            let target_sk = lhs_ty.and_then(|t| self.scalar_kind_of_ty(t));
                                            if crate::mir::prove_binop_no_overflow(bop, target, value, target_sk, env) {
                                                self.proved_no_overflow.insert(span.start);
                                                if let Some(rule) = self.try_audit_overflow_farkas(
                                                    bop,
                                                    target,
                                                    value,
                                                    target_sk,
                                                    env,
                                                ) {
                                                    self.record_farkas_audit(
                                                        format!("overflow-free compound `{:?}` (nsw)", bop),
                                                        rule,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: bop,
                                            left: Box::new(target.clone()),
                                            right: Box::new(value.clone()),
                                        },
                                        span: *span,
                                    }
                                }
                            };
                            if self.in_ghost && !cur_fn.is_ghost && var_types.contains_key(vname) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0702".into(),
                                    message: format!(
                                        "ghost block cannot mutate runtime variable `{}`",
                                        vname
                                    ),
                                    span: *span,
                                    notes: vec!["ghost blocks are erased at compile time and may only assert/prove facts or bind ghost locals".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            let expected_ty_opt = var_types.get(vname).cloned();
                            if let Some(expected_ty) = expected_ty_opt.as_ref() {
                                self.check_expr_satisfies_type(
                                    &new_expr,
                                    expected_ty,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    &format!("assignment to `{}`", vname),
                                    *span,
                                );
                            }
                            let v_fsk = expected_ty_opt
                                .as_ref()
                                .and_then(|t| self.float_scalar_of_ty(t));
                            let new_abs = env.eval_abs_int(&new_expr, None);
                            let new_float_iv = env.eval_abs_float_with_prec(&new_expr, None, v_fsk);
                            let new_is_finite = env.eval_is_finite_with_prec(&new_expr, None, v_fsk);
                            let old_list_len = env.get_int(&format!("__len__{}", vname));
                            // Snapshot new record-field facts if assigning `p = other` or `p = R { ... }`
                            let assign_rec_fields: Option<Vec<(String, TypeExpr, AbsInt, Option<(f64, f64)>, bool, Option<ScalarKind>, Option<Expr>)>> =
                                expected_ty_opt.as_ref().and_then(|ety| {
                                    let TypeExpr::Named { name: rname, .. } = self.resolve_base_type(ety) else {
                                        return None;
                                    };
                                    let rec = self.records.get(&rname)?;
                                    match &new_expr.kind {
                                        ExprKind::Ident(src) => Some(
                                            rec.fields
                                                .iter()
                                                .map(|f| {
                                                    let src_k = format!("{}.{}", src, f.name);
                                                    let fsk = self.float_scalar_of_ty(&f.ty);
                                                    let fabs = env.get_int(&src_k);
                                                    let fiv = env.floats.get(&src_k).copied();
                                                    let ffin = env.finite_floats.contains(&src_k);
                                                    let rhs = if src != vname {
                                                        Some(Expr { kind: ExprKind::Ident(src_k), span: *span })
                                                    } else {
                                                        None
                                                    };
                                                    (f.name.clone(), f.ty.clone(), fabs, fiv, ffin, fsk, rhs)
                                                })
                                                .collect(),
                                        ),
                                        ExprKind::RecordLit { fields, .. } => Some(
                                            fields
                                                .iter()
                                                .map(|(fname, fexpr)| {
                                                    let fty = rec
                                                        .fields
                                                        .iter()
                                                        .find(|f| f.name == *fname)
                                                        .map(|f| f.ty.clone())
                                                        .unwrap_or_else(|| self.infer_expr_type(fexpr, var_types));
                                                    let fsk = self.float_scalar_of_ty(&fty);
                                                    let fabs = env.eval_abs_int(fexpr, None);
                                                    let fiv = env.eval_abs_float_with_prec(fexpr, None, fsk);
                                                    let ffin = env.eval_is_finite_with_prec(fexpr, None, fsk);
                                                    let mut frefs = BTreeSet::new();
                                                    collect_expr_var_refs(fexpr, &BTreeMap::new(), &mut frefs);
                                                    let rhs = if !frefs.contains(vname) && self.expr_smt_encodable(fexpr) {
                                                        Some(fexpr.clone())
                                                    } else {
                                                        None
                                                    };
                                                    (fname.clone(), fty, fabs, fiv, ffin, fsk, rhs)
                                                })
                                                .collect(),
                                        ),
                                        _ => None,
                                    }
                                });

                            // Snapshot shifted difference bounds for overflow-free `v += c` / `v -= c` BEFORE wiping `vname`!
                            let shifted_diffs: Vec<((String, String), i128)> = {
                                let delta_opt = match op {
                                    AssignOp::AddSet => env.eval_const_int(value, None),
                                    AssignOp::SubSet => env.eval_const_int(value, None).and_then(|c| c.checked_neg()),
                                    _ => None,
                                };
                                let no_ov = self.proved_no_overflow.contains(&span.start);
                                if let (Some(delta), true) = (delta_opt, no_ov) {
                                    let mut out = Vec::new();
                                    for ((a, b), &d) in &env.diffs {
                                        if a == vname && b != vname {
                                            if let Some(nd) = d.checked_add(delta) {
                                                out.push(((vname.clone(), b.clone()), nd));
                                            }
                                        } else if b == vname && a != vname {
                                            if let Some(nd) = d.checked_sub(delta) {
                                                out.push(((a.clone(), vname.clone()), nd));
                                            }
                                        }
                                    }
                                    out
                                } else {
                                    Vec::new()
                                }
                            };

                            // Wipe stale L0 facts for `vname` (and `vname.*`) BEFORE writing post-assignment facts!
                            // Without this, `var x = 1.0; x = y` leaves `x` in `finite_floats` and `floats`!
                            env.remove_var_and_fields(vname);
                            if let Some(sk) = v_fsk {
                                env.float_precisions.insert(vname.clone(), sk);
                            }
                            env.set_int(vname.clone(), new_abs);
                            for (k, d) in shifted_diffs {
                                env.diffs.insert(k, d);
                            }
                            if new_is_finite {
                                env.finite_floats.insert(vname.clone());
                            }
                            if let Some((lo, hi)) = new_float_iv {
                                env.set_float(vname.clone(), lo, hi);
                            }

                            // Update tracked `__len__<vname>` AND `__arr__<vname>` on `xs = push(xs, v)`!
                            if let ExprKind::Call { callee, args } = &new_expr.kind
                                && matches!(&callee.kind, ExprKind::Ident(fnm) if fnm == "push")
                                && args.len() == 2
                                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == vname)
                            {
                                let lk = format!("__len__{}", vname);
                                env.set_int(
                                    lk.clone(),
                                    AbsInt::top().refine_interval(old_list_len.interval.add(Interval::exact(1))),
                                );
                                let prev_l = self.fresh_internal_name(&format!("__ssa_{}", lk));
                                smt_int_vars.insert(lk.clone());
                                smt_int_vars.insert(prev_l.clone());
                                rename_ident_in_premises(smt_premises, &lk, &prev_l);
                                smt_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr { kind: ExprKind::Ident(lk.clone()), span: *span }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Binary {
                                                    op: BinOp::Add,
                                                    left: Box::new(Expr { kind: ExprKind::Ident(prev_l.clone()), span: *span }),
                                                    right: Box::new(Expr { kind: ExprKind::Int(1), span: *span }),
                                                },
                                                span: *span,
                                            }),
                                        },
                                        span: *span,
                                    },
                                    BTreeMap::new(),
                                ));
                                // Soundly advance `__arr__<vname>` via SSA store at index `prev_l`
                                // (or detach it from the old array when element is non-Int / non-SMT)
                                // so `xs = push(xs, v)` NEVER leaves a stale constant array at `xs[prev_l]`!
                                let ak = format!("__arr__{}", vname);
                                let prev_ak = self.fresh_internal_name(&format!("__arr__ssa_{}", vname));
                                rename_ident_in_premises(smt_premises, &ak, &prev_ak);
                                let push_val_ty = self.infer_expr_type(&args[1].value, var_types);
                                if self.is_int_ty(&push_val_ty) && self.expr_smt_encodable(&args[1].value) {
                                    let mut val_ren = args[1].value.clone();
                                    rename_ident_in_expr(&mut val_ren, &lk, &prev_l);
                                    rename_ident_in_expr(&mut val_ren, &ak, &prev_ak);
                                    smt_premises.push((
                                        Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Eq,
                                                left: Box::new(Expr { kind: ExprKind::Ident(ak), span: *span }),
                                                right: Box::new(Expr {
                                                    kind: ExprKind::Call {
                                                        callee: Box::new(Expr { kind: ExprKind::Ident("__smt_store".into()), span: *span }),
                                                        args: vec![
                                                            CallArg { name: None, value: Expr { kind: ExprKind::Ident(prev_ak), span: *span } },
                                                            CallArg { name: None, value: Expr { kind: ExprKind::Ident(prev_l), span: *span } },
                                                            CallArg { name: None, value: val_ren },
                                                        ],
                                                    },
                                                    span: *span,
                                                }),
                                            },
                                            span: *span,
                                        },
                                        BTreeMap::new(),
                                    ));
                                }
                            } else if expected_ty_opt
                                .as_ref()
                                .is_some_and(|t| self.is_int_type_name(&t.display_name()) || self.is_float_ty(t) || self.is_bool_ty(t))
                                && self.expr_smt_encodable(&new_expr)
                            {
                                // Sound SSA renaming in `smt_premises`: preserves `old(x)` & loop inductive relations!
                                let prev_name = self.fresh_internal_name(&format!("__ssa_{}", vname));
                                if let Some(fsort) = expected_ty_opt.as_ref().and_then(|t| self.float_sort_of_ty(t)) {
                                    self.cur_float_sorts.insert(prev_name.clone(), fsort);
                                } else if expected_ty_opt.as_ref().is_some_and(|t| self.is_bool_ty(t)) {
                                    self.cur_bool_vars.insert(prev_name.clone());
                                    self.cur_bool_vars.insert(vname.clone());
                                } else {
                                    smt_int_vars.insert(prev_name.clone());
                                    smt_int_vars.insert(vname.clone());
                                }
                                let mut rhs_renamed = new_expr.clone();
                                rename_ident_in_expr(&mut rhs_renamed, vname, &prev_name);
                                rename_ident_in_premises(smt_premises, vname, &prev_name);
                                smt_premises.push((
                                    Self::make_bind_eq(vname.clone(), rhs_renamed.clone(), *span),
                                    BTreeMap::new(),
                                ));
                                self.record_bitand_mask_bounds(
                                    vname,
                                    &rhs_renamed,
                                    *span,
                                    env,
                                    smt_premises,
                                );
                                if let Some(crs) = assign_call_ret_sym {
                                    self.transfer_call_ret_sym(
                                        &crs,
                                        vname,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                    );
                                }
                            } else if let Some(crs) = assign_call_ret_sym {
                                let is_scalar_target = expected_ty_opt.as_ref().is_some_and(|t| {
                                    self.is_int_type_name(&t.display_name())
                                        || self.is_float_ty(t)
                                        || self.is_bool_ty(t)
                                });
                                if is_scalar_target {
                                    let prev_name =
                                        self.fresh_internal_name(&format!("__ssa_{}", vname));
                                    if let Some(fsort) = expected_ty_opt
                                        .as_ref()
                                        .and_then(|t| self.float_sort_of_ty(t))
                                    {
                                        self.cur_float_sorts.insert(prev_name.clone(), fsort);
                                    } else if expected_ty_opt
                                        .as_ref()
                                        .is_some_and(|t| self.is_bool_ty(t))
                                    {
                                        self.cur_bool_vars.insert(prev_name.clone());
                                        self.cur_bool_vars.insert(vname.clone());
                                    } else {
                                        smt_int_vars.insert(prev_name.clone());
                                        smt_int_vars.insert(vname.clone());
                                    }
                                    rename_ident_in_premises(smt_premises, vname, &prev_name);
                                } else {
                                    smt_premises
                                        .retain(|(p, s)| !premise_mentions_target(p, s, vname));
                                }
                                self.transfer_call_ret_sym(
                                    &crs,
                                    vname,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                );
                            } else {
                                // Fallback (including record/list assignment): drop ALL stale premises
                                // mentioning `vname`, `vname.*`, `__len__<vname>*`, `__arr__<vname>*`,
                                // then re-populate any new record fields!
                                smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, vname));
                                if let Some(rec_fields) = assign_rec_fields {
                                    for (fname, fty, fabs, fiv, ffin, fsk, rhs_opt) in rec_fields {
                                        let dst_k = format!("{}.{}", vname, fname);
                                        env.set_int(dst_k.clone(), fabs);
                                        if let Some(sk) = fsk {
                                            env.float_precisions.insert(dst_k.clone(), sk);
                                        }
                                        if ffin {
                                            env.finite_floats.insert(dst_k.clone());
                                        }
                                        if let Some((lo, hi)) = fiv {
                                            env.set_float(dst_k.clone(), lo, hi);
                                        }
                                        if let Some(rhs_e) = rhs_opt {
                                            if self.is_int_ty(&fty) || self.is_float_ty(&fty) || self.is_bool_ty(&fty) {
                                                smt_premises.push((
                                                    Self::make_bind_eq(dst_k, rhs_e, *span),
                                                    BTreeMap::new(),
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ExprKind::Field {
                            target: obj,
                            field,
                        } => {
                            if let ExprKind::Ident(var) = &obj.kind {
                                if !mutable_vars.contains(var) && var_types.contains_key(var) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0203".into(),
                                        message: format!(
                                            "cannot mutate field `{}.{}` on immutable binding `{}`",
                                            var, field, var
                                        ),
                                        span: *span,
                                        notes: vec![format!("declare `{}` with `var` or `inout`", var)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                                let is_inside_mutate = active_mutate.as_deref() == Some(var.as_str());
                                if let Some(ty) = var_types.get(var).cloned() {
                                    let rec_name = type_head_name(&self.resolve_base_type(&ty));
                                    if let Some(rec) = self.records.get(&rec_name).cloned() {
                                        let has_cross_inv = !rec.where_clauses.is_empty()
                                            || rec.fields.iter().any(|f| {
                                                f.predicate.is_some()
                                                    || self
                                                        .type_aliases
                                                        .get(&f.ty.display_name())
                                                        .is_some_and(|a| a.predicate.is_some())
                                            });
                                        if has_cross_inv && !is_inside_mutate {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0420".into(),
                                                message: format!(
                                                    "direct field mutation `{}.{}` on invariant record `{}` must be wrapped in `mutate {} {{ ... }}`",
                                                    var, field, rec_name, var
                                                ),
                                                span: *span,
                                                notes: vec![
                                                    "mutating one field directly could expose an intermediate invalid invariant state".into(),
                                                ],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                        let fkey = format!("{}.{}", var, field);
                                        let new_val_expr = match assign_op_to_binop(*op) {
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
                                        let field_decl = rec.fields.iter().find(|f| f.name == *field);
                                        if let Some(bop) = assign_op_to_binop(*op) {
                                            if matches!(bop, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                                                let f_is_float = field_decl.is_some_and(|f| self.is_float_ty(&f.ty));
                                                if !f_is_float {
                                                    let target_sk = field_decl.and_then(|f| self.scalar_kind_of_ty(&f.ty));
                                                    if crate::mir::prove_binop_no_overflow(bop, target, value, target_sk, env) {
                                                        self.proved_no_overflow.insert(span.start);
                                                        if let Some(rule) = self.try_audit_overflow_farkas(
                                                            bop,
                                                            target,
                                                            value,
                                                            target_sk,
                                                            env,
                                                        ) {
                                                            self.record_farkas_audit(
                                                                format!("overflow-free field `{:?}` (nsw)", bop),
                                                                rule,
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let f_sk = field_decl.and_then(|f| self.float_scalar_of_ty(&f.ty));
                                        let dst_lk = format!("__len__{}__{}", var, field);
                                        let old_field_len = env.get_int(&dst_lk);
                                        let new_abs = env.eval_abs_int(&new_val_expr, None);
                                        let new_float_iv = env.eval_abs_float_with_prec(&new_val_expr, None, f_sk);
                                        let new_is_finite = env.eval_is_finite_with_prec(&new_val_expr, None, f_sk);
                                        let new_list_lit_len: Option<i64> = match &new_val_expr.kind {
                                            ExprKind::List(elems) => Some(elems.len() as i64),
                                            _ => None,
                                        };
                                        // Detect list-length-preserving/transforming field updates BEFORE wiping L0 facts:
                                        enum FieldListLenOp {
                                            None,
                                            PushSame,
                                            PopSame,
                                            Filled(Expr),
                                            CopyFrom(String, AbsInt),
                                        }
                                        let field_list_op = if op == &AssignOp::Set
                                            && field_decl.is_some_and(|f| {
                                                matches!(
                                                    self.resolve_base_type(&f.ty),
                                                    TypeExpr::Named { ref name, .. }
                                                        if name == "List" || name == "Text" || name == "Bytes"
                                                )
                                            }) {
                                            match &new_val_expr.kind {
                                                ExprKind::Call { callee, args } => {
                                                    if let ExprKind::Ident(cn) = &callee.kind {
                                                        if cn == "push"
                                                            && args.len() == 2
                                                            && expr_simple_path(&args[0].value).as_deref() == Some(fkey.as_str())
                                                        {
                                                            FieldListLenOp::PushSame
                                                        } else if cn == "list_pop_shrink"
                                                            && args.len() == 1
                                                            && expr_simple_path(&args[0].value).as_deref() == Some(fkey.as_str())
                                                        {
                                                            FieldListLenOp::PopSame
                                                        } else if cn == "list_filled" && args.len() == 2 {
                                                            FieldListLenOp::Filled(args[0].value.clone())
                                                        } else if let Some(ref crs) = assign_call_ret_sym {
                                                            let src_lk = format!("__len__{}", crs);
                                                            let src_abs = env.get_int(&src_lk);
                                                            FieldListLenOp::CopyFrom(src_lk, src_abs)
                                                        } else {
                                                            FieldListLenOp::None
                                                        }
                                                    } else {
                                                        FieldListLenOp::None
                                                    }
                                                }
                                                _ => {
                                                    if let Some(sp_src) = expr_simple_path(&new_val_expr) {
                                                        if sp_src != fkey {
                                                            let src_lk = format!("__len__{}", sp_src.replace('.', "__"));
                                                            let src_abs = env.get_int(&src_lk);
                                                            FieldListLenOp::CopyFrom(src_lk, src_abs)
                                                        } else {
                                                            FieldListLenOp::None
                                                        }
                                                    } else {
                                                        FieldListLenOp::None
                                                    }
                                                }
                                            }
                                        } else {
                                            FieldListLenOp::None
                                        };
                                        // Wipe stale L0 facts for `fkey` (`p.v`, `__len__p__v`, `__arr__p__v`) BEFORE storing post-assignment facts!
                                        env.remove_var_and_fields(&fkey);
                                        if let Some(sk) = f_sk {
                                            env.float_precisions.insert(fkey.clone(), sk);
                                        }
                                        env.set_int(fkey.clone(), new_abs);
                                        if new_is_finite {
                                            env.finite_floats.insert(fkey.clone());
                                        }
                                        if let Some((lo, hi)) = new_float_iv {
                                            env.set_float(fkey.clone(), lo, hi);
                                        }
                                        let is_scalar_field = field_decl.is_some_and(|f| {
                                            self.is_int_ty(&f.ty) || self.is_float_ty(&f.ty) || self.is_bool_ty(&f.ty)
                                        });
                                        if is_scalar_field && self.expr_smt_encodable(&new_val_expr) {
                                            let prev_fkey = self.fresh_internal_name(&format!("__ssa_{}_{}", var, field));
                                            if let Some(fsort) = field_decl.and_then(|f| self.float_sort_of_ty(&f.ty)) {
                                                self.cur_float_sorts.insert(prev_fkey.clone(), fsort);
                                                self.cur_float_sorts.insert(fkey.clone(), fsort);
                                            } else if field_decl.is_some_and(|f| self.is_bool_ty(&f.ty)) {
                                                self.cur_bool_vars.insert(prev_fkey.clone());
                                                self.cur_bool_vars.insert(fkey.clone());
                                            } else {
                                                smt_int_vars.insert(prev_fkey.clone());
                                                smt_int_vars.insert(fkey.clone());
                                            }
                                            let mut rhs_renamed = new_val_expr.clone();
                                            rename_ident_in_expr(&mut rhs_renamed, &fkey, &prev_fkey);
                                            rename_ident_in_premises(smt_premises, &fkey, &prev_fkey);
                                            smt_premises.push((
                                                Self::make_bind_eq(fkey, rhs_renamed, *span),
                                                BTreeMap::new(),
                                            ));
                                        } else {
                                            match field_list_op {
                                                FieldListLenOp::PushSame => {
                                                    let prev_lk = self.fresh_internal_name(&format!("__ssa_len_{}_{}", var, field));
                                                    let new_len_abs = AbsInt::top().refine_interval(
                                                        old_field_len.interval.add(Interval { min: 1, max: 1 }),
                                                    );
                                                    env.set_int(dst_lk.clone(), new_len_abs);
                                                    smt_int_vars.insert(prev_lk.clone());
                                                    smt_int_vars.insert(dst_lk.clone());
                                                    rename_ident_in_premises(smt_premises, &dst_lk, &prev_lk);
                                                    // Also drop stale array element premises for `fkey` without losing `prev_lk`!
                                                    let arr_key = format!("__arr__{}", fkey.replace('.', "__"));
                                                    smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, &arr_key));
                                                    smt_premises.push((
                                                        Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Eq,
                                                                left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: *span }),
                                                                right: Box::new(Expr {
                                                                    kind: ExprKind::Binary {
                                                                        op: BinOp::Add,
                                                                        left: Box::new(Expr { kind: ExprKind::Ident(prev_lk), span: *span }),
                                                                        right: Box::new(Expr { kind: ExprKind::Int(1), span: *span }),
                                                                    },
                                                                    span: *span,
                                                                }),
                                                            },
                                                            span: *span,
                                                        },
                                                        BTreeMap::new(),
                                                    ));
                                                }
                                                FieldListLenOp::PopSame => {
                                                    let prev_lk = self.fresh_internal_name(&format!("__ssa_len_{}_{}", var, field));
                                                    let popped_min = (old_field_len.interval.min - 1).max(0);
                                                    let popped_max = (old_field_len.interval.max - 1).max(0);
                                                    env.set_int(
                                                        dst_lk.clone(),
                                                        AbsInt::top().refine_interval(Interval { min: popped_min, max: popped_max }),
                                                    );
                                                    smt_int_vars.insert(prev_lk.clone());
                                                    smt_int_vars.insert(dst_lk.clone());
                                                    rename_ident_in_premises(smt_premises, &dst_lk, &prev_lk);
                                                    let arr_key = format!("__arr__{}", fkey.replace('.', "__"));
                                                    smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, &arr_key));
                                                    let ite_expr = Expr {
                                                        kind: ExprKind::If {
                                                            cond: Box::new(Expr {
                                                                kind: ExprKind::Binary {
                                                                    op: BinOp::Gt,
                                                                    left: Box::new(Expr { kind: ExprKind::Ident(prev_lk.clone()), span: *span }),
                                                                    right: Box::new(Expr { kind: ExprKind::Int(0), span: *span }),
                                                                },
                                                                span: *span,
                                                            }),
                                                            then_block: Block {
                                                                stmts: vec![],
                                                                tail: Some(Box::new(Expr {
                                                                    kind: ExprKind::Binary {
                                                                        op: BinOp::Sub,
                                                                        left: Box::new(Expr { kind: ExprKind::Ident(prev_lk), span: *span }),
                                                                        right: Box::new(Expr { kind: ExprKind::Int(1), span: *span }),
                                                                    },
                                                                    span: *span,
                                                                })),
                                                                span: *span,
                                                            },
                                                            else_branch: Some(Box::new(Expr { kind: ExprKind::Int(0), span: *span })),
                                                        },
                                                        span: *span,
                                                    };
                                                    smt_premises.push((
                                                        Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Eq,
                                                                left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: *span }),
                                                                right: Box::new(ite_expr),
                                                            },
                                                            span: *span,
                                                        },
                                                        BTreeMap::new(),
                                                    ));
                                                }
                                                FieldListLenOp::Filled(n_expr) => {
                                                    smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, &fkey));
                                                    let n_abs = env.eval_abs_int(&n_expr, None);
                                                    let fl_min = n_abs.interval.min.max(0);
                                                    let fl_max = n_abs.interval.max.max(0);
                                                    env.set_int(
                                                        dst_lk.clone(),
                                                        AbsInt::top().refine_interval(Interval { min: fl_min, max: fl_max }),
                                                    );
                                                    if self.expr_smt_encodable(&n_expr) {
                                                        smt_int_vars.insert(dst_lk.clone());
                                                        let rhs_len = if n_abs.interval.min >= 0 {
                                                            n_expr
                                                        } else {
                                                            Expr {
                                                                kind: ExprKind::If {
                                                                    cond: Box::new(Expr {
                                                                        kind: ExprKind::Binary {
                                                                            op: BinOp::Ge,
                                                                            left: Box::new(n_expr.clone()),
                                                                            right: Box::new(Expr { kind: ExprKind::Int(0), span: *span }),
                                                                        },
                                                                        span: *span,
                                                                    }),
                                                                    then_block: Block {
                                                                        stmts: vec![],
                                                                        tail: Some(Box::new(n_expr)),
                                                                        span: *span,
                                                                    },
                                                                    else_branch: Some(Box::new(Expr { kind: ExprKind::Int(0), span: *span })),
                                                                },
                                                                span: *span,
                                                            }
                                                        };
                                                        smt_premises.push((
                                                            Expr {
                                                                kind: ExprKind::Binary {
                                                                    op: BinOp::Eq,
                                                                    left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: *span }),
                                                                    right: Box::new(rhs_len),
                                                                },
                                                                span: *span,
                                                            },
                                                            BTreeMap::new(),
                                                        ));
                                                    }
                                                }
                                                FieldListLenOp::CopyFrom(src_lk, src_abs) => {
                                                    smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, &fkey));
                                                    env.set_int(dst_lk.clone(), src_abs);
                                                    smt_int_vars.insert(dst_lk.clone());
                                                    smt_int_vars.insert(src_lk.clone());
                                                    smt_premises.push((
                                                        Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Eq,
                                                                left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: *span }),
                                                                right: Box::new(Expr { kind: ExprKind::Ident(src_lk), span: *span }),
                                                            },
                                                            span: *span,
                                                        },
                                                        BTreeMap::new(),
                                                    ));
                                                }
                                                FieldListLenOp::None => {
                                                    smt_premises.retain(|(p, s)| !premise_mentions_target(p, s, &fkey));
                                                    if let Some(n) = new_list_lit_len {
                                                        env.set_int(dst_lk.clone(), AbsInt::exact(n as i128));
                                                        smt_int_vars.insert(dst_lk.clone());
                                                        smt_premises.push((
                                                            Expr {
                                                                kind: ExprKind::Binary {
                                                                    op: BinOp::Eq,
                                                                    left: Box::new(Expr { kind: ExprKind::Ident(dst_lk), span: *span }),
                                                                    right: Box::new(Expr { kind: ExprKind::Int(n), span: *span }),
                                                                },
                                                                span: *span,
                                                            },
                                                            BTreeMap::new(),
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ExprKind::Index {
                            target: list_expr,
                            index,
                        } => {
                            self.check_expr(
                                index,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                saw_return,
                            );
                            let root_var = match &list_expr.kind {
                                ExprKind::Ident(v) => Some(v.as_str()),
                                ExprKind::Field { target: obj, .. } => match &obj.kind {
                                    ExprKind::Ident(v) => Some(v.as_str()),
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some(v) = root_var {
                                if !mutable_vars.contains(v) && var_types.contains_key(v) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0203".into(),
                                        message: format!(
                                            "cannot assign to index of immutable binding `{}`",
                                            v
                                        ),
                                        span: *span,
                                        notes: vec![format!("declare `{}` with `var` or `inout`", v)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            let list_ty = self.resolve_base_type(&self.infer_expr_type(list_expr, var_types));
                            if let TypeExpr::Named { name: ln, args: la, .. } = list_ty {
                                if (ln == "List" || ln == "Bytes")
                                    && expr_simple_path(list_expr).is_some()
                                {
                                    let lpath = expr_simple_path(list_expr).unwrap();
                                    let idx_proved_in_bounds = if let Some(tier) = self
                                        .try_prove_list_index_in_bounds(
                                            list_expr,
                                            index,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                        )
                                    {
                                        self.proved_safe_indices.insert(target.span.start);
                                        if let Some(rule) = self.try_audit_list_bounds_farkas(&lpath, index, env) {
                                            self.record_farkas_audit(
                                                format!("in-bounds index write `{}[...]`", lpath),
                                                rule,
                                            );
                                        }
                                        self.proofs.push(ProofRecord {
                                            obligation: format!(
                                                "in-bounds index write `{}[...]`",
                                                lpath
                                            ),
                                            tier,
                                            span: target.span,
                                        });
                                        true
                                    } else {
                                        false
                                    };
                                    // Always advance/invalidate `__arr__<lpath_flat>` on ANY index write
                                    // (`xs[i] = v`, `xs[i] += v`, `p.xs[i] = v`, or non-SMT values) so
                                    // stale pre-write constant arrays can NEVER survive!
                                    let lpath_flat = lpath.replace('.', "__");
                                    let ak = format!("__arr__{}", lpath_flat);
                                    let lk = format!("__len__{}", lpath_flat);
                                    let prev_ak = self.fresh_internal_name(&format!("__arr__ssa_{}", lpath_flat));
                                    rename_ident_in_premises(smt_premises, &ak, &prev_ak);
                                    let store_val_ty = self.infer_expr_type(value, var_types);
                                    if matches!(op, AssignOp::DivSet) && self.is_int_ty(&store_val_ty) {
                                        let denom = env.eval_abs_int(value, None);
                                        if !denom.non_zero {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0430".into(),
                                                message: "potential division by zero in `/=`: denominator is not proved NonZero".into(),
                                                span: *span,
                                                notes: vec!["guard denominator with `if denom != 0`".into()],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    }
                                    let eff_val = match assign_op_to_binop(*op) {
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
                                    if ln == "List"
                                        && self.is_int_ty(&store_val_ty)
                                        && self.expr_smt_encodable(index)
                                        && self.expr_smt_encodable(&eff_val)
                                    {
                                        let mut idx_ren = index.clone();
                                        let mut val_ren = eff_val;
                                        let idx_ok = rename_ident_in_expr_checked(&mut idx_ren, &ak, &prev_ak);
                                        let val_ok = rename_ident_in_expr_checked(&mut val_ren, &ak, &prev_ak);
                                        if idx_ok && val_ok {
                                            let store_expr = Expr {
                                                kind: ExprKind::Call {
                                                    callee: Box::new(Expr { kind: ExprKind::Ident("__smt_store".into()), span: *span }),
                                                    args: vec![
                                                        CallArg { name: None, value: Expr { kind: ExprKind::Ident(prev_ak.clone()), span: *span } },
                                                        CallArg { name: None, value: (*idx_ren).clone() },
                                                        CallArg { name: None, value: val_ren },
                                                    ],
                                                },
                                                span: *span,
                                            };
                                            // Only emit unconditional `(store prev_ak idx val)` when bounds
                                            // are statically proved; otherwise model runtime OOB no-op
                                            // `(ite (and (>= idx 0) (< idx __len__xs)) (store ...) prev_ak)`.
                                            let next_arr_expr = if idx_proved_in_bounds {
                                                store_expr
                                            } else {
                                                let in_bounds_cond = Expr {
                                                    kind: ExprKind::Binary {
                                                        op: BinOp::And,
                                                        left: Box::new(Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Ge,
                                                                left: Box::new((*idx_ren).clone()),
                                                                right: Box::new(Expr { kind: ExprKind::Int(0), span: *span }),
                                                            },
                                                            span: *span,
                                                        }),
                                                        right: Box::new(Expr {
                                                            kind: ExprKind::Binary {
                                                                op: BinOp::Lt,
                                                                left: Box::new(*idx_ren),
                                                                right: Box::new(Expr { kind: ExprKind::Ident(lk), span: *span }),
                                                            },
                                                            span: *span,
                                                        }),
                                                    },
                                                    span: *span,
                                                };
                                                Expr {
                                                    kind: ExprKind::If {
                                                        cond: Box::new(in_bounds_cond),
                                                        then_block: Block {
                                                            stmts: Vec::new(),
                                                            tail: Some(Box::new(store_expr)),
                                                            span: *span,
                                                        },
                                                        else_branch: Some(Box::new(Expr {
                                                            kind: ExprKind::Ident(prev_ak),
                                                            span: *span,
                                                        })),
                                                    },
                                                    span: *span,
                                                }
                                            };
                                            smt_premises.push((
                                                Expr {
                                                    kind: ExprKind::Binary {
                                                        op: BinOp::Eq,
                                                        left: Box::new(Expr { kind: ExprKind::Ident(ak), span: *span }),
                                                        right: Box::new(next_arr_expr),
                                                    },
                                                    span: *span,
                                                },
                                                BTreeMap::new(),
                                            ));
                                        }
                                    }
                                }
                                if ln == "List" && la.len() == 1 {
                                    let rhs_ty = self.infer_expr_type(value, var_types);
                                    if let TypeExpr::Dyn { interface, .. } = &la[0] {
                                        if !self.type_implements(&rhs_ty, interface) {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0505".into(),
                                                message: format!(
                                                    "cannot assign `{}` into `List[dyn {}]`: `{}` does not implement `{}`",
                                                    rhs_ty.display_name(),
                                                    interface,
                                                    rhs_ty.display_name(),
                                                    interface
                                                ),
                                                span: *span,
                                                notes: vec![],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    } else if !self.types_compatible(&la[0], &rhs_ty) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0205".into(),
                                            message: format!(
                                                "type mismatch assigning to list element: expected `{}`, found `{}`",
                                                la[0].display_name(),
                                                rhs_ty.display_name()
                                            ),
                                            span: *span,
                                            notes: vec![],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Stmt::Mutate { target, body, span } => {
                    let pre_mutate_premises = smt_premises.clone();
                    let prev = active_mutate.replace(target.clone());
                    let _ = self.check_block(
                        body,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    *active_mutate = prev;

                    if let Some(ty) = var_types.get(target).cloned() {
                        let rec_name = type_head_name(&self.resolve_base_type(&ty));
                        if let Some(rec) = self.records.get(&rec_name).cloned() {
                            self.verify_record_invariants_after_mutate(
                                target,
                                &rec,
                                body,
                                env,
                                smt_int_vars,
                                &pre_mutate_premises,
                                smt_premises,
                                *span,
                            );
                        }
                    }
                }
                Stmt::Phase { target, body, span } => {
                    if !var_types.contains_key(target) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0201".into(),
                            message: format!(
                                "undefined store variable `{}` in `phase({})` block in `{}`",
                                target, target, cur_fn.name
                            ),
                            span: *span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    let _ = self.check_block(
                        body,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                }
                Stmt::While {
                    cond,
                    invariants,
                    decreases,
                    body,
                    ..
                } => {
                    // 1. Base Case: BEFORE widening loop-mutated variables, prove every `invariant` holds on loop entry!
                    for inv in invariants {
                        self.check_predicate_obligation(
                            inv,
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("while invariant (base case) in `{}`", cur_fn.name),
                            "E0431",
                            "E0431",
                            inv.span,
                        );
                    }

                    // 1b. Sound Canonical Counting Loop Auto-Invariant Synthesis (`0 <= i && i <= bound`):
                    // Automatically infers sound invariants for canonical loops like `var i = 0; while i < n { ...; i += 1 }`
                    // BEFORE widening mutated variables, so `@verify.checkfree` and bounds-check elision work effortlessly!
                    let mut cond_muts = BTreeSet::new();
                    self.collect_mutated_targets_in_expr(cond, var_types, &mut cond_muts);
                    let mut mutated = cond_muts.clone();
                    self.collect_mutated_targets_in_block(body, var_types, &mut mutated);
                    let auto_invariants = if cond_muts.is_empty() {
                        self.synthesize_canonical_loop_invariants(cond, body, &mutated, env)
                    } else {
                        Vec::new()
                    };

                    // 2. Soundly widen variables mutated inside cond & body BEFORE checking cond & body!
                    // Check `cond` in a cloned environment so any side effect in `cond` cannot
                    // re-establish a stale constant in post-loop `env` when `body` also mutates it!
                    self.widen_mutated_targets(&mutated, env, smt_int_vars, smt_premises, var_types);
                    let mut body_env = env.clone();
                    let mut body_vars = smt_int_vars.clone();
                    let mut body_premises = smt_premises.clone();
                    let mut body_types = var_types.clone();
                    let mut body_mut = mutable_vars.clone();
                    self.check_expr(
                        cond,
                        cur_fn,
                        &mut body_env,
                        &mut body_vars,
                        &mut body_premises,
                        &body_types,
                        &body_mut,
                        active_mutate,
                        saw_return,
                    );

                    // 3. Inductive Hypothesis: inside body, assume `invariants`, sound `auto_invariants`, AND `cond`.
                    body_env.assume_expr(cond, None);
                    if self.expr_smt_encodable(cond) {
                        body_premises.push((cond.clone(), BTreeMap::new()));
                    }
                    for inv in invariants.iter().chain(auto_invariants.iter()) {
                        body_env.assume_expr(inv, None);
                        body_env.assume_float_expr(inv, None);
                        body_premises.push((inv.clone(), BTreeMap::new()));
                    }

                    // 4. Termination (`decreases`): prove `measure >= 0` at body entry and snapshot `__dec_entry`.
                    let dec_entry_name = if let Some(dec) = decreases {
                        let ge0 = Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Ge,
                                left: Box::new(dec.clone()),
                                right: Box::new(Expr { kind: ExprKind::Int(0), span: dec.span }),
                            },
                            span: dec.span,
                        };
                        self.check_predicate_obligation(
                            &ge0,
                            None,
                            &body_env,
                            &body_vars,
                            &body_premises,
                            &format!("while `decreases` measure >= 0 in `{}`", cur_fn.name),
                            "E0433",
                            "E0433",
                            dec.span,
                        );
                        let dname = self.fresh_internal_name("__dec_entry");
                        body_vars.insert(dname.clone());
                        body_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(Expr { kind: ExprKind::Ident(dname.clone()), span: dec.span }),
                                    right: Box::new(dec.clone()),
                                },
                                span: dec.span,
                            },
                            BTreeMap::new(),
                        ));
                        Some(dname)
                    } else {
                        None
                    };

                    let mut body_saw_return = false;
                    if let Some(btail) = self.check_block(
                        body,
                        cur_fn,
                        &mut body_env,
                        &mut body_vars,
                        &mut body_premises,
                        &mut body_types,
                        &mut body_mut,
                        active_mutate,
                        &mut body_saw_return,
                    ) {
                        self.check_unused_must_use_expr(&btail, &cur_fn.name, &body_types, btail.span);
                    }

                    // 5. Inductive Step & Termination Decrease at end of loop body!
                    if !block_always_diverges(body) {
                        for inv in invariants {
                            self.check_predicate_obligation(
                                inv,
                                None,
                                &body_env,
                                &body_vars,
                                &body_premises,
                                &format!("while invariant (inductive step) in `{}`", cur_fn.name),
                                "E0432",
                                "E0432",
                                inv.span,
                            );
                        }
                        if let (Some(dec), Some(dname)) = (decreases, dec_entry_name) {
                            let strictly_dec = Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::And,
                                    left: Box::new(Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Ge,
                                            left: Box::new(dec.clone()),
                                            right: Box::new(Expr { kind: ExprKind::Int(0), span: dec.span }),
                                        },
                                        span: dec.span,
                                    }),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Lt,
                                            left: Box::new(dec.clone()),
                                            right: Box::new(Expr { kind: ExprKind::Ident(dname), span: dec.span }),
                                        },
                                        span: dec.span,
                                    }),
                                },
                                span: dec.span,
                            };
                            self.check_predicate_obligation(
                                &strictly_dec,
                                None,
                                &body_env,
                                &body_vars,
                                &body_premises,
                                &format!("while `decreases` strictly decreases in `{}`", cur_fn.name),
                                "E0433",
                                "E0433",
                                dec.span,
                            );
                        }
                    }

                    // 6. Post-Loop Exit Propagation: assume all proved `invariants` & `auto_invariants`, plus `!cond` if no `break`!
                    for inv in invariants.iter().chain(auto_invariants.iter()) {
                        env.assume_expr(inv, None);
                        env.assume_float_expr(inv, None);
                        smt_premises.push((inv.clone(), BTreeMap::new()));
                    }
                    if (!invariants.is_empty() || !auto_invariants.is_empty()) && !block_contains_break(body) {
                        let neg_cond = Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: Box::new(cond.clone()),
                            },
                            span: cond.span,
                        };
                        env.assume_expr(&neg_cond, None);
                        smt_premises.push((neg_cond, BTreeMap::new()));
                    }
                }
                Stmt::Expr { expr, is_discard, span } => {
                    self.check_expr(
                        expr,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    if !*is_discard {
                        self.check_unused_must_use_expr(expr, &cur_fn.name, var_types, *span);
                    }
                    // Flow-sensitive continuation narrowing: if `if cond { ... return/break/continue }`
                    // has no `else`, then execution reaching the next statement guarantees `!cond`!
                    if let ExprKind::If {
                        cond,
                        then_block,
                        else_branch: None,
                    } = &expr.kind
                    {
                        if block_always_diverges(then_block) {
                            let neg = Expr {
                                kind: ExprKind::Unary {
                                    op: UnOp::Not,
                                    expr: cond.clone(),
                                },
                                span: cond.span,
                            };
                            env.assume_expr(&neg, None);
                            smt_premises.push((neg, BTreeMap::new()));
                        }
                    }
                }
                Stmt::Return { value, span } => {
                    *saw_return = true;
                    if let Some(e) = value {
                        if let ExprKind::Lambda { params, ret_ty, body } = &e.kind {
                            self.check_lambda(
                                params,
                                ret_ty.as_ref(),
                                body,
                                cur_fn.ret_ty.as_ref(),
                                var_types,
                                e.span,
                            );
                        } else {
                            self.check_expr(
                                e,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                saw_return,
                            );
                        }
                        if let Some(ret_ty) = &cur_fn.ret_ty {
                            let actual_ty = self.infer_expr_type_expected(e, Some(ret_ty), var_types);
                            if !self.types_compatible(ret_ty, &actual_ty) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "return type mismatch in `{}`: expected `{}`, found `{}`",
                                        cur_fn.name,
                                        ret_ty.display_name(),
                                        actual_ty.display_name()
                                    ),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            self.check_expr_satisfies_type(
                                e,
                                ret_ty,
                                env,
                                smt_int_vars,
                                smt_premises,
                                &format!("return value of `{}`", cur_fn.name),
                                e.span,
                            );
                        }
                        for ens in &cur_fn.ensures {
                            self.check_ensures(cur_fn, ens, Some(e), env, smt_int_vars, smt_premises, var_types);
                        }
                    }
                }
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    self.check_expr(
                        value,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let inferred = self.infer_expr_type(value, var_types);
                    let effective_ty = if let Some(t) = ty {
                        self.check_dyn_type_valid(t, *span);
                        self.check_type_bounds(t, *span);
                        if !self.types_compatible(t, &inferred) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch in tuple binding: expected `{}`, found `{}`",
                                    t.display_name(),
                                    inferred.display_name()
                                ),
                                span: *span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        t.clone()
                    } else {
                        inferred
                    };
                    let base = self.resolve_base_type(&effective_ty);
                    match base {
                        TypeExpr::Tuple(elems, _) => {
                            if elems.len() != names.len() {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "tuple destructuring arity mismatch: expected {} element(s), found {}",
                                        elems.len(),
                                        names.len()
                                    ),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            for (i, n) in names.iter().enumerate() {
                                if n == "_" {
                                    continue;
                                }
                                let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                if let Some(clean_name) = unshadow_semantic_name(n) {
                                    self.push_semantic_binding_def(blk.span, clean_name.clone(), *span);
                                    if let Some(disp) = semantic_display_type(&ety) {
                                        block_scope_vars.insert(clean_name, disp);
                                    }
                                }
                                var_types.insert(n.clone(), ety.clone());
                                if *is_mut {
                                    mutable_vars.insert(n.clone());
                                } else {
                                    mutable_vars.remove(n);
                                }
                                self.assume_type_facts(n, &ety, env, smt_int_vars, smt_premises);
                            }
                        }
                        TypeExpr::Named { ref name, .. } if name == "Any" => {
                            for n in names {
                                if n != "_" {
                                    var_types.insert(n.clone(), named_ty("Any"));
                                    if *is_mut {
                                        mutable_vars.insert(n.clone());
                                    } else {
                                        mutable_vars.remove(n);
                                    }
                                }
                            }
                        }
                        other => {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot destructure non-tuple type `{}`",
                                    other.display_name()
                                ),
                                span: *span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
                Stmt::For {
                    binding,
                    iter,
                    body,
                    span,
                } => {
                    // 1. Check the once-evaluated `iter` expression FIRST in the pre-loop environment,
                    // BEFORE widening variables mutated by `body`, so mutations inside `iter`
                    // (e.g. `for i in { x = 1.0; 0..n } { x = y }`) are properly widened for both
                    // loop entry and post-loop exit!
                    self.check_expr(
                        iter,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let iter_ty = self.resolve_base_type(&self.infer_expr_type(iter, var_types));
                    // Pre-compute loop-body variable types including `binding` so method calls on
                    // the loop element receiver resolve `inout` arguments accurately.
                    let mut mut_scan_types = var_types.clone();
                    match (&iter_ty, binding) {
                        (TypeExpr::Named { name, .. }, ForBinding::Ident(v))
                            if name == "Range" && v != "_" =>
                        {
                            mut_scan_types.insert(v.clone(), named_ty("Int"));
                        }
                        (TypeExpr::Array { elem, .. }, ForBinding::Ident(v)) if v != "_" => {
                            mut_scan_types.insert(v.clone(), (**elem).clone());
                        }
                        (TypeExpr::Named { name, args, .. }, ForBinding::Ident(v))
                            if name == "List" && args.len() == 1 && v != "_" =>
                        {
                            mut_scan_types.insert(v.clone(), args[0].clone());
                        }
                        _ => {
                            if let Some(elem_ty) = self.resolve_iterator_elem_ty(&iter_ty) {
                                match binding {
                                    ForBinding::Ident(v) if v != "_" => {
                                        mut_scan_types.insert(v.clone(), elem_ty);
                                    }
                                    ForBinding::Tuple(names) => {
                                        if let TypeExpr::Tuple(elems, _) = self.resolve_base_type(&elem_ty) {
                                            for (i, n) in names.iter().enumerate() {
                                                if n != "_" {
                                                    if let Some(et) = elems.get(i) {
                                                        mut_scan_types.insert(n.clone(), et.clone());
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
                    let mut mutated = BTreeSet::new();
                    self.collect_mutated_targets_in_block(body, &mut_scan_types, &mut mutated);
                    // Snapshot pre-loop range endpoints if `body` mutates any variable mentioned
                    // in `start` or `end` (so `i < end` never conflates entry bound with mutated `end`).
                    let range_bounds_snap: Option<(Expr, Expr, AbsInt, AbsInt)> =
                        if let ExprKind::Range { start, end } = &iter.kind {
                            let start_abs = env.eval_abs_int(start, None);
                            let end_abs = env.eval_abs_int(end, None);
                            let start_mutated = mutated
                                .iter()
                                .any(|mv| premise_mentions_target(start, &BTreeMap::new(), mv));
                            let end_mutated = mutated
                                .iter()
                                .any(|mv| premise_mentions_target(end, &BTreeMap::new(), mv));
                            let eff_start = if start_mutated {
                                let lo_sym = self.fresh_internal_name("__for_lo");
                                Expr { kind: ExprKind::Ident(lo_sym), span: start.span }
                            } else {
                                (**start).clone()
                            };
                            let eff_end = if end_mutated {
                                let hi_sym = self.fresh_internal_name("__for_hi");
                                Expr { kind: ExprKind::Ident(hi_sym), span: end.span }
                            } else {
                                (**end).clone()
                            };
                            Some((eff_start, eff_end, start_abs, end_abs))
                        } else {
                            None
                        };
                    // 2. Now soundly widen all targets mutated inside `body` for both loop entry and post-loop exit!
                    self.widen_mutated_targets(&mutated, env, smt_int_vars, smt_premises, var_types);
                    let mut body_env = env.clone();
                    let mut body_vars = smt_int_vars.clone();
                    let mut body_premises = smt_premises.clone();
                    let mut body_types = var_types.clone();
                    let mut body_mut = mutable_vars.clone();

                    match &iter_ty {
                        TypeExpr::Named { name, args, .. } if name == "Range" => match binding {
                            ForBinding::Ident(v) => {
                                if v != "_" {
                                    body_types.insert(v.clone(), named_ty("Int"));
                                    body_mut.remove(v);
                                    body_vars.insert(v.clone());
                                    if let Some((eff_start, eff_end, start_abs, end_abs)) =
                                        range_bounds_snap
                                    {
                                        if let ExprKind::Ident(ref s) = eff_start.kind {
                                            if s.starts_with("__for_lo_") {
                                                body_env.set_int(s.clone(), start_abs);
                                                body_vars.insert(s.clone());
                                            }
                                        }
                                        if let ExprKind::Ident(ref s) = eff_end.kind {
                                            if s.starts_with("__for_hi_") {
                                                body_env.set_int(s.clone(), end_abs);
                                                body_vars.insert(s.clone());
                                            }
                                        }
                                        let ge = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Ge,
                                                left: Box::new(Expr {
                                                    kind: ExprKind::Ident(v.clone()),
                                                    span: *span,
                                                }),
                                                right: Box::new(eff_start),
                                            },
                                            span: *span,
                                        };
                                        let lt = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Lt,
                                                left: Box::new(Expr {
                                                    kind: ExprKind::Ident(v.clone()),
                                                    span: *span,
                                                }),
                                                right: Box::new(eff_end),
                                            },
                                            span: *span,
                                        };
                                        body_env.assume_expr(&ge, None);
                                        body_env.assume_expr(&lt, None);
                                        body_premises.push((ge, BTreeMap::new()));
                                        body_premises.push((lt, BTreeMap::new()));
                                    }
                                }
                            }
                            ForBinding::Tuple(_) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: "cannot destructure `Int` range item as tuple in `for` loop".into(),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        },
                        TypeExpr::Array { elem, .. } => match binding {
                            ForBinding::Ident(v) => {
                                if v != "_" {
                                    let ety: TypeExpr = (**elem).clone();
                                    body_types.insert(v.clone(), ety.clone());
                                    body_mut.remove(v);
                                    self.assume_type_facts(
                                        v,
                                        &ety,
                                        &mut body_env,
                                        &mut body_vars,
                                        &mut body_premises,
                                    );
                                }
                            }
                            ForBinding::Tuple(_) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: "tuple destructuring in `for` over fixed array requires tuple elements".into(),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        },
                        TypeExpr::Named { name, args, .. } if name == "List" => {
                            let elem_ty = args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                            match binding {
                                ForBinding::Ident(v) => {
                                    if v != "_" {
                                        body_types.insert(v.clone(), elem_ty.clone());
                                        body_mut.remove(v);
                                        self.assume_type_facts(
                                            v,
                                            &elem_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                }
                                ForBinding::Tuple(names) => {
                                    let eb = self.resolve_base_type(&elem_ty);
                                    match eb {
                                        TypeExpr::Tuple(elems, _) => {
                                            if elems.len() != names.len() {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0205".into(),
                                                    message: format!(
                                                        "for-loop tuple pattern expects {} element(s), found {}",
                                                        elems.len(),
                                                        names.len()
                                                    ),
                                                    span: *span,
                                                    notes: vec![],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                            for (i, n) in names.iter().enumerate() {
                                                if n != "_" {
                                                    let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                                    body_types.insert(n.clone(), ety.clone());
                                                    body_mut.remove(n);
                                                    self.assume_type_facts(
                                                        n,
                                                        &ety,
                                                        &mut body_env,
                                                        &mut body_vars,
                                                        &mut body_premises,
                                                    );
                                                }
                                            }
                                        }
                                        TypeExpr::Named { ref name, .. } if name == "Any" => {
                                            for n in names {
                                                if n != "_" {
                                                    body_types.insert(n.clone(), named_ty("Any"));
                                                    body_mut.remove(n);
                                                }
                                            }
                                        }
                                        other => {
                                            self.diagnostics.push(Diagnostic {
                                                code: "E0205".into(),
                                                message: format!(
                                                    "cannot destructure list element `{}` as tuple in `for` loop",
                                                    other.display_name()
                                                ),
                                                span: *span,
                                                notes: vec![],
                                                counterexample: BTreeMap::new(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        TypeExpr::Named { name, args, .. } if name == "Map" => {
                            let k_ty = args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                            let v_ty = args.get(1).cloned().unwrap_or_else(|| named_ty("Any"));
                            match binding {
                                ForBinding::Tuple(names) if names.len() == 2 => {
                                    if names[0] != "_" {
                                        body_types.insert(names[0].clone(), k_ty.clone());
                                        body_mut.remove(&names[0]);
                                        self.assume_type_facts(
                                            &names[0],
                                            &k_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                    if names[1] != "_" {
                                        body_types.insert(names[1].clone(), v_ty.clone());
                                        body_mut.remove(&names[1]);
                                        self.assume_type_facts(
                                            &names[1],
                                            &v_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                }
                                ForBinding::Ident(k) => {
                                    if k != "_" {
                                        body_types.insert(k.clone(), k_ty.clone());
                                        body_mut.remove(k);
                                        self.assume_type_facts(
                                            k,
                                            &k_ty,
                                            &mut body_env,
                                            &mut body_vars,
                                            &mut body_premises,
                                        );
                                    }
                                }
                                _ => {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0205".into(),
                                        message: "`for` over `Map` expects `for (k, v) in m` or `for k in m`".into(),
                                        span: *span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                        TypeExpr::Named { name, .. } if name == "Any" => match binding {
                            ForBinding::Ident(v) => {
                                if v != "_" {
                                    body_types.insert(v.clone(), named_ty("Any"));
                                    body_mut.remove(v);
                                }
                            }
                            ForBinding::Tuple(names) => {
                                for n in names {
                                    if n != "_" {
                                        body_types.insert(n.clone(), named_ty("Any"));
                                        body_mut.remove(n);
                                    }
                                }
                            }
                        },
                        other => {
                            if let Some(elem_ty) = self.resolve_iterator_elem_ty(other) {
                                match binding {
                                    ForBinding::Ident(v) => {
                                        if v != "_" {
                                            body_types.insert(v.clone(), elem_ty.clone());
                                            body_mut.remove(v);
                                            self.assume_type_facts(
                                                v,
                                                &elem_ty,
                                                &mut body_env,
                                                &mut body_vars,
                                                &mut body_premises,
                                            );
                                        }
                                    }
                                    ForBinding::Tuple(names) => {
                                        let eb = self.resolve_base_type(&elem_ty);
                                        match eb {
                                            TypeExpr::Tuple(elems, _) => {
                                                if elems.len() != names.len() {
                                                    self.diagnostics.push(Diagnostic {
                                                        code: "E0205".into(),
                                                        message: format!(
                                                            "for-loop tuple pattern expects {} element(s), found {}",
                                                            elems.len(),
                                                            names.len()
                                                        ),
                                                        span: *span,
                                                        notes: vec![],
                                                        counterexample: BTreeMap::new(),
                                                    });
                                                }
                                                for (i, n) in names.iter().enumerate() {
                                                    if n != "_" {
                                                        let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                                        body_types.insert(n.clone(), ety.clone());
                                                        body_mut.remove(n);
                                                        self.assume_type_facts(
                                                            n,
                                                            &ety,
                                                            &mut body_env,
                                                            &mut body_vars,
                                                            &mut body_premises,
                                                        );
                                                    }
                                                }
                                            }
                                            TypeExpr::Named { ref name, .. } if name == "Any" => {
                                                for n in names {
                                                    if n != "_" {
                                                        body_types.insert(n.clone(), named_ty("Any"));
                                                        body_mut.remove(n);
                                                    }
                                                }
                                            }
                                            other_el => {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0205".into(),
                                                    message: format!(
                                                        "cannot destructure iterator item `{}` as tuple in `for` loop",
                                                        other_el.display_name()
                                                    ),
                                                    span: *span,
                                                    notes: vec![],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                        }
                                    }
                                }
                            } else {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "cannot iterate over `{}` in `for` loop (expected Range, List, Map, or Iterator)",
                                        other.display_name()
                                    ),
                                    span: *span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    {
                        let mut for_scope_vars = BTreeMap::new();
                        match binding {
                            ForBinding::Ident(v) => {
                                if let Some(clean) = unshadow_semantic_name(v) {
                                    self.push_semantic_binding_def(body.span, clean.clone(), *span);
                                    if let Some(ty) = body_types.get(v) {
                                        if let Some(disp) = semantic_display_type(ty) {
                                            for_scope_vars.insert(clean, disp);
                                        }
                                    }
                                }
                            }
                            ForBinding::Tuple(names) => {
                                for n in names {
                                    if let Some(clean) = unshadow_semantic_name(n) {
                                        self.push_semantic_binding_def(body.span, clean.clone(), *span);
                                        if let Some(ty) = body_types.get(n) {
                                            if let Some(disp) = semantic_display_type(ty) {
                                                for_scope_vars.insert(clean, disp);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        self.push_semantic_scope(body.span, for_scope_vars);
                    }
                    if let Some(btail) = self.check_block(
                        body,
                        cur_fn,
                        &mut body_env,
                        &mut body_vars,
                        &mut body_premises,
                        &mut body_types,
                        &mut body_mut,
                        active_mutate,
                        saw_return,
                    ) {
                        self.check_unused_must_use_expr(&btail, &cur_fn.name, &body_types, btail.span);
                    }
                }
                Stmt::Defer { body, .. } => {
                    let mut d_env = env.clone();
                    let mut d_vars = smt_int_vars.clone();
                    let mut d_prem = smt_premises.clone();
                    let mut d_types = var_types.clone();
                    let mut d_mut = mutable_vars.clone();
                    let mut d_sr = false;
                    if let Some(dtail) = self.check_block(
                        body,
                        cur_fn,
                        &mut d_env,
                        &mut d_vars,
                        &mut d_prem,
                        &mut d_types,
                        &mut d_mut,
                        active_mutate,
                        &mut d_sr,
                    ) {
                        self.check_unused_must_use_expr(&dtail, &cur_fn.name, &d_types, dtail.span);
                    }
                }
                Stmt::Ghost { body, .. } => {
                    // Ghost verification block: prove assertions & invoke lemmas, propagate proved
                    // facts back into the enclosing verification environment, zero runtime footprint!
                    let prev_ghost = self.in_ghost;
                    self.in_ghost = true;
                    let mut g_types = var_types.clone();
                    let mut g_mut = BTreeSet::new();
                    let mut g_sr = false;
                    let _ = self.check_block(
                        body,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        &mut g_types,
                        &mut g_mut,
                        active_mutate,
                        &mut g_sr,
                    );
                    self.in_ghost = prev_ghost;
                }
                Stmt::Break { .. } | Stmt::Continue { .. } => {}
            }
        }
        let ret_tail = if let Some(tail) = &blk.tail {
            self.cur_outer_mutable_vars = mutable_vars.clone();
            if !self.cur_closure_mutated_vars.is_empty() {
                let cmv = self.cur_closure_mutated_vars.clone();
                self.widen_mutated_targets(&cmv, env, smt_int_vars, smt_premises, var_types);
            }
            if let ExprKind::Lambda { params, ret_ty, body } = &tail.kind {
                let exp = match cur_fn.ret_ty.as_ref().map(|t| self.resolve_base_type(t)) {
                    Some(t @ TypeExpr::Fn { .. }) => Some(t),
                    _ => None,
                };
                self.check_lambda(params, ret_ty.as_ref(), body, exp.as_ref(), var_types, tail.span);
            } else {
                self.check_expr(
                    tail,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
            }
            Some((**tail).clone())
        } else {
            None
        };
        self.push_semantic_scope(blk.span, block_scope_vars);
        self.cur_outer_mutable_vars = saved_outer_mut;
        ret_tail
    }

    pub(super) fn find_must_use_type_reason(&self, ty: &TypeExpr) -> Option<(String, Option<String>)> {
        let mut cur = ty;
        for _ in 0..8 {
            if let TypeExpr::Named { name, .. } = cur {
                if self.linear_records.contains(name) {
                    // `@linear` already enforces stricter E0821 consumption rules.
                    return None;
                }
                if let Some(reason) = self.must_use_types.get(name) {
                    return Some((name.clone(), reason.clone()));
                }
                if let Some(alias) = self.type_aliases.get(name) {
                    cur = &alias.base;
                    continue;
                }
            }
            break;
        }
        None
    }

    pub(super) fn check_unused_must_use_expr(
        &mut self,
        expr: &Expr,
        fn_name: &str,
        var_types: &BTreeMap<String, TypeExpr>,
        stmt_span: Span,
    ) {
        if self.in_ghost {
            return;
        }
        match &expr.kind {
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                if let Some(t) = &b.tail {
                    let mut inner_vars = var_types.clone();
                    for st in &b.stmts {
                        if let Stmt::Let { name, ty, value, .. } = st {
                            let lty = ty
                                .clone()
                                .unwrap_or_else(|| self.infer_expr_type(value, &inner_vars));
                            inner_vars.insert(name.clone(), lty);
                        }
                    }
                    self.check_unused_must_use_expr(t, fn_name, &inner_vars, t.span);
                }
                return;
            }
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                if let Some(t) = &then_block.tail {
                    let mut inner_vars = var_types.clone();
                    for st in &then_block.stmts {
                        if let Stmt::Let { name, ty, value, .. } = st {
                            let lty = ty
                                .clone()
                                .unwrap_or_else(|| self.infer_expr_type(value, &inner_vars));
                            inner_vars.insert(name.clone(), lty);
                        }
                    }
                    self.check_unused_must_use_expr(t, fn_name, &inner_vars, t.span);
                }
                if let Some(eb) = else_branch {
                    self.check_unused_must_use_expr(eb, fn_name, var_types, eb.span);
                }
                return;
            }
            ExprKind::Match { arms, .. } => {
                for arm in arms {
                    self.check_unused_must_use_expr(&arm.body, fn_name, var_types, arm.body.span);
                }
                return;
            }
            _ => {}
        }

        // 1. Direct call to a `@must_use` function / method / extern function
        if let ExprKind::Call { callee, .. } = &expr.kind {
            if let Some(fd) = self.cur_resolved_calls.get(&(expr.span.start, expr.span.end)) {
                if let Some(reason) = extract_must_use_attr(&fd.attrs) {
                    let mut notes = Vec::new();
                    if let Some(r) = reason {
                        notes.push(r);
                    }
                    notes.push(
                        "handle the return value, bind it with `let`, or explicitly ignore it with `discard <expr>`"
                            .into(),
                    );
                    self.diagnostics.push(Diagnostic {
                        code: "E0822".into(),
                        message: format!(
                            "unused return value of `@must_use` function `{}` in `{}`",
                            fd.name, fn_name
                        ),
                        span: stmt_span,
                        notes,
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
            }
            if let ExprKind::Ident(cname) = &callee.kind {
                if let Some(ef) = self.extern_fns.get(cname) {
                    if let Some(reason) = extract_must_use_attr(&ef.attrs) {
                        let mut notes = Vec::new();
                        if let Some(r) = reason {
                            notes.push(r);
                        }
                        notes.push(
                            "handle the return value, bind it with `let`, or explicitly ignore it with `discard <expr>`"
                                .into(),
                        );
                        self.diagnostics.push(Diagnostic {
                            code: "E0822".into(),
                            message: format!(
                                "unused return value of `@must_use` extern function `{}` in `{}`",
                                ef.name, fn_name
                            ),
                            span: stmt_span,
                            notes,
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                }
            }
        }

        // 2. Expression whose type is `@must_use` (including built-in `Result[T, E]`,
        //    `@must_use type Errno = Int`, `@must_use record`, `@must_use enum`)
        let raw_ty = self.infer_expr_type(expr, var_types);
        if let Some((_mu_name, reason)) = self.find_must_use_type_reason(&raw_ty) {
            let mut notes = Vec::new();
            if let Some(r) = reason {
                notes.push(r);
            }
            notes.push(
                "handle the value (e.g. with `match`, `?`, or `let`), or explicitly ignore it with `discard <expr>`"
                    .into(),
            );
            self.diagnostics.push(Diagnostic {
                code: "E0822".into(),
                message: format!(
                    "unused `@must_use` value of type `{}` in `{}`",
                    raw_ty.display_name(),
                    fn_name
                ),
                span: stmt_span,
                notes,
                counterexample: BTreeMap::new(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_record_invariants_after_mutate(
        &mut self,
        var: &str,
        rec: &RecordDecl,
        body: &Block,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        post_premises: &[(Expr, BTreeMap<String, String>)],
        span: Span,
    ) {
        let mut sym_fields: BTreeMap<String, String> = BTreeMap::new();
        for f in &rec.fields {
            sym_fields.insert(
                f.name.clone(),
                crate::smt::smt_ident(&format!("{}.{}", var, f.name)),
            );
        }
        let mut mutated_any = false;
        let real_var_names: BTreeSet<String> = self.cur_float_sorts.keys().cloned().collect();
        apply_mutate_block_symbolic(
            var,
            body,
            &mut sym_fields,
            &real_var_names,
            &mut mutated_any,
        );

        let mut subst = BTreeMap::new();
        subst.insert("self".into(), var.to_string());
        for f in &rec.fields {
            let post_expr = sym_fields
                .get(&f.name)
                .cloned()
                .unwrap_or_else(|| crate::smt::smt_ident(&format!("{}.{}", var, f.name)));
            subst.insert(f.name.clone(), post_expr.clone());
            subst.insert(format!("{}.{}", var, f.name), post_expr);
        }

        for f in &rec.fields {
            let mut field_preds: Vec<Expr> = Vec::new();
            if let TypeExpr::Named { name: fnm, .. } = &f.ty {
                if let Some(alias) = self.type_aliases.get(fnm) {
                    if let Some(ap) = &alias.predicate {
                        field_preds.push(ap.clone());
                    }
                }
            }
            if let Some(pred) = &f.predicate {
                field_preds.push(pred.clone());
            }
            for pred in &field_preds {
                let fkey = format!("{}.{}", var, f.name);
                let rewritten = substitute_field_idents(pred, &rec.fields, var);
                let l0_res = if mutated_any {
                    L0Result::Unknown
                } else {
                    env.check_predicate(&rewritten, Some(&fkey))
                };
                match l0_res {
                    L0Result::Proved => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("mutate({}) invariant `{}.{}`", var, rec.name, f.name),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                    }
                    L0Result::Disproved(reason) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0421".into(),
                            message: format!(
                                "mutate `{}` violates field invariant `{}.{}`",
                                var, rec.name, f.name
                            ),
                            span,
                            notes: vec![reason],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    L0Result::Unknown => {
                        let mut q = self.new_smt_query();
                        self.declare_query_vars(&mut q, smt_int_vars);
                        for (p, s) in smt_premises {
                            if var == "self" && !s.contains_key("self") {
                                let mut s2 = s.clone();
                                s2.insert("self".into(), "self".into());
                                let _ = q.add_premise_expr(p, &s2);
                            } else {
                                let _ = q.add_premise_expr(p, s);
                            }
                        }
                        let mut fs = subst.clone();
                        fs.insert(
                            "self".into(),
                            sym_fields
                                .get(&f.name)
                                .cloned()
                                .unwrap_or_else(|| crate::smt::smt_ident(&fkey)),
                        );
                        if q.set_goal_expr(pred, &fs).is_ok() {
                            match q.solve() {
                                SmtOutcome::Proved => {
                                    self.proofs.push(ProofRecord {
                                        obligation: format!(
                                            "mutate({}) invariant `{}.{}`",
                                            var, rec.name, f.name
                                        ),
                                        tier: ProofTier::L1Smt,
                                        span,
                                    });
                                }
                                SmtOutcome::Counterexample(ce) => {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0421".into(),
                                        message: format!(
                                            "mutate `{}` may violate field invariant `{}.{}`",
                                            var, rec.name, f.name
                                        ),
                                        span,
                                        notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                                        counterexample: ce,
                                    });
                                }
                                SmtOutcome::Unknown(msg) => {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0422".into(),
                                        message: format!(
                                            "unproved mutate `{}` invariant `{}.{}` (Fail-Closed)",
                                            var, rec.name, f.name
                                        ),
                                        span,
                                        notes: vec![msg],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut post_subst = BTreeMap::new();
        post_subst.insert("self".into(), var.to_string());
        for f in &rec.fields {
            let fpath = format!("{}.{}", var, f.name);
            post_subst.insert(f.name.clone(), fpath.clone());
            post_subst.insert(fpath.clone(), fpath);
        }

        for wc in &rec.where_clauses {
            // Check post-body SSA premises first (handles list length ops `push`/`list_pop_shrink`/`list_filled`,
            // `let`, `if/else`, `while`, and scalar field mutations uniformly in SSA form).
            let mut q = self.new_smt_query();
            self.declare_query_vars(&mut q, smt_int_vars);
            for (p, s) in post_premises {
                if var == "self" && !s.contains_key("self") {
                    let mut s2 = s.clone();
                    s2.insert("self".into(), "self".into());
                    let _ = q.add_premise_expr(p, &s2);
                } else {
                    let _ = q.add_premise_expr(p, s);
                }
            }
            match q.set_goal_expr(wc, &post_subst) {
                Ok(()) => match q.solve() {
                    SmtOutcome::Proved => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("mutate({}) record invariant `{}`", var, rec.name),
                            tier: ProofTier::L1Smt,
                            span,
                        });
                    }
                    SmtOutcome::Counterexample(ce) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0421".into(),
                            message: format!(
                                "mutate `{}` may violate record invariant on `{}`",
                                var, rec.name
                            ),
                            span,
                            notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                            counterexample: ce,
                        });
                    }
                    SmtOutcome::Unknown(msg) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0422".into(),
                            message: format!(
                                "unproved mutate `{}` record invariant on `{}` (Fail-Closed)",
                                var, rec.name
                            ),
                            span,
                            notes: vec![msg],
                            counterexample: BTreeMap::new(),
                        });
                    }
                },
                Err(err_msg) => {
                    self.diagnostics.push(Diagnostic {
                        code: "E0422".into(),
                        message: format!(
                            "cannot statically prove mutate `{}` record invariant on `{}` (Fail-Closed)",
                            var, rec.name
                        ),
                        span,
                        notes: vec![err_msg],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }
    }

    /// Enforces fine-grained `io[Cap]` capability boundaries (`E0860`, docs/05 §2.1 & ADR-0001 D04).
    pub(super) fn check_call_io_caps(
        &mut self,
        fname: &str,
        args: &[CallArg],
        allowed_caps: &BTreeSet<String>,
        fn_name: &str,
        span: Span,
    ) {
        if let Some(target_fn) = self.all_fns.get(fname).cloned() {
            if target_fn.is_pure {
                return;
            }
            let eff_params = target_fn.effect_params();
            let decl_effs = target_fn.declared_effects();
            if let Some(req_caps) = target_fn.declared_io_caps() {
                for cap in &req_caps {
                    if !allowed_caps.contains(cap) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0860".into(),
                            message: format!(
                                "capability violation in `{}`: calling `{}` requires `io[{}]`, but `{}` only declares `{}`",
                                fn_name,
                                fname,
                                cap,
                                fn_name,
                                format_io_caps(allowed_caps)
                            ),
                            span,
                            notes: vec![format!(
                                "add `{}` to `{}`'s `/ io[...]` capability clause or refactor `{}`",
                                cap, fn_name, fname
                            )],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                return;
            }
            let is_effect_poly = !eff_params.is_empty()
                && decl_effs
                    .iter()
                    .all(|e| e == "pure" || eff_params.contains(e));
            if is_effect_poly {
                // Propagate callback function arguments' capability requirements through effect polymorphism.
                for a in args {
                    if let ExprKind::Ident(cb_name) = &a.value.kind {
                        if self.all_fns.contains_key(cb_name) || builtin_required_io_cap(cb_name).is_some() {
                            self.check_call_io_caps(cb_name, &[], allowed_caps, fn_name, a.value.span);
                        }
                    }
                }
                return;
            }
            // Fail-Closed: unrestricted impure function cannot be called from an explicit `/ io[...]` function.
            self.diagnostics.push(Diagnostic {
                code: "E0860".into(),
                message: format!(
                    "capability violation in `{}`: calling unrestricted impure function `{}` from `{}` declaring `{}`",
                    fn_name,
                    fname,
                    fn_name,
                    format_io_caps(allowed_caps)
                ),
                span,
                notes: vec![format!(
                    "annotate `{}` with `pure fn` or an explicit `/ io[...]` capability subset of `{}`",
                    fname,
                    format_io_caps(allowed_caps)
                )],
                counterexample: BTreeMap::new(),
            });
            return;
        }
        if let Some(req_cap) = builtin_required_io_cap(fname) {
            if !allowed_caps.contains(req_cap) {
                self.diagnostics.push(Diagnostic {
                    code: "E0860".into(),
                    message: format!(
                        "capability violation in `{}`: builtin `{}` requires `io[{}]`, but `{}` only declares `{}`",
                        fn_name,
                        fname,
                        req_cap,
                        fn_name,
                        format_io_caps(allowed_caps)
                    ),
                    span,
                    notes: vec![format!(
                        "add `{}` to `{}`'s `/ io[...]` capability list",
                        req_cap, fn_name
                    )],
                    counterexample: BTreeMap::new(),
                });
            }
        }
    }

    /// Enforces `phase(store)` non-escaping view invariant (`E0863`, docs/05 §1.2 & ADR-0001 D03/D09).
    pub(super) fn check_phase_escape(&mut self, blk: &Block, store_var: &str, fn_name: &str) {
        let mut local_bindings: BTreeSet<String> = BTreeSet::new();
        let mut view_aliases: BTreeSet<String> = BTreeSet::new();
        view_aliases.insert(store_var.to_string());
        self.check_phase_escape_block(blk, store_var, fn_name, &mut local_bindings, &mut view_aliases);
    }

    fn check_phase_escape_block(
        &mut self,
        blk: &Block,
        store_var: &str,
        fn_name: &str,
        local_bindings: &mut BTreeSet<String>,
        view_aliases: &mut BTreeSet<String>,
    ) {
        let is_store_view_expr = |e: &Expr, aliases: &BTreeSet<String>| -> bool {
            match &e.kind {
                ExprKind::Ident(id) => aliases.contains(id),
                ExprKind::Field { target, field } => {
                    matches!(field.as_str(), "items" | "sparse" | "gens")
                        && expr_root_ident(target).is_some_and(|r| aliases.contains(r))
                }
                ExprKind::Call { callee, .. } => {
                    if let ExprKind::Field { target, field } = &callee.kind {
                        matches!(field.as_str(), "values" | "items" | "iter" | "slice")
                            && expr_root_ident(target).is_some_and(|r| aliases.contains(r))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };

        for st in &blk.stmts {
            match st {
                Stmt::Let { name, value, .. } => {
                    local_bindings.insert(name.clone());
                    if is_store_view_expr(value, view_aliases) {
                        view_aliases.insert(name.clone());
                    }
                }
                Stmt::LetTuple { names, .. } => {
                    for n in names {
                        local_bindings.insert(n.clone());
                    }
                }
                Stmt::Assign { target, value, span, .. } => {
                    if let Some(root) = expr_root_ident(target) {
                        if !local_bindings.contains(root) && is_store_view_expr(value, view_aliases) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0863".into(),
                                message: format!(
                                    "phase view escape in `{}`: cannot assign store `{}` or its phase view to outer variable `{}` inside `phase({})`",
                                    fn_name, store_var, root, store_var
                                ),
                                span: *span,
                                notes: vec![
                                    "extract concrete scalar/copied values rather than escaping the pinned store or its view out of `phase(...)`".into(),
                                ],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
                Stmt::Return { value: Some(e), span } => {
                    if is_store_view_expr(e, view_aliases) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0863".into(),
                            message: format!(
                                "phase view escape in `{}`: cannot return pinned store `{}` or its phase view from inside `phase({})`",
                                fn_name, store_var, store_var
                            ),
                            span: *span,
                            notes: vec![
                                "exit the `phase(...)` block before returning the store, or return an extracted element value".into(),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                Stmt::While { body, .. }
                | Stmt::For { body, .. }
                | Stmt::Mutate { body, .. }
                | Stmt::Phase { body, .. }
                | Stmt::Defer { body, .. } => {
                    self.check_phase_escape_block(body, store_var, fn_name, local_bindings, view_aliases);
                }
                Stmt::Expr { expr, .. } => {
                    self.check_phase_escape_expr(expr, store_var, fn_name, local_bindings, view_aliases);
                }
                _ => {}
            }
        }
        if let Some(t) = &blk.tail {
            self.check_phase_escape_expr(t, store_var, fn_name, local_bindings, view_aliases);
        }
    }

    fn check_phase_escape_expr(
        &mut self,
        expr: &Expr,
        store_var: &str,
        fn_name: &str,
        local_bindings: &mut BTreeSet<String>,
        view_aliases: &mut BTreeSet<String>,
    ) {
        match &expr.kind {
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                self.check_phase_escape_block(then_block, store_var, fn_name, local_bindings, view_aliases);
                if let Some(eb) = else_branch {
                    self.check_phase_escape_expr(eb, store_var, fn_name, local_bindings, view_aliases);
                }
            }
            ExprKind::Block(b) => {
                self.check_phase_escape_block(b, store_var, fn_name, local_bindings, view_aliases);
            }
            ExprKind::Match { arms, .. } => {
                for a in arms {
                    self.check_phase_escape_expr(&a.body, store_var, fn_name, local_bindings, view_aliases);
                }
            }
            _ => {}
        }
    }

}

fn expr_root_ident(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.as_str()),
        ExprKind::Field { target, .. } | ExprKind::Index { target, .. } => expr_root_ident(target),
        _ => None,
    }
}

fn format_io_caps(caps: &BTreeSet<String>) -> String {
    if caps.is_empty() {
        "io[]".to_string()
    } else {
        let items: Vec<&str> = caps.iter().map(|s| s.as_str()).collect();
        format!("io[{}]", items.join(", "))
    }
}

/// Maps impure builtins / syscalls to their fine-grained `io[Cap]` capability category.
pub(super) fn builtin_required_io_cap(name: &str) -> Option<&'static str> {
    if matches!(
        name,
        "sys_read_file" | "sys_write_file" | "sys_file_ok" | "read_file" | "write_file"
    ) || name.starts_with("sys_fs_")
    {
        return Some("Fs");
    }
    if name.starts_with("net_")
        || name.starts_with("reactor_")
        || name.starts_with("sys_http_")
        || name.starts_with("sys_tcp_")
        || name.starts_with("sys_udp_")
        || name.starts_with("sys_dns_")
        || name.starts_with("sys_tls_")
        || name.starts_with("sys_unix_")
    {
        return Some("Net");
    }
    if matches!(
        name,
        "time_now_ms"
            | "time_now_ns"
            | "time_unix_secs"
            | "time_local_offset_secs"
            | "thread_sleep_ms"
            | "async_sleep"
            | "async_sleep_cancellable"
    ) || name.starts_with("sys_time_")
    {
        return Some("Clock");
    }
    if name.starts_with("sys_sqlite_")
        || name.starts_with("sys_pg_")
        || name.starts_with("sqlite_")
        || name.starts_with("pg_")
    {
        return Some("Db");
    }
    if matches!(name, "sys_env" | "sys_set_env" | "sys_args" | "sys_cwd") {
        return Some("Env");
    }
    if matches!(
        name,
        "sys_exec" | "sys_exec_args" | "sys_exec_stderr" | "sys_exec_exit_code" | "sys_exit" | "sys_pid"
    ) {
        return Some("Process");
    }
    if matches!(
        name,
        "print"
            | "println"
            | "eprint"
            | "eprintln"
            | "dbg"
            | "sys_write_stdout"
            | "sys_write_stderr"
            | "sys_read_line"
            | "sys_is_eof"
    ) {
        return Some("Stdio");
    }
    if name.starts_with("win_") || name.starts_with("metal_") {
        return Some("Gpu");
    }
    if let Some(b) = lookup_builtin(name) {
        if !b.is_pure {
            if name.starts_with("gpu_") || name.starts_with("tg_") {
                return Some("Gpu");
            }
            return Some("Io");
        }
    }
    None
}
