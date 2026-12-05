use super::*;

impl CheckerCtx {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_expr(
        &mut self,
        expr: &Expr,
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        saw_return: &mut bool,
    ) {
        if crate::gpu_graph::has_kernel_attr(&cur_fn.attrs) {
            match &expr.kind {
                ExprKind::Cast { ty, .. } | ExprKind::TryCast { ty, .. } =>
                    self.check_kernel_precision(cur_fn, ty, expr.span),
                ExprKind::Ident(name) if !var_types.contains_key(name) => {
                    let ty = self.infer_expr_type(expr, var_types);
                    self.check_kernel_precision(cur_fn, &ty, expr.span);
                }
                ExprKind::Call { .. } => {
                    let ty = self.infer_expr_type(expr, var_types);
                    self.check_kernel_precision(cur_fn, &ty, expr.span);
                }
                ExprKind::Binary { left, right, .. } => {
                    // A bare literal can take the other operand's narrow type. Two
                    // uncontextualized Float operands require binary64 arithmetic.
                    let lt = self.infer_expr_type(left, var_types);
                    let rt = self.infer_expr_type(right, var_types);
                    let lk = self.scalar_kind_of_ty(&lt);
                    let rk = self.scalar_kind_of_ty(&rt);
                    let narrow = |k: ScalarKind| k.is_float() && k != ScalarKind::F64;
                    if lk == Some(ScalarKind::F64) && !rk.is_some_and(narrow) {
                        self.check_kernel_precision(cur_fn, &lt, expr.span);
                    } else if rk == Some(ScalarKind::F64) && !lk.is_some_and(narrow) {
                        self.check_kernel_precision(cur_fn, &rt, expr.span);
                    }
                }
                _ => {}
            }
        }
        match &expr.kind {
            ExprKind::Binary { op, left, right } => {
                self.check_expr(
                    left,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                if matches!(op, BinOp::And | BinOp::Or | BinOp::Implies) {
                    let pre_env = env.clone();
                    let mut r_env = env.clone();
                    let mut r_smt_vars = smt_int_vars.clone();
                    let mut r_premises = smt_premises.clone();
                    if matches!(op, BinOp::And | BinOp::Implies) {
                        r_env.assume_expr(left, None);
                        r_env.assume_float_expr(left, None);
                        r_premises.push(((**left).clone(), BTreeMap::new()));
                    } else {
                        let neg_l = Expr {
                            kind: ExprKind::Unary {
                                op: UnOp::Not,
                                expr: left.clone(),
                            },
                            span: left.span,
                        };
                        r_env.assume_expr(&neg_l, None);
                        r_env.assume_float_expr(&neg_l, None);
                        r_premises.push((neg_l, BTreeMap::new()));
                    }
                    self.check_expr(
                        right,
                        cur_fn,
                        &mut r_env,
                        &mut r_smt_vars,
                        &mut r_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let mut r_mutated = BTreeSet::new();
                    self.collect_mutated_targets_in_expr(right, var_types, &mut r_mutated);
                    if !r_mutated.is_empty() {
                        self.merge_mutated_targets_after_branches(
                            &r_mutated,
                            &[pre_env, r_env],
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                        );
                    }
                } else {
                    self.check_expr(
                        right,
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
                let raw_lt = self.infer_expr_type(left, var_types);
                let user_op_method = match op {
                    BinOp::Add => self.resolve_op_method(&raw_lt, "add"),
                    BinOp::Sub => self.resolve_op_method(&raw_lt, "sub"),
                    BinOp::Mul => self.resolve_op_method(&raw_lt, "mul"),
                    BinOp::Div => self.resolve_op_method(&raw_lt, "div"),
                    BinOp::MatMul => self.resolve_op_method(&raw_lt, "matmul"),
                    _ => None,
                };
                if let Some(ref om) = user_op_method {
                    let rhs_arg = CallArg {
                        name: None,
                        value: (**right).clone(),
                    };
                    self.check_method_call_contract(
                        &format!("{}.{}", raw_lt.display_name(), om.name),
                        om,
                        Some(left),
                        &[rhs_arg],
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        expr.span,
                    );
                } else if *op == BinOp::MatMul && raw_lt.display_name() != "Any" {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "operator `@` is not defined for type `{}`",
                            raw_lt.display_name()
                        ),
                        span: expr.span,
                        notes: vec![format!(
                            "define `fn matmul(self, rhs ...) ...` in `impl {}`",
                            raw_lt.display_name()
                        )],
                        counterexample: BTreeMap::new(),
                    });
                }
                let mut lt = self.resolve_base_type(&raw_lt);
                let mut rt = self.resolve_base_type(&self.infer_expr_type(right, var_types));
                if is_untyped_int_expr(left) && self.is_int_ty(&rt) {
                    lt = rt.clone();
                } else if is_untyped_int_expr(right) && self.is_int_ty(&lt) {
                    rt = lt.clone();
                } else if is_untyped_float_expr(left) && self.is_float_ty(&rt) {
                    lt = rt.clone();
                } else if is_untyped_float_expr(right) && self.is_float_ty(&lt) {
                    rt = lt.clone();
                }
                let l_float = self.is_float_ty(&lt);
                let r_float = self.is_float_ty(&rt);
                let l_int = self.is_int_ty(&lt);
                let r_int = self.is_int_ty(&rt);
                let l_sk = self.scalar_kind_of_ty(&lt);
                let r_sk = self.scalar_kind_of_ty(&rt);
                let l_simd = taut_syntax::layout::SimdKind::from_type_expr(&lt);
                let r_simd = taut_syntax::layout::SimdKind::from_type_expr(&rt);
                if (l_simd.is_some() || r_simd.is_some())
                    && matches!(
                        op,
                        BinOp::Add
                            | BinOp::Sub
                            | BinOp::Mul
                            | BinOp::Div
                            | BinOp::Mod
                            | BinOp::BitAnd
                            | BinOp::BitOr
                            | BinOp::BitXor
                            | BinOp::Shl
                            | BinOp::Shr
                    )
                {
                    if l_simd != r_simd {
                        self.diagnostics.push(Diagnostic {
                            code: "E0205".into(),
                            message: format!(
                                "cannot mix `{}` and `{}` in SIMD expression",
                                lt.display_name(),
                                rt.display_name()
                            ),
                            span: expr.span,
                            notes: vec!["both operands must have the same SIMD vector type".into()],
                            counterexample: BTreeMap::new(),
                        });
                    } else if let Some(sk) = l_simd {
                        if sk.binop_builtin(*op).is_none() && user_op_method.is_none() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "operator `{:?}` is not supported on SIMD type `{}`",
                                    op,
                                    sk.canonical_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                } else {
                match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        if (l_float && r_int)
                            || (l_int && r_float)
                            || matches!((l_sk, r_sk), (Some(a), Some(b)) if a != b)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot mix `{}` and `{}` in arithmetic expression",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec!["convert explicitly with `as` cast (e.g. `x as Int64`)".into()],
                                counterexample: BTreeMap::new(),
                            });
                        } else if l_int
                            && r_int
                            && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
                            && prove_binop_no_overflow(*op, left, right, l_sk.or(r_sk), env)
                        {
                            self.proved_no_overflow.insert(expr.span.start);
                            if let Some(rule) = self.try_audit_overflow_farkas(
                                *op,
                                left,
                                right,
                                l_sk.or(r_sk),
                                env,
                            ) {
                                self.record_farkas_audit(
                                    format!("overflow-free `{:?}` (nsw)", op),
                                    rule,
                                );
                            }
                        }
                    }
                    BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                        if l_float || r_float {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: "bitwise operators are not supported on `Float`".into(),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        } else if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                            && matches!((l_sk, r_sk), (Some(a), Some(b)) if a != b)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot mix `{}` and `{}` in bitwise expression",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec!["convert explicitly with `as` cast".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if (l_float && r_int)
                            || (l_int && r_float)
                            || matches!((l_sk, r_sk), (Some(a), Some(b)) if a != b)
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot compare `{}` and `{}`",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec!["convert explicitly with `as` cast".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    BinOp::Eq | BinOp::Ne => {
                        if !self.types_compatible(&lt, &rt) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "cannot compare `{}` and `{}` for equality",
                                    lt.display_name(),
                                    rt.display_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        } else if let TypeExpr::Named { name: ln, .. } = &lt {
                            let is_prim = ln == "Any"
                                || ln == "Bool"
                                || ln == "Text"
                                || self.is_int_type_name(ln)
                                || self.is_float_type_name(ln)
                                || self.enums.contains_key(ln);
                            if !is_prim && !self.type_implements(&lt, "Eq") {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0505".into(),
                                    message: format!(
                                        "cannot compare `{}` with `==`/`!=`: type does not implement `Eq`",
                                        lt.display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![format!("add `@derive(Eq)` or `impl Eq for {} {{ ... }}`", lt.display_name())],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    _ => {}
                }
                }
                if matches!(op, BinOp::Div | BinOp::Mod) && !l_float && !r_float && user_op_method.is_none() {
                    let denom = env.eval_abs_int(right, None);
                    if !denom.non_zero {
                        let ne_zero = Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Ne,
                                left: right.clone(),
                                right: Box::new(Expr {
                                    kind: ExprKind::Int(0),
                                    span: right.span,
                                }),
                            },
                            span: right.span,
                        };
                        if matches!(env.check_predicate(&ne_zero, None), L0Result::Proved) {
                            self.proved_nonzero_divs.insert(expr.span.start);
                            if let Some(rule) = self.try_audit_nonzero_div_farkas(right, env) {
                                self.record_farkas_audit("division denominator != 0", rule);
                            }
                            self.proofs.push(ProofRecord {
                                obligation: "division denominator != 0".into(),
                                tier: ProofTier::L0Fast,
                                span: expr.span,
                            });
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0430".into(),
                                message: "potential division/modulo by zero: denominator is not proved NonZero".into(),
                                span: expr.span,
                                notes: vec!["refine denominator with `where self != 0` or guard with `if denom != 0`".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else {
                        self.proved_nonzero_divs.insert(expr.span.start);
                        if let Some(rule) = self.try_audit_nonzero_div_farkas(right, env) {
                            self.record_farkas_audit("division denominator != 0 (elided)", rule);
                        }
                        self.proofs.push(ProofRecord {
                            obligation: "division denominator != 0 (elided)".into(),
                            tier: ProofTier::L0Fast,
                            span: expr.span,
                        });
                    }
                }
            }
            ExprKind::Quantifier {
                var,
                lo,
                hi,
                body,
                ..
            } => {
                self.check_expr(lo, cur_fn, env, smt_int_vars, smt_premises, var_types, mutable_vars, active_mutate, saw_return);
                self.check_expr(hi, cur_fn, env, smt_int_vars, smt_premises, var_types, mutable_vars, active_mutate, saw_return);
                let mut q_vars = var_types.clone();
                q_vars.insert(var.clone(), named_ty("Int"));
                let mut q_env = env.clone();
                let mut q_smt_vars = smt_int_vars.clone();
                q_smt_vars.insert(var.clone());
                let mut q_premises = smt_premises.clone();
                self.check_expr(body, cur_fn, &mut q_env, &mut q_smt_vars, &mut q_premises, &q_vars, mutable_vars, active_mutate, saw_return);
            }
            ExprKind::Unary { op, expr: inner } => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                if *op == UnOp::Neg {
                    let raw_it = self.infer_expr_type(inner, var_types);
                    if let Some(om) = self.resolve_op_method(&raw_it, "neg") {
                        self.check_method_call_contract(
                            &format!("{}.neg", raw_it.display_name()),
                            &om,
                            Some(inner),
                            &[],
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            expr.span,
                        );
                    }
                }
            }
            ExprKind::Await(inner) | ExprKind::Old(inner) => {
                self.check_expr(
                    inner,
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
            ExprKind::Try(inner) => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let inner_ty = self.resolve_base_type(&self.infer_expr_type(inner, var_types));
                let fn_ret = cur_fn.ret_ty.as_ref().map(|t| self.resolve_base_type(t));
                match &inner_ty {
                    TypeExpr::Named { name, args, .. } if name == "Result" => match &fn_ret {
                        Some(TypeExpr::Named { name: rn, args: rargs, .. }) if rn == "Result" => {
                            if args.len() >= 2 && rargs.len() >= 2 && !self.types_compatible(&rargs[1], &args[1]) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "`?` error type mismatch in `{}`: function returns error `{}`, expression has error `{}`",
                                        cur_fn.name,
                                        rargs[1].display_name(),
                                        args[1].display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                        Some(TypeExpr::Named { name: rn, .. }) if rn == "Any" => {}
                        _ => {
                            self.diagnostics.push(Diagnostic {
                                code: "E0208".into(),
                                message: format!(
                                    "operator `?` on `Result` can only be used in a function returning `Result`, but `{}` returns `{}`",
                                    cur_fn.name,
                                    cur_fn
                                        .ret_ty
                                        .as_ref()
                                        .map(|t| t.display_name())
                                        .unwrap_or_else(|| "()".into())
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    },
                    TypeExpr::Named { name, .. } if name == "Option" => match &fn_ret {
                        Some(TypeExpr::Named { name: rn, .. }) if rn == "Option" || rn == "Any" => {}
                        _ => {
                            self.diagnostics.push(Diagnostic {
                                code: "E0208".into(),
                                message: format!(
                                    "operator `?` on `Option` can only be used in a function returning `Option`, but `{}` returns `{}`",
                                    cur_fn.name,
                                    cur_fn
                                        .ret_ty
                                        .as_ref()
                                        .map(|t| t.display_name())
                                        .unwrap_or_else(|| "()".into())
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    },
                    TypeExpr::Named { name, .. } if name == "Any" => {}
                    other => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0208".into(),
                            message: format!(
                                "operator `?` requires `Result` or `Option`, found `{}`",
                                other.display_name()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
            }
            ExprKind::TupleIndex { target, index } => {
                self.check_expr(
                    target,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let raw_tty = self.infer_expr_type(target, var_types);
                self.record_semantic_expr_end_type(target.span, &raw_tty);
                let tty = self.resolve_base_type(&raw_tty);
                match tty {
                    TypeExpr::Tuple(elems, _) => {
                        if *index >= elems.len() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!(
                                    "tuple index `.{}` out of bounds for {}-tuple",
                                    index,
                                    elems.len()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    TypeExpr::Named { ref name, .. } if name == "Any" => {}
                    other => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0206".into(),
                            message: format!(
                                "cannot use tuple index `.{}` on non-tuple type `{}`",
                                index,
                                other.display_name()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
            }
            ExprKind::Range { start, end } => {
                self.check_expr(
                    start,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                self.check_expr(
                    end,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let st = self.infer_expr_type(start, var_types);
                let et = self.infer_expr_type(end, var_types);
                if !self.types_compatible(&named_ty("Int"), &st) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "range start expects `Int`, found `{}`",
                            st.display_name()
                        ),
                        span: start.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                if !self.types_compatible(&named_ty("Int"), &et) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "range end expects `Int`, found `{}`",
                            et.display_name()
                        ),
                        span: end.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
            ExprKind::Lambda { params, ret_ty, body } => {
                self.check_lambda(params, ret_ty.as_ref(), body, None, var_types, expr.span);
            }
            ExprKind::List(elems) | ExprKind::Tuple(elems) => {
                for e in elems {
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
            }
            ExprKind::ArrayRepeat { value, .. } => {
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
            }
            ExprKind::Cast { expr: inner, ty } => {
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let src_ty = self.resolve_base_type(&self.infer_expr_type(inner, var_types));
                let dst_ty = self.resolve_base_type(ty);
                let src_ok = self.scalar_kind_of_ty(&src_ty).is_some()
                    || matches!(&src_ty, TypeExpr::Named { name, .. } if matches!(name.as_str(), "Bool" | "Ptr" | "MutPtr" | "CStr" | "Any") || self.bitfields.contains_key(name));
                let dst_ok = self.scalar_kind_of_ty(&dst_ty).is_some()
                    || matches!(&dst_ty, TypeExpr::Named { name, .. } if matches!(name.as_str(), "Bool" | "Ptr" | "MutPtr" | "CStr" | "Any") || self.bitfields.contains_key(name));
                if !src_ok || !dst_ok {
                    self.diagnostics.push(Diagnostic {
                        code: "E0205".into(),
                        message: format!(
                            "invalid cast from `{}` to `{}`",
                            src_ty.display_name(),
                            dst_ty.display_name()
                        ),
                        span: expr.span,
                        notes: vec!["`as` supports scalar, pointer, bool, refined alias, and bitfield casts".into()],
                        counterexample: BTreeMap::new(),
                    });
                } else if let TypeExpr::Named { name: dst_name, .. } = ty {
                    self.check_type_bounds(ty, expr.span);
                    // If target is a refined type alias (e.g. `Range2to6` or `NonNegative[Int]`), `x as T` MUST be proved statically!
                    if self.type_aliases.get(dst_name).and_then(|a| a.predicate.as_ref()).is_some() {
                        match self.eval_refinement_cast(inner, ty, env, smt_int_vars, smt_premises) {
                            CastVerdict::Infallible => {
                                self.infallible_casts.insert(expr.span.start);
                                self.proofs.push(ProofRecord {
                                    obligation: format!("infallible refinement cast `as {}`", dst_name),
                                    tier: ProofTier::L0Fast,
                                    span: expr.span,
                                });
                            }
                            CastVerdict::Disjoint(reason) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0416".into(),
                                    message: format!(
                                        "impossible cast to `{}`: source and target refinements are provably disjoint",
                                        dst_name
                                    ),
                                    span: expr.span,
                                    notes: vec![reason],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            CastVerdict::Fallible => {
                                self.check_expr_satisfies_type(
                                    inner,
                                    ty,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    &format!("cast `as {}` (use `as? {}` or `refine_cast[{}](...)` for fallible Result)", dst_name, dst_name, dst_name),
                                    expr.span,
                                );
                            }
                        }
                    }
                }
            }
            ExprKind::TryCast { expr: inner, ty } => {
                self.check_type_bounds(ty, expr.span);
                self.check_expr(
                    inner,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                match self.eval_refinement_cast(inner, ty, env, smt_int_vars, smt_premises) {
                    CastVerdict::Infallible => {
                        self.infallible_casts.insert(expr.span.start);
                        self.proofs.push(ProofRecord {
                            obligation: format!("`as? {}` proved infallible (check elided)", ty.display_name()),
                            tier: ProofTier::L0Fast,
                            span: expr.span,
                        });
                    }
                    CastVerdict::Disjoint(reason) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0416".into(),
                            message: format!(
                                "impossible fallible cast `as? {}`: source and target refinements are provably disjoint",
                                ty.display_name()
                            ),
                            span: expr.span,
                            notes: vec![reason],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    CastVerdict::Fallible => {}
                }
            }
            ExprKind::Unsafe(blk) => {
                let prev = self.in_unsafe;
                self.in_unsafe = true;
                let mut u_vars = var_types.clone();
                let mut u_mut = mutable_vars.clone();
                let mut m = active_mutate.clone();
                let _ = self.check_block(
                    blk,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &mut u_vars,
                    &mut u_mut,
                    &mut m,
                    saw_return,
                );
                self.in_unsafe = prev;
            }
            ExprKind::Index { target, index } => {
                self.check_expr(
                    target,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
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
                let raw_tty = self.infer_expr_type(target, var_types);
                self.record_semantic_expr_end_type(target.span, &raw_tty);
                let tty = self.resolve_base_type(&raw_tty);
                if let TypeExpr::Array { len, .. } = tty {
                    let idx_abs = env.eval_abs_int(index, None);
                    if idx_abs.interval.max < 0 || idx_abs.interval.min >= len as i128 {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!(
                                "fixed array index out of bounds for length {}",
                                len
                            ),
                            span: index.span,
                            notes: vec![format!("index interval [{}, {}] outside 0..{}", idx_abs.interval.min, idx_abs.interval.max, len)],
                            counterexample: BTreeMap::new(),
                        });
                    } else if idx_abs.interval.min >= 0 && idx_abs.interval.max < len as i128 {
                        self.proved_safe_indices.insert(expr.span.start);
                        if idx_abs.interval.max <= i64::MAX as i128 && (len as i128) <= i64::MAX as i128 {
                            let lo = idx_abs.interval.min.min(i64::MAX as i128) as i64;
                            let hi = idx_abs.interval.max as i64;
                            let n = len as i64;
                            let ok_lo = taut_prove::proof_kernel::verify_kernel_rule(
                                &taut_prove::proof_kernel::KernelRule::FarkasUnsat {
                                    constraints: vec![
                                        taut_prove::proof_kernel::FarkasLinearLe { terms: vec![("idx".into(), -1)], rhs: -lo },
                                        taut_prove::proof_kernel::FarkasLinearLe { terms: vec![("idx".into(), 1)], rhs: -1 },
                                    ],
                                    multipliers: vec![1, 1],
                                },
                                None,
                            )
                            .is_ok();
                            let upper_rule = taut_prove::proof_kernel::KernelRule::FarkasUnsat {
                                constraints: vec![
                                    taut_prove::proof_kernel::FarkasLinearLe { terms: vec![("idx".into(), 1)], rhs: hi },
                                    taut_prove::proof_kernel::FarkasLinearLe { terms: vec![("idx".into(), -1)], rhs: -n },
                                ],
                                multipliers: vec![1, 1],
                            };
                            let ok_hi = taut_prove::proof_kernel::verify_kernel_rule(&upper_rule, None).is_ok();
                            if ok_lo && ok_hi {
                                self.record_farkas_audit(
                                    format!("array index in bounds 0..{} (elided)", len),
                                    upper_rule,
                                );
                            }
                        }
                        self.proofs.push(ProofRecord {
                            obligation: format!("array index in bounds 0..{} (elided)", len),
                            tier: ProofTier::L0Fast,
                            span: index.span,
                        });
                    }
                } else if matches!(&tty, TypeExpr::Named { name, .. } if name == "List" || name == "Bytes") {
                    if let Some(lpath) = expr_simple_path(target) {
                        if let Some(tier) = self.try_prove_list_index_in_bounds(
                            target,
                            index,
                            env,
                            smt_int_vars,
                            smt_premises,
                        ) {
                            self.proved_safe_indices.insert(expr.span.start);
                            if let Some(rule) = self.try_audit_list_bounds_farkas(&lpath, index, env) {
                                self.record_farkas_audit(
                                    format!(
                                        "list index `{}[...]` in bounds `0 <= idx < len({})`",
                                        lpath, lpath
                                    ),
                                    rule,
                                );
                            }
                            self.proofs.push(ProofRecord {
                                obligation: format!(
                                    "list index `{}[...]` proved in bounds `0 <= idx < len({})` (bounds-check elided)",
                                    lpath, lpath
                                ),
                                tier,
                                span: index.span,
                            });
                        }
                    }
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if !var_types.contains_key(ename) {
                        if self.enum_variants.contains_key(&format!("{}.{}", ename, field)) {
                            if let Some(ed) = self.enums.get(ename) {
                                self.check_symbol_visible(ename, ed.span.file_id, target.span);
                            }
                            return;
                        }
                        let use_fid = if target.span.file_id != 0 {
                            target.span.file_id
                        } else {
                            self.cur_file_id
                        };
                        if let Some(imp_path) = self
                            .file_visibility
                            .get(use_fid as usize)
                            .and_then(|v| v.imported_namespaces.get(ename))
                            .map(|(_, p)| p.clone())
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0106".into(),
                                message: format!(
                                    "item `{}` not found in module `{}` (`{}`)",
                                    field, ename, imp_path
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                            return;
                        }
                    }
                }
                self.check_expr(
                    target,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let raw_tty = self.infer_expr_type(target, var_types);
                self.record_semantic_expr_end_type(target.span, &raw_tty);
                if field.is_empty() {
                    return;
                }
                let tty = self.resolve_base_type(&raw_tty);
                if let TypeExpr::Named { name: rname, .. } = tty {
                    if let Some(rec) = self.records.get(&rname) {
                        if !rec.fields.iter().any(|f| f.name == *field) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!("unknown field `{}` on record `{}`", field, rname),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else if let Some(bf) = self.bitfields.get(&rname) {
                        if !bf.fields.iter().any(|f| f.name == *field) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!("unknown field `{}` on bitfield `{}`", field, rname),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else if let Some(u) = self.unions.get(&rname) {
                        if !u.fields.iter().any(|f| f.name == *field) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0206".into(),
                                message: format!("unknown field `{}` on union `{}`", field, rname),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        } else if !self.in_unsafe {
                            self.diagnostics.push(Diagnostic {
                                code: "E0800".into(),
                                message: format!(
                                    "reading field `{}` of untagged union `{}` requires an `unsafe` block",
                                    field, rname
                                ),
                                span: expr.span,
                                notes: vec!["wrap union field access in `unsafe { ... }`".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(rec) = self.records.get(name) {
                    let def_fid = rec.span.file_id;
                    self.check_symbol_visible(name, def_fid, expr.span);
                }
                for (_, val) in fields {
                    self.check_expr(
                        val,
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
                if let Some(rec) = self.records.get(name).cloned() {
                    let mut rsubst = BTreeMap::new();
                    if !rec.type_params.is_empty() {
                        fn unify_lit(
                            pat: &TypeExpr,
                            actual: &TypeExpr,
                            tps: &[String],
                            subst: &mut BTreeMap<String, TypeExpr>,
                        ) {
                            match (pat, actual) {
                                (TypeExpr::Named { name, args, .. }, _)
                                    if args.is_empty() && tps.contains(name) =>
                                {
                                    if actual.display_name() != "Any" {
                                        subst.entry(name.clone()).or_insert_with(|| actual.clone());
                                    }
                                }
                                (
                                    TypeExpr::Named { name: pn, args: pa, .. },
                                    TypeExpr::Named { name: an, args: aa, .. },
                                ) if pn == an && pa.len() == aa.len() => {
                                    for (x, y) in pa.iter().zip(aa.iter()) {
                                        unify_lit(x, y, tps, subst);
                                    }
                                }
                                _ => {}
                            }
                        }
                        for (fname, fval) in fields {
                            if let Some(fdecl) = rec.fields.iter().find(|f| f.name == *fname) {
                                let aty = self.infer_expr_type(fval, var_types);
                                unify_lit(&fdecl.ty, &aty, &rec.type_params, &mut rsubst);
                            }
                        }
                        for (tp, def) in &rec.type_param_defaults {
                            rsubst.entry(tp.clone()).or_insert_with(|| def.clone());
                        }
                    }
                    // Check unknown & missing required fields + field type compatibility!
                    let provided_names: BTreeSet<&str> =
                        fields.iter().map(|(n, _)| n.as_str()).collect();
                    for (fname, fval) in fields {
                        if let Some(fdecl) = rec.fields.iter().find(|f| f.name == *fname) {
                            let expected_fty = if rsubst.is_empty() {
                                fdecl.ty.clone()
                            } else {
                                subst_type_expr(&fdecl.ty, &rsubst)
                            };
                            let actual_ty =
                                self.infer_expr_type_expected(fval, Some(&expected_fty), var_types);
                            if !self.types_compatible(&expected_fty, &actual_ty) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "field `{}` of `{}` expects `{}`, found `{}`",
                                        fname,
                                        rec.name,
                                        expected_fty.display_name(),
                                        actual_ty.display_name()
                                    ),
                                    span: fval.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "unknown field `{}` in `{}` literal",
                                    fname, rec.name
                                ),
                                span: fval.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    for fdecl in &rec.fields {
                        if fdecl.default.is_none() && !provided_names.contains(fdecl.name.as_str()) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "missing required field `{}` in `{}` literal",
                                    fdecl.name, rec.name
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    self.check_record_construction(
                        &rec,
                        fields,
                        env,
                        smt_int_vars,
                        smt_premises,
                        expr.span,
                    );
                } else if let Some(bf) = self.bitfields.get(name).cloned() {
                    for (fname, fval) in fields {
                        if let Some(bfd) = bf.fields.iter().find(|f| f.name == *fname) {
                            let max_v = if bfd.bits >= 64 {
                                u64::MAX as i128
                            } else {
                                ((1u64 << bfd.bits) - 1) as i128
                            };
                            let abs = env.eval_abs_int(fval, None);
                            if abs.interval.max < 0 || abs.interval.min > max_v {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0410".into(),
                                    message: format!(
                                        "bitfield `{}.{}` ({}-bit) value out of range 0..={}",
                                        bf.name, fname, bfd.bits, max_v
                                    ),
                                    span: fval.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "unknown field `{}` in bitfield `{}` literal",
                                    fname, bf.name
                                ),
                                span: fval.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                } else if let Some(u) = self.unions.get(name).cloned() {
                    if fields.len() != 1 {
                        self.diagnostics.push(Diagnostic {
                            code: "E0204".into(),
                            message: format!(
                                "union `{}` literal must initialize exactly 1 field, found {}",
                                u.name,
                                fields.len()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    for (fname, fval) in fields {
                        if let Some(uf) = u.fields.iter().find(|f| f.name == *fname) {
                            let actual =
                                self.infer_expr_type_expected(fval, Some(&uf.ty), var_types);
                            if !self.types_compatible(&uf.ty, &actual) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "union field `{}.{}` expects `{}`, found `{}`",
                                        u.name,
                                        fname,
                                        uf.ty.display_name(),
                                        actual.display_name()
                                    ),
                                    span: fval.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0204".into(),
                                message: format!(
                                    "unknown field `{}` in union `{}` literal",
                                    fname, u.name
                                ),
                                span: fval.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                self.check_expr_call(
                    expr,
                    callee,
                    args,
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
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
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
                let pre_env = env.clone();
                let mut then_env = env.clone();
                then_env.assume_expr(cond, None);
                then_env.assume_float_expr(cond, None);
                let mut then_smt_vars = smt_int_vars.clone();
                let mut then_premises = smt_premises.clone();
                then_premises.push(((**cond).clone(), BTreeMap::new()));
                let mut then_vars = var_types.clone();
                let mut then_mut = mutable_vars.clone();
                let mut m = active_mutate.clone();
                self.check_block(
                    then_block,
                    cur_fn,
                    &mut then_env,
                    &mut then_smt_vars,
                    &mut then_premises,
                    &mut then_vars,
                    &mut then_mut,
                    &mut m,
                    saw_return,
                );
                let mut else_state: Option<(L0Env, BTreeSet<String>, Vec<(Expr, BTreeMap<String, String>)>)> = None;
                if let Some(eb) = else_branch {
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    let mut else_env = env.clone();
                    else_env.assume_expr(&neg_cond, None);
                    else_env.assume_float_expr(&neg_cond, None);
                    let mut else_smt_vars = smt_int_vars.clone();
                    let mut else_premises = smt_premises.clone();
                    else_premises.push((neg_cond, BTreeMap::new()));
                    self.check_expr(
                        eb,
                        cur_fn,
                        &mut else_env,
                        &mut else_smt_vars,
                        &mut else_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    else_state = Some((else_env, else_smt_vars, else_premises));
                }
                let then_diverges = block_always_diverges(then_block);
                let else_diverges = else_branch.as_deref().is_some_and(expr_always_diverges);
                let mut mutated = BTreeSet::new();
                self.collect_mutated_targets_in_block(then_block, var_types, &mut mutated);
                if let Some(eb) = else_branch {
                    self.collect_mutated_targets_in_expr(eb, var_types, &mut mutated);
                }
                match (then_diverges, else_diverges) {
                    (false, true) => {
                        *env = then_env;
                        *smt_int_vars = then_smt_vars;
                        *smt_premises = then_premises;
                    }
                    (true, false) => {
                        if let Some((e_env, e_vars, e_prems)) = else_state {
                            *env = e_env;
                            *smt_int_vars = e_vars;
                            *smt_premises = e_prems;
                        }
                    }
                    (true, true) => {
                        if !mutated.is_empty() {
                            self.widen_mutated_targets(
                                &mutated,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                            );
                        }
                    }
                    (false, false) => {
                        if !mutated.is_empty() {
                            let mut branch_envs = Vec::with_capacity(2);
                            branch_envs.push(then_env);
                            if let Some((e_env, _, _)) = else_state {
                                branch_envs.push(e_env);
                            } else {
                                branch_envs.push(pre_env);
                            }
                            let mut cond_mut = BTreeSet::new();
                            self.collect_mutated_targets_in_expr(cond, var_types, &mut cond_mut);
                            let phi_ctx = if cond_mut.is_empty() && self.expr_smt_encodable(cond) {
                                Some((cond.as_ref(), then_block, else_branch.as_deref()))
                            } else {
                                None
                            };
                            self.merge_mutated_targets_after_branches(
                                &mutated,
                                &branch_envs,
                                phi_ctx,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                            );
                        }
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_expr(
                    scrutinee,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let st = self.infer_expr_type(scrutinee, var_types);
                self.check_match_exhaustiveness(&st, arms, cur_fn, expr.span);
                // Running fallthrough state across match arms so side effects from a failed
                // earlier arm guard (`pat1 if { x = 2; false } => ...`) are soundly merged
                // before checking subsequent arms!
                let mut fall_env = env.clone();
                let mut fall_smt_vars = smt_int_vars.clone();
                let mut fall_premises = smt_premises.clone();
                let mut mutated = BTreeSet::new();
                let mut branch_envs: Vec<L0Env> = Vec::new();
                for arm in arms {
                    let mut arm_vars = var_types.clone();
                    self.bind_match_arm_types(&st, arm, &mut arm_vars);
                    if let Some(g) = &arm.guard {
                        self.collect_mutated_targets_in_expr(g, &arm_vars, &mut mutated);
                    }
                    self.collect_mutated_targets_in_expr(&arm.body, &arm_vars, &mut mutated);
                    let mut arm_env = fall_env.clone();
                    let mut arm_smt_vars = fall_smt_vars.clone();
                    let mut arm_premises = fall_premises.clone();
                    // Assume type facts for all bound pattern variables (including nested & tuple patterns)
                    let mut bound_names = BTreeSet::new();
                    for p in &arm.patterns {
                        collect_pattern_bindings(p, &mut bound_names);
                    }
                    let arm_scope_span = arm
                        .guard
                        .as_ref()
                        .map(|g| g.span.merge(arm.body.span))
                        .unwrap_or(arm.body.span);
                    let mut arm_scope_vars = BTreeMap::new();
                    for bname in &bound_names {
                        if let Some(bty) = arm_vars.get(bname).cloned() {
                            if let Some(clean) = unshadow_semantic_name(bname) {
                                self.push_semantic_binding_def(arm_scope_span, clean.clone(), arm.span);
                                if let Some(disp) = semantic_display_type(&bty) {
                                    arm_scope_vars.insert(clean, disp);
                                }
                            }
                            self.assume_type_facts(
                                bname,
                                &bty,
                                &mut arm_env,
                                &mut arm_smt_vars,
                                &mut arm_premises,
                            );
                        }
                    }
                    self.push_semantic_scope(arm_scope_span, arm_scope_vars);
                    if let Some(g) = &arm.guard {
                        let mut guard_muts = BTreeSet::new();
                        self.collect_mutated_targets_in_expr(g, &arm_vars, &mut guard_muts);
                        // Keep only targets rooted outside this arm's local pattern bindings
                        guard_muts.retain(|tgt| {
                            !bound_names
                                .iter()
                                .any(|b| crate::l0::key_matches_var(tgt, b))
                        });
                        self.check_expr(
                            g,
                            cur_fn,
                            &mut arm_env,
                            &mut arm_smt_vars,
                            &mut arm_premises,
                            &arm_vars,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        if !guard_muts.is_empty() {
                            let pre_arm_fall = fall_env.clone();
                            let post_guard_env = arm_env.clone();
                            self.merge_mutated_targets_after_branches(
                                &guard_muts,
                                &[pre_arm_fall, post_guard_env],
                                None,
                                &mut fall_env,
                                &mut fall_smt_vars,
                                &mut fall_premises,
                                var_types,
                            );
                        }
                        arm_env.assume_expr(g, None);
                        arm_env.assume_float_expr(g, None);
                        if self.expr_smt_encodable(g) {
                            arm_premises.push((g.clone(), BTreeMap::new()));
                        }
                    }
                    self.check_expr(
                        &arm.body,
                        cur_fn,
                        &mut arm_env,
                        &mut arm_smt_vars,
                        &mut arm_premises,
                        &arm_vars,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    if !expr_always_diverges(&arm.body) {
                        branch_envs.push(arm_env);
                    }
                }
                if !mutated.is_empty() {
                    if branch_envs.is_empty() {
                        self.widen_mutated_targets(
                            &mutated,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                        );
                    } else {
                        // Conservatively include running fallthrough state if match has guards without an unguarded fallback
                        let has_unguarded_catchall = arms.iter().any(|a| {
                            a.guard.is_none()
                                && a.patterns.iter().any(pattern_is_irrefutable)
                        });
                        if !has_unguarded_catchall && arms.iter().any(|a| a.guard.is_some()) {
                            branch_envs.push(fall_env);
                        }
                        self.merge_mutated_targets_after_branches(
                            &mutated,
                            &branch_envs,
                            None,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                        );
                    }
                }
            }
            ExprKind::Block(blk) => {
                let mut b_vars = var_types.clone();
                let mut b_mut = mutable_vars.clone();
                let mut m = active_mutate.clone();
                self.check_block(
                    blk,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &mut b_vars,
                    &mut b_mut,
                    &mut m,
                    saw_return,
                );
            }
            ExprKind::Ident(name) => {
                if !self.cur_shadowed_consts.contains(name) {
                    if let Some((cdecl, _, _)) = self.consts.get(name) {
                        let def_fid = cdecl.span.file_id;
                        self.check_symbol_visible(name, def_fid, expr.span);
                    }
                }
                if !var_types.contains_key(name) {
                    if let Some(cands) = self.fn_overloads.get(name) {
                        let any_vis = cands
                            .iter()
                            .any(|c| self.is_symbol_visible_quiet(name, c.span.file_id, expr.span));
                        if !any_vis {
                            if let Some(pub_c) = cands.iter().find(|c| c.is_pub) {
                                let def_fid = pub_c.span.file_id;
                                self.check_symbol_visible(name, def_fid, expr.span);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_expr_call(
        &mut self,
        expr: &Expr,
        callee: &Expr,
        args: &[CallArg],
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        saw_return: &mut bool,
    ) {
        // Check non-lambda arguments upfront; lambda arguments are checked with bidirectional expected fn types!
        for a in args {
            if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                self.check_expr(
                    &a.value,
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
        }
        let mut lambdas_checked = false;
        match &callee.kind {
            ExprKind::Field { target, field }
                if field == "parse"
                    && matches!(&target.kind, ExprKind::Ident(rname) if self.records.contains_key(rname) && self.resolve_assoc_method_sig(rname, "parse").is_none()) =>
            {
                if let ExprKind::Ident(rname) = &target.kind {
                    if let Some(rec) = self.records.get(rname) {
                        if args.len() != rec.fields.len() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0202".into(),
                                message: format!(
                                    "`{}.parse` expects {} argument(s), found {}",
                                    rname,
                                    rec.fields.len(),
                                    args.len()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::Field { target, field } => {
                let is_enum_ctor = matches!(&target.kind, ExprKind::Ident(ename)
                    if self.enum_variants.contains_key(&format!("{}.{}", ename, field)));
                if is_enum_ctor {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vi) =
                            self.enum_variants.get(&format!("{}.{}", ename, field)).cloned()
                        {
                            self.check_variant_ctor_args(&format!("{}.{}", ename, field), &vi, args, var_types, expr.span);
                        }
                    }
                } else if let ExprKind::GenericInst { expr: inner, type_args } = &target.kind {
                    if let ExprKind::Ident(tname) = &inner.kind {
                        if !var_types.contains_key(tname) && self.is_known_type_name(tname) {
                            let inst_ty = TypeExpr::Named {
                                name: tname.clone(),
                                version: None,
                                args: type_args.clone(),
                                span: inner.span,
                            };
                            self.check_type_bounds(&inst_ty, inner.span);
                            let raw_cands = self.resolve_assoc_method_candidates(tname, field);
                            if !raw_cands.is_empty() {
                                let inst_cands: Vec<FnDecl> = raw_cands
                                    .iter()
                                    .map(|m| self.instantiate_container_method(m, tname, type_args))
                                    .collect();
                                match self.select_overload(
                                    &format!("{}.{}", inst_ty.display_name(), field),
                                    &inst_cands,
                                    false,
                                    &[],
                                    args,
                                    var_types,
                                    expr.span,
                                ) {
                                    Ok(inst0) => {
                                        if let Some(mdecl) = raw_cands.first() {
                                            for (tp, ta) in mdecl.type_params.iter().zip(type_args.iter()) {
                                                if ta.display_name() != "Any" && !self.cur_type_params.contains(&ta.display_name()) {
                                                    if let Some(bounds) = mdecl.type_param_bounds.get(tp) {
                                                        for b in bounds {
                                                            if !self.type_implements(ta, b) {
                                                                self.diagnostics.push(Diagnostic {
                                                                    code: "E0505".into(),
                                                                    message: format!(
                                                                        "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}.{}`",
                                                                        ta.display_name(),
                                                                        b,
                                                                        tp,
                                                                        tname,
                                                                        field
                                                                    ),
                                                                    span: expr.span,
                                                                    notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                                    counterexample: BTreeMap::new(),
                                                                });
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let inst = self.instantiate_assoc_method_from_args(&inst0, args, var_types);
                                        self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                        self.check_method_call_contract(
                                            &format!("{}.{}", inst_ty.display_name(), field),
                                            &inst,
                                            None,
                                            args,
                                            cur_fn,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                            var_types,
                                            mutable_vars,
                                            active_mutate,
                                            expr.span,
                                        );
                                        lambdas_checked = true;
                                    }
                                    Err(diag) => {
                                        self.diagnostics.push(diag);
                                        lambdas_checked = true;
                                    }
                                }
                            } else {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0207".into(),
                                    message: format!(
                                        "unknown associated method `{}` on type `{}`",
                                        field, tname
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                } else if let ExprKind::Ident(tname) = &target.kind {
                    if !var_types.contains_key(tname) && self.is_known_type_name(tname) {
                        if let Some(def_fid) = self.lookup_type_def_file_id(tname) {
                            self.check_symbol_visible(tname, def_fid, target.span);
                        }
                        // Bitfield `from_raw(val)` constructor
                        if field == "from_raw" && self.bitfields.contains_key(tname) {
                            if args.len() != 1 {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0202".into(),
                                    message: format!(
                                        "`{}.from_raw` expects 1 argument, found {}",
                                        tname,
                                        args.len()
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            lambdas_checked = true;
                        } else if let Some(res) = self.resolve_assoc_method_overload(tname, field, &[], args, var_types, expr.span) {
                            match res {
                                Ok(mdecl) => {
                                    let inst = self.instantiate_assoc_method_from_args(&mdecl, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.{}", tname, field),
                                        &inst,
                                        None,
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else {
                            self.diagnostics.push(Diagnostic {
                                code: "E0207".into(),
                                message: format!(
                                    "unknown associated method `{}` on type `{}`",
                                    field, tname
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    } else if !var_types.contains_key(tname)
                        && self
                            .file_visibility
                            .get(if target.span.file_id != 0 {
                                target.span.file_id as usize
                            } else {
                                self.cur_file_id as usize
                            })
                            .is_some_and(|v| v.imported_namespaces.contains_key(tname))
                    {
                        let use_fid = if target.span.file_id != 0 {
                            target.span.file_id
                        } else {
                            self.cur_file_id
                        };
                        let imp_path = self.file_visibility[use_fid as usize]
                            .imported_namespaces
                            .get(tname)
                            .map(|(_, p)| p.clone())
                            .unwrap_or_default();
                        self.diagnostics.push(Diagnostic {
                            code: "E0106".into(),
                            message: format!(
                                "item `{}` not found in module `{}` (`{}`)",
                                field, tname, imp_path
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        lambdas_checked = true;
                    } else {
                        // Receiver method call on variable `target.field(args)` (or callable record field!)
                        self.check_expr(
                            target,
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        let recv_ty = self.infer_expr_type(target, var_types);
                        self.record_semantic_expr_end_type(target.span, &recv_ty);
                        if field == "raw"
                            && matches!(self.resolve_base_type(&recv_ty), TypeExpr::Named { ref name, .. } if self.bitfields.contains_key(name))
                        {
                            if !args.is_empty() {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0202".into(),
                                    message: "bitfield `.raw()` expects 0 arguments".into(),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            lambdas_checked = true;
                        } else if let Some(res) = self.resolve_method_overload(&recv_ty, field, &[], args, var_types, expr.span) {
                            match res {
                                Ok(mdecl) => {
                                    let inst = self.instantiate_method_from_args(&mdecl, true, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.{}", recv_ty.display_name(), field),
                                        &inst,
                                        Some(target),
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else {
                            let raw_fty = self.infer_expr_type(callee, var_types);
                            if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&raw_fty) {
                                self.check_indirect_fn_call(
                                    &format!("{}.{}", recv_ty.display_name(), field),
                                    &params,
                                    args,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    expr.span,
                                );
                                lambdas_checked = true;
                            } else if let Some(res) = self.resolve_method_overload(&raw_fty, "call", &[], args, var_types, expr.span) {
                                match res {
                                    Ok(cm) => {
                                        let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                                        self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                        self.check_method_call_contract(
                                            &format!("{}.call", raw_fty.display_name()),
                                            &inst,
                                            Some(callee),
                                            args,
                                            cur_fn,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                            var_types,
                                            mutable_vars,
                                            active_mutate,
                                            expr.span,
                                        );
                                    }
                                    Err(diag) => self.diagnostics.push(diag),
                                }
                                lambdas_checked = true;
                            } else if recv_ty.display_name() != "Any" {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0207".into(),
                                    message: format!(
                                        "unknown method `{}` on type `{}`",
                                        field,
                                        recv_ty.display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                } else {
                    // Receiver method call on arbitrary expression `(expr).field(args)`
                    self.check_expr(
                        target,
                        cur_fn,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        mutable_vars,
                        active_mutate,
                        saw_return,
                    );
                    let recv_ty = self.infer_expr_type(target, var_types);
                    self.record_semantic_expr_end_type(target.span, &recv_ty);
                    if let Some(res) = self.resolve_method_overload(&recv_ty, field, &[], args, var_types, expr.span) {
                        match res {
                            Ok(mdecl) => {
                                let inst = self.instantiate_method_from_args(&mdecl, true, args, var_types);
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                self.check_method_call_contract(
                                    &format!("{}.{}", recv_ty.display_name(), field),
                                    &inst,
                                    Some(target),
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else {
                        let raw_fty = self.infer_expr_type(callee, var_types);
                        if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&raw_fty) {
                            self.check_indirect_fn_call(
                                &format!("{}.{}", recv_ty.display_name(), field),
                                &params,
                                args,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                expr.span,
                            );
                            lambdas_checked = true;
                        } else if let Some(res) = self.resolve_method_overload(&raw_fty, "call", &[], args, var_types, expr.span) {
                            match res {
                                Ok(cm) => {
                                    let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.call", raw_fty.display_name()),
                                        &inst,
                                        Some(callee),
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else if recv_ty.display_name() != "Any" {
                            self.diagnostics.push(Diagnostic {
                                code: "E0207".into(),
                                message: format!(
                                    "unknown method `{}` on type `{}`",
                                    field,
                                    recv_ty.display_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::GenericInst { expr: inner, type_args } => {
                if let ExprKind::Ident(fname) = &inner.kind {
                    if fname == "refine_cast" && args.len() == 1 {
                        let dst_ty = type_args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                        match self.eval_refinement_cast(
                            &args[0].value,
                            &dst_ty,
                            env,
                            smt_int_vars,
                            smt_premises,
                        ) {
                            CastVerdict::Infallible => {
                                self.infallible_casts.insert(expr.span.start);
                                self.refine_cast_types.insert(expr.span.start, dst_ty.clone());
                                self.proofs.push(ProofRecord {
                                    obligation: format!(
                                        "refine_cast[{}] proved infallible (direct `{}`)",
                                        dst_ty.display_name(),
                                        dst_ty.display_name()
                                    ),
                                    tier: ProofTier::L0Fast,
                                    span: expr.span,
                                });
                            }
                            CastVerdict::Fallible => {
                                self.refine_cast_types.insert(
                                    expr.span.start,
                                    generic_ty("Result", vec![dst_ty, named_ty("Text")]),
                                );
                            }
                            CastVerdict::Disjoint(reason) => {
                                self.refine_cast_types.insert(
                                    expr.span.start,
                                    generic_ty("Result", vec![dst_ty.clone(), named_ty("Text")]),
                                );
                                self.diagnostics.push(Diagnostic {
                                    code: "E0416".into(),
                                    message: format!(
                                        "impossible `refine_cast[{}]`: source and target refinements are provably disjoint",
                                        dst_ty.display_name()
                                    ),
                                    span: expr.span,
                                    notes: vec![reason],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    } else if let Some(res) = self.resolve_fn_overload(fname, type_args, args, var_types, inner.span, expr.span) {
                        match res {
                            Ok(fdecl) => {
                                let mut tsubst = BTreeMap::new();
                                for (tp, ta) in fdecl.type_params.iter().zip(type_args.iter()) {
                                    tsubst.insert(tp.clone(), ta.clone());
                                    if let Some(bounds) = fdecl.type_param_bounds.get(tp) {
                                        for b in bounds {
                                            if !self.type_implements(ta, b) {
                                                self.diagnostics.push(Diagnostic {
                                                    code: "E0505".into(),
                                                    message: format!(
                                                        "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                                        ta.display_name(),
                                                        b,
                                                        tp,
                                                        fname
                                                    ),
                                                    span: expr.span,
                                                    notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                    counterexample: BTreeMap::new(),
                                                });
                                            }
                                        }
                                    }
                                }
                                let mut inst_fn = fdecl.clone();
                                for p in &mut inst_fn.params {
                                    p.ty = subst_type_expr(&p.ty, &tsubst);
                                }
                                if let Some(rt) = &inst_fn.ret_ty {
                                    inst_fn.ret_ty = Some(subst_type_expr(rt, &tsubst));
                                }
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst_fn.clone());
                                self.check_method_call_contract(
                                    fname,
                                    &inst_fn,
                                    None,
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else if !var_types.contains_key(fname) && self.is_known_type_name(fname) {
                        let inst_ty = generic_ty(fname, type_args.clone());
                        self.check_type_bounds(&inst_ty, expr.span);
                        let raw_cands = self.resolve_assoc_method_candidates(fname, "new");
                        if !raw_cands.is_empty() {
                            let inst_cands: Vec<FnDecl> = raw_cands
                                .iter()
                                .map(|m| self.instantiate_container_method(m, fname, type_args))
                                .collect();
                            match self.select_overload(
                                &format!("{}.new", inst_ty.display_name()),
                                &inst_cands,
                                false,
                                &[],
                                args,
                                var_types,
                                expr.span,
                            ) {
                                Ok(inst0) => {
                                    let inst = self.instantiate_assoc_method_from_args(&inst0, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.new", inst_ty.display_name()),
                                        &inst,
                                        None,
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        }
                    }
                } else if let ExprKind::Field { target, field } = &inner.kind {
                    let mut handled_assoc = false;
                    if let ExprKind::Ident(tname) = &target.kind {
                        if !var_types.contains_key(tname) {
                            if let Some(res) = self.resolve_assoc_method_overload(tname, field, type_args, args, var_types, expr.span) {
                                match res {
                                    Ok(mdecl) => {
                                        let mut tsubst = BTreeMap::new();
                                        for (tp, ta) in mdecl.type_params.iter().zip(type_args.iter()) {
                                            tsubst.insert(tp.clone(), ta.clone());
                                            if let Some(bounds) = mdecl.type_param_bounds.get(tp) {
                                                for b in bounds {
                                                    if !self.type_implements(ta, b) {
                                                        self.diagnostics.push(Diagnostic {
                                                            code: "E0505".into(),
                                                            message: format!(
                                                                "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}.{}`",
                                                                ta.display_name(),
                                                                b,
                                                                tp,
                                                                tname,
                                                                field
                                                            ),
                                                            span: expr.span,
                                                            notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                            counterexample: BTreeMap::new(),
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                        let mut pre = mdecl.clone();
                                        for p in &mut pre.params {
                                            p.ty = subst_type_expr(&p.ty, &tsubst);
                                        }
                                        if let Some(rt) = &pre.ret_ty {
                                            pre.ret_ty = Some(subst_type_expr(rt, &tsubst));
                                        }
                                        pre.type_params.retain(|tp| !tsubst.contains_key(tp));
                                        let inst = self.instantiate_assoc_method_from_args(&pre, args, var_types);
                                        self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                        self.check_method_call_contract(
                                            &format!("{}.{}", tname, field),
                                            &inst,
                                            None,
                                            args,
                                            cur_fn,
                                            env,
                                            smt_int_vars,
                                            smt_premises,
                                            var_types,
                                            mutable_vars,
                                            active_mutate,
                                            expr.span,
                                        );
                                    }
                                    Err(diag) => self.diagnostics.push(diag),
                                }
                                lambdas_checked = true;
                                handled_assoc = true;
                            }
                        }
                    }
                    if !handled_assoc {
                        self.check_expr(
                            target,
                            cur_fn,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            mutable_vars,
                            active_mutate,
                            saw_return,
                        );
                        let recv_ty = self.infer_expr_type(target, var_types);
                        self.record_semantic_expr_end_type(target.span, &recv_ty);
                        if let Some(res) = self.resolve_method_overload(&recv_ty, field, type_args, args, var_types, expr.span) {
                            match res {
                                Ok(mdecl) => {
                                    let mut tsubst = BTreeMap::new();
                                    for (tp, ta) in mdecl.type_params.iter().zip(type_args.iter()) {
                                        tsubst.insert(tp.clone(), ta.clone());
                                        if let Some(bounds) = mdecl.type_param_bounds.get(tp) {
                                            for b in bounds {
                                                if !self.type_implements(ta, b) {
                                                    self.diagnostics.push(Diagnostic {
                                                        code: "E0505".into(),
                                                        message: format!(
                                                            "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}.{}`",
                                                            ta.display_name(),
                                                            b,
                                                            tp,
                                                            recv_ty.display_name(),
                                                            field
                                                        ),
                                                        span: expr.span,
                                                        notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                                        counterexample: BTreeMap::new(),
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    let mut pre = mdecl.clone();
                                    for p in &mut pre.params {
                                        p.ty = subst_type_expr(&p.ty, &tsubst);
                                    }
                                    if let Some(rt) = &pre.ret_ty {
                                        pre.ret_ty = Some(subst_type_expr(rt, &tsubst));
                                    }
                                    pre.type_params.retain(|tp| !tsubst.contains_key(tp));
                                    let inst = self.instantiate_method_from_args(&pre, true, args, var_types);
                                    self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                    self.check_method_call_contract(
                                        &format!("{}.{}", recv_ty.display_name(), field),
                                        &inst,
                                        Some(target),
                                        args,
                                        cur_fn,
                                        env,
                                        smt_int_vars,
                                        smt_premises,
                                        var_types,
                                        mutable_vars,
                                        active_mutate,
                                        expr.span,
                                    );
                                }
                                Err(diag) => self.diagnostics.push(diag),
                            }
                            lambdas_checked = true;
                        } else if recv_ty.display_name() != "Any" {
                            self.diagnostics.push(Diagnostic {
                                code: "E0207".into(),
                                message: format!(
                                    "unknown method `{}` on type `{}`",
                                    field,
                                    recv_ty.display_name()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
            ExprKind::Ident(fname) => {
                if let Some(vty) = var_types.get(fname).cloned() {
                    if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&vty) {
                        self.check_indirect_fn_call(
                            fname,
                            &params,
                            args,
                            env,
                            smt_int_vars,
                            smt_premises,
                            var_types,
                            expr.span,
                        );
                        lambdas_checked = true;
                    } else if let Some(res) = self.resolve_method_overload(&vty, "call", &[], args, var_types, expr.span) {
                        match res {
                            Ok(cm) => {
                                let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                self.check_method_call_contract(
                                    &format!("{}.call", vty.display_name()),
                                    &inst,
                                    Some(callee),
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else if let Some(res) = self.resolve_fn_overload(fname, &[], args, var_types, callee.span, expr.span) {
                        match res {
                            Ok(fdecl) => {
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), fdecl.clone());
                                self.check_direct_fn_call(
                                    fname,
                                    &fdecl,
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else {
                        self.diagnostics.push(Diagnostic {
                            code: "E0201".into(),
                            message: format!(
                                "`{}` of type `{}` is not callable",
                                fname,
                                vty.display_name()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                } else if let Some(res) = self.resolve_fn_overload(fname, &[], args, var_types, callee.span, expr.span) {
                    let is_overloaded = self.fn_overloads.get(fname).is_some_and(|v| v.len() > 1);
                    match res {
                        Ok(fdecl) => {
                            self.cur_resolved_calls.insert((expr.span.start, expr.span.end), fdecl.clone());
                            if is_overloaded {
                                if fdecl.is_async && !cur_fn.is_async {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0601".into(),
                                        message: format!(
                                            "async effect violation: `{}` is `async` and cannot be called directly from sync fn `{}`",
                                            fname, cur_fn.name
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("use `await {}(...)` inside an `async fn` or `block_on({}(...))`", fname, fname)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                                if cur_fn.is_pure {
                                    let eff_params = fdecl.effect_params();
                                    let decl_effs = fdecl.declared_effects();
                                    let is_effect_poly_pure = !eff_params.is_empty()
                                        && decl_effs.iter().all(|e| e == "pure" || eff_params.contains(e));
                                    let has_impure_decl = decl_effs
                                        .iter()
                                        .any(|e| matches!(e.as_str(), "io" | "net" | "db" | "async"));
                                    if has_impure_decl || (!fdecl.is_pure && !is_effect_poly_pure) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0610".into(),
                                            message: format!(
                                                "purity violation: `pure fn {}` cannot call non-pure function `{}`",
                                                cur_fn.name, fname
                                            ),
                                            span: expr.span,
                                            notes: vec![],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                                if cur_fn.attrs.iter().any(|a| a.name == "mem.no_heap")
                                    && !fdecl.attrs.iter().any(|a| a.name == "mem.no_heap")
                                {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0701".into(),
                                        message: format!(
                                            "`@mem.no_heap` contract violated in `{}`: callee `{}` is not annotated `@mem.no_heap`",
                                            cur_fn.name, fname
                                        ),
                                        span: expr.span,
                                        notes: vec![format!("annotate `{}` with `@mem.no_heap` to call it from a no-alloc hot path", fname)],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            if fdecl.is_unsafe && !self.in_unsafe {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0800".into(),
                                    message: format!(
                                        "calling `unsafe fn {}` requires an `unsafe` block or `unsafe fn`",
                                        fname
                                    ),
                                    span: expr.span,
                                    notes: vec!["wrap the call in `unsafe { ... }`".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            if !self.same_package(self.cur_file_id, fdecl.span.file_id)
                                && !fdecl.is_pub
                                && !fdecl.name.starts_with("__")
                            {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0105".into(),
                                    message: format!(
                                        "private function `{}` cannot be accessed outside its defining package",
                                        fname
                                    ),
                                    span: expr.span,
                                    notes: vec![format!("mark `pub fn {}` to export it", fname)],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            if self.cur_file_id != 0
                                && !self.test_file_ids.contains(&self.cur_file_id)
                                && self.test_file_ids.contains(&fdecl.span.file_id)
                            {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0107".into(),
                                    message: format!(
                                        "production code cannot depend on test-only function `{}`",
                                        fname
                                    ),
                                    span: expr.span,
                                    notes: vec!["move shared helpers out of `*_test.taut` into a production file".into()],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            // MVS Send thread-safety boundary check on `thread_start` / `sched.spawn` / `spawn_async_int`
                            let base_fn = strip_pkg_prefix(fname);
                            let is_concurrent_spawn_fn = matches!(
                                base_fn,
                                "thread_start" | "spawn_async_int"
                            ) || (base_fn == "spawn"
                                && fdecl.params.first().is_some_and(|p| {
                                    matches!(self.resolve_base_type(&p.ty), TypeExpr::Fn { .. })
                                }));
                            if is_concurrent_spawn_fn {
                                if let Some(arg0) = args.first() {
                                    self.check_spawn_closure_send(&arg0.value, base_fn, var_types);
                                }
                            }
                            self.check_direct_fn_call(
                                fname,
                                &fdecl,
                                args,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                expr.span,
                            );
                        }
                        Err(diag) => self.diagnostics.push(diag),
                    }
                    lambdas_checked = true;
                } else if let Some(ef) = self.extern_fns.get(fname).cloned() {
                    if !self.in_unsafe {
                        self.diagnostics.push(Diagnostic {
                            code: "E0800".into(),
                            message: format!(
                                "calling `extern \"{}\"` function `{}` requires an `unsafe` block",
                                ef.abi, fname
                            ),
                            span: expr.span,
                            notes: vec!["wrap C FFI calls in `unsafe { ... }`".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    let arity_ok = if ef.is_variadic {
                        args.len() >= ef.params.len()
                    } else {
                        args.len() == ef.params.len()
                    };
                    if !arity_ok {
                        self.diagnostics.push(Diagnostic {
                            code: "E0202".into(),
                            message: format!(
                                "extern function `{}` expects {} argument(s), found {}",
                                fname,
                                ef.params.len(),
                                args.len()
                            ),
                            span: expr.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    for (p, a) in ef.params.iter().zip(args.iter()) {
                        let actual = self.infer_expr_type_expected(&a.value, Some(&p.ty), var_types);
                        if !self.types_compatible(&p.ty, &actual) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "extern `{}` argument `{}` expects `{}`, found `{}`",
                                    fname,
                                    p.name,
                                    p.ty.display_name(),
                                    actual.display_name()
                                ),
                                span: a.value.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    lambdas_checked = true;
                } else if let Some(vi) = self.enum_variants.get(fname).cloned() {
                    self.check_variant_ctor_args(fname, &vi, args, var_types, expr.span);
                } else if let Some(b) = lookup_builtin(fname) {
                    if fname == "thread_spawn" || fname == "task_spawn" {
                        if let Some(arg0) = args.first() {
                            self.check_spawn_closure_send(&arg0.value, fname, var_types);
                        }
                    }
                    if is_unsafe_builtin(fname) && !self.in_unsafe {
                        self.diagnostics.push(Diagnostic {
                            code: "E0800".into(),
                            message: format!(
                                "calling unsafe memory/pointer builtin `{}` requires an `unsafe` block",
                                fname
                            ),
                            span: expr.span,
                            notes: vec!["wrap raw pointer/memory calls in `unsafe { ... }`".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if fname == "c_fn_ptr" && args.len() == 1 {
                        match &args[0].value.kind {
                            ExprKind::Ident(target_fn) => {
                                if let Some(fdecl) = self.all_fns.get(target_fn) {
                                    if !fdecl.type_params.is_empty()
                                        || fdecl.is_async
                                        || fdecl.params.iter().any(|p| p.is_inout)
                                    {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0801".into(),
                                            message: format!(
                                                "`c_fn_ptr({})` requires a concrete synchronous function without `inout` parameters",
                                                target_fn
                                            ),
                                            span: args[0].value.span,
                                            notes: vec![],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                } else {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0801".into(),
                                        message: format!(
                                            "`c_fn_ptr` target `{}` is not a top-level function",
                                            target_fn
                                        ),
                                        span: args[0].value.span,
                                        notes: vec!["pass the name of a top-level `fn` (capturing closures cannot be converted to C function pointers)".into()],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            _ => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0801".into(),
                                    message: "`c_fn_ptr` expects a top-level function identifier".into(),
                                    span: args[0].value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if fname == "offset_of" && args.len() == 2 {
                        match (&args[0].value.kind, &args[1].value.kind) {
                            (ExprKind::Ident(tname), ExprKind::Str(field_name)) => {
                                if self.layout.offset_of(tname, field_name).is_none() {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0206".into(),
                                        message: format!(
                                            "unknown field `{}` on type `{}` in `offset_of`",
                                            field_name, tname
                                        ),
                                        span: expr.span,
                                        notes: vec![],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                            _ => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: "`offset_of` expects `(TypeName, \"field_name\")`".into(),
                                    span: expr.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                    if fname == "push" && args.len() == 2 {
                        let list_ty = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name: ln, args: la, .. } = list_ty {
                            if ln == "List" && la.len() == 1 {
                                let item_ty = self.infer_expr_type(&args[1].value, var_types);
                                if let TypeExpr::Dyn { interface, .. } = &la[0] {
                                    if !self.type_implements(&item_ty, interface) {
                                        self.diagnostics.push(Diagnostic {
                                            code: "E0505".into(),
                                            message: format!(
                                                "cannot push `{}` into `List[dyn {}]`: `{}` does not implement `{}`",
                                                item_ty.display_name(),
                                                interface,
                                                item_ty.display_name(),
                                                interface
                                            ),
                                            span: args[1].value.span,
                                            notes: vec![format!("add `impl {} for {} {{ ... }}`", interface, item_ty.display_name())],
                                            counterexample: BTreeMap::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if fname == "print" {
                        if args.is_empty() {
                            self.diagnostics.push(Diagnostic {
                                code: "E0202".into(),
                                message: "builtin `print` expects at least 1 argument, found 0".into(),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        for a in args {
                            if let Some(ref k) = a.name {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0202".into(),
                                    message: format!("unknown named argument `{}` for builtin `print`", k),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                            let actual = self.infer_expr_type(&a.value, var_types);
                            let base = self.resolve_base_type(&actual);
                            let supported = match &base {
                                TypeExpr::Named { name, args: ta, .. } if ta.is_empty() => {
                                    name == "Any"
                                        || name == "Bool"
                                        || name == "Text"
                                        || ScalarKind::from_name(name).is_some()
                                        || self.cur_type_params.contains(name)
                                }
                                _ => false,
                            };
                            if !supported {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "builtin `print` expects `Int`, `Float`, `Bool`, or `Text`, found `{}`",
                                        actual.display_name()
                                    ),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    } else {
                        if args.len() != b.arity {
                            self.diagnostics.push(Diagnostic {
                                code: "E0202".into(),
                                message: format!(
                                    "builtin `{}` expects {} argument(s), found {}",
                                    fname,
                                    b.arity,
                                    args.len()
                                ),
                                span: expr.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        for (pt, a) in b.param_types.iter().zip(args.iter()) {
                            let expected = named_ty(pt);
                            let actual =
                                self.infer_expr_type_expected(&a.value, Some(&expected), var_types);
                            if !self.types_compatible(&expected, &actual) {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0205".into(),
                                    message: format!(
                                        "builtin `{}` argument expects `{}`, found `{}`",
                                        fname,
                                        pt,
                                        actual.display_name()
                                    ),
                                    span: a.value.span,
                                    notes: vec![],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                } else if self.is_known_type_name(fname) {
                    if let Some(def_fid) = self.lookup_type_def_file_id(fname) {
                        self.check_symbol_visible(fname, def_fid, callee.span);
                    }
                    if let Some(res) = self.resolve_assoc_method_overload(fname, "new", &[], args, var_types, expr.span) {
                        match res {
                            Ok(mdecl) => {
                                let inst = self.instantiate_assoc_method_from_args(&mdecl, args, var_types);
                                self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                                self.check_method_call_contract(
                                    &format!("{}.new", fname),
                                    &inst,
                                    None,
                                    args,
                                    cur_fn,
                                    env,
                                    smt_int_vars,
                                    smt_premises,
                                    var_types,
                                    mutable_vars,
                                    active_mutate,
                                    expr.span,
                                );
                            }
                            Err(diag) => self.diagnostics.push(diag),
                        }
                        lambdas_checked = true;
                    } else {
                        self.diagnostics.push(Diagnostic {
                            code: "E0201".into(),
                            message: format!(
                                "type `{}` is not directly callable (no associated `new` method)",
                                fname
                            ),
                            span: expr.span,
                            notes: vec![format!("define `impl {} {{ pub fn new(...) {} }}` or use record literal `{} {{ ... }}`", fname, fname, fname)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                } else if let Some(hidden_fid) = self
                    .fn_overloads
                    .get(fname)
                    .and_then(|cs| cs.iter().find(|c| c.is_pub).or_else(|| cs.first()))
                    .map(|c| c.span.file_id)
                {
                    self.check_symbol_visible(fname, hidden_fid, callee.span);
                } else {
                    self.diagnostics.push(Diagnostic {
                        code: "E0201".into(),
                        message: format!("call to undefined function `{}`", fname),
                        span: expr.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
            _ => {
                self.check_expr(
                    callee,
                    cur_fn,
                    env,
                    smt_int_vars,
                    smt_premises,
                    var_types,
                    mutable_vars,
                    active_mutate,
                    saw_return,
                );
                let raw_cty = self.infer_expr_type(callee, var_types);
                if let TypeExpr::Fn { params, .. } = self.resolve_base_type(&raw_cty) {
                    self.check_indirect_fn_call(
                        "<fn>",
                        &params,
                        args,
                        env,
                        smt_int_vars,
                        smt_premises,
                        var_types,
                        expr.span,
                    );
                    lambdas_checked = true;
                } else if let Some(res) = self.resolve_method_overload(&raw_cty, "call", &[], args, var_types, expr.span) {
                    match res {
                        Ok(cm) => {
                            let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                            self.cur_resolved_calls.insert((expr.span.start, expr.span.end), inst.clone());
                            self.check_method_call_contract(
                                &format!("{}.call", raw_cty.display_name()),
                                &inst,
                                Some(callee),
                                args,
                                cur_fn,
                                env,
                                smt_int_vars,
                                smt_premises,
                                var_types,
                                mutable_vars,
                                active_mutate,
                                expr.span,
                            );
                        }
                        Err(diag) => self.diagnostics.push(diag),
                    }
                    lambdas_checked = true;
                }
            }
        }
        if !lambdas_checked {
            for a in args {
                if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                    self.check_lambda(
                        params,
                        ret_ty.as_ref(),
                        body,
                        None,
                        var_types,
                        a.value.span,
                    );
                }
            }
        }
    }

    pub(super) fn finite_constructors_for_type(&self, ty: &TypeExpr) -> Option<Vec<(String, Vec<TypeExpr>)>> {
        let base = self.resolve_base_type(ty);
        match &base {
            TypeExpr::Named { name: tname, .. } => {
                if tname == "Option" {
                    Some(vec![
                        (
                            "Some".into(),
                            self.resolve_variant_payload_tys(&base, "Some"),
                        ),
                        ("None".into(), vec![]),
                    ])
                } else if tname == "Result" {
                    Some(vec![
                        ("Ok".into(), self.resolve_variant_payload_tys(&base, "Ok")),
                        ("Err".into(), self.resolve_variant_payload_tys(&base, "Err")),
                    ])
                } else if tname == "Bool" {
                    Some(vec![("true".into(), vec![]), ("false".into(), vec![])])
                } else if let Some(ed) = self.enums.get(tname) {
                    Some(
                        ed.variants
                            .iter()
                            .map(|v| {
                                (
                                    v.name.clone(),
                                    self.resolve_variant_payload_tys(&base, &v.name),
                                )
                            })
                            .collect(),
                    )
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(super) fn type_has_finite_structure(&self, ty: &TypeExpr) -> bool {
        let base = self.resolve_base_type(ty);
        match &base {
            TypeExpr::Tuple(elems, _) => elems.iter().any(|e| self.type_has_finite_structure(e)),
            _ => self.finite_constructors_for_type(&base).is_some(),
        }
    }

    pub(super) fn pat_is_wildcard_for_exhaustiveness(&self, pat: &Pattern) -> bool {
        match pat {
            Pattern::Wildcard(_) => true,
            Pattern::Ident(s, _) => s != "None" && !self.enum_variants.contains_key(s),
            _ => false,
        }
    }

    /// Maranget-style recursive pattern-matrix witness finder for tuples, nested tuples,
    /// enums, Option, Result, Bool, and payload variants. Returns up to `max_witnesses`
    /// concrete missing pattern vectors (one string per column in `tys`).
    pub(super) fn find_missing_pattern_rows(
        &self,
        tys: &[TypeExpr],
        rows: &[Vec<Pattern>],
        max_witnesses: usize,
        depth: usize,
    ) -> Vec<Vec<String>> {
        if max_witnesses == 0 || depth > 12 {
            return Vec::new();
        }
        if tys.is_empty() {
            return if rows.is_empty() {
                vec![Vec::new()]
            } else {
                Vec::new()
            };
        }
        if rows.is_empty() {
            return vec![vec!["_".into(); tys.len()]];
        }
        let head_ty = self.resolve_base_type(&tys[0]);
        let tail_tys = &tys[1..];
        let wild = Pattern::Wildcard(Span::default());

        // Case 1: Tuple column — unpack tuple elements into leading columns and re-wrap witnesses.
        if let TypeExpr::Tuple(elem_tys, _) = &head_ty {
            let k = elem_tys.len();
            let mut sub_tys = Vec::with_capacity(k + tail_tys.len());
            sub_tys.extend(elem_tys.iter().cloned());
            sub_tys.extend(tail_tys.iter().cloned());

            let mut sub_rows = Vec::with_capacity(rows.len());
            for row in rows {
                let mut nr = Vec::with_capacity(k + row.len().saturating_sub(1));
                match &row[0] {
                    Pattern::Tuple(ps, _) if ps.len() == k => {
                        nr.extend(ps.iter().cloned());
                    }
                    p if self.pat_is_wildcard_for_exhaustiveness(p) => {
                        for _ in 0..k {
                            nr.push(wild.clone());
                        }
                    }
                    _ => continue,
                }
                nr.extend(row[1..].iter().cloned());
                sub_rows.push(nr);
            }
            let sub_missing =
                self.find_missing_pattern_rows(&sub_tys, &sub_rows, max_witnesses, depth + 1);
            return sub_missing
                .into_iter()
                .map(|mut w| {
                    let rest = w.split_off(k);
                    let tup = format!("({})", w.join(", "));
                    let mut out = Vec::with_capacity(1 + rest.len());
                    out.push(tup);
                    out.extend(rest);
                    out
                })
                .collect();
        }

        // Case 2: Finite enum / Option / Result / Bool column — specialize per constructor.
        if let Some(ctors) = self.finite_constructors_for_type(&head_ty) {
            let is_bool = matches!(&head_ty, TypeExpr::Named { name, .. } if name == "Bool");
            let mut missing = Vec::new();
            for (cname, payload_tys) in ctors {
                if missing.len() >= max_witnesses {
                    break;
                }
                let arity = payload_tys.len();
                let mut sub_tys = Vec::with_capacity(arity + tail_tys.len());
                sub_tys.extend(payload_tys.iter().cloned());
                sub_tys.extend(tail_tys.iter().cloned());

                let mut sub_rows = Vec::new();
                for row in rows {
                    let p0 = &row[0];
                    if self.pat_is_wildcard_for_exhaustiveness(p0) {
                        let mut nr = vec![wild.clone(); arity];
                        nr.extend(row[1..].iter().cloned());
                        sub_rows.push(nr);
                        continue;
                    }
                    if is_bool {
                        if let Pattern::Bool(b, _) = p0 {
                            if (*b && cname == "true") || (!*b && cname == "false") {
                                sub_rows.push(row[1..].to_vec());
                            }
                        }
                        continue;
                    }
                    match p0 {
                        Pattern::Variant { name, binding, .. } => {
                            let short = name.rsplit('.').next().unwrap_or(name);
                            if short == cname {
                                let mut nr = Vec::with_capacity(arity + row.len().saturating_sub(1));
                                if arity == 1 {
                                    if let Some(bn) = binding {
                                        nr.push(Pattern::Ident(bn.clone(), Span::default()));
                                    } else {
                                        nr.push(wild.clone());
                                    }
                                } else {
                                    for _ in 0..arity {
                                        nr.push(wild.clone());
                                    }
                                }
                                nr.extend(row[1..].iter().cloned());
                                sub_rows.push(nr);
                            }
                        }
                        Pattern::VariantMulti { name, patterns, .. } => {
                            let short = name.rsplit('.').next().unwrap_or(name);
                            if short == cname && patterns.len() == arity {
                                let mut nr = Vec::with_capacity(arity + row.len().saturating_sub(1));
                                nr.extend(patterns.iter().cloned());
                                nr.extend(row[1..].iter().cloned());
                                sub_rows.push(nr);
                            }
                        }
                        Pattern::Ident(s, _) if s == &cname => {
                            let mut nr = vec![wild.clone(); arity];
                            nr.extend(row[1..].iter().cloned());
                            sub_rows.push(nr);
                        }
                        _ => {}
                    }
                }

                let rem = max_witnesses - missing.len();
                let sub_missing =
                    self.find_missing_pattern_rows(&sub_tys, &sub_rows, rem, depth + 1);
                for mut w in sub_missing {
                    let rest = w.split_off(arity);
                    let head_str = if arity == 0 {
                        cname.clone()
                    } else {
                        format!("{}({})", cname, w.join(", "))
                    };
                    let mut out = Vec::with_capacity(1 + rest.len());
                    out.push(head_str);
                    out.extend(rest);
                    missing.push(out);
                }
            }
            return missing;
        }

        // Case 3: Infinite domain (Int, Text, Float, Record, etc.) — default matrix of wildcard rows.
        let default_rows: Vec<Vec<Pattern>> = rows
            .iter()
            .filter(|r| self.pat_is_wildcard_for_exhaustiveness(&r[0]))
            .map(|r| r[1..].to_vec())
            .collect();
        let sub_missing =
            self.find_missing_pattern_rows(tail_tys, &default_rows, max_witnesses, depth + 1);
        sub_missing
            .into_iter()
            .map(|rest| {
                let mut out = Vec::with_capacity(1 + rest.len());
                out.push("_".into());
                out.extend(rest);
                out
            })
            .collect()
    }

    pub(super) fn check_match_exhaustiveness(
        &mut self,
        scrutinee_ty: &TypeExpr,
        arms: &[MatchArm],
        cur_fn: &FnDecl,
        span: Span,
    ) {
        let base = self.resolve_base_type(scrutinee_ty);
        if !self.type_has_finite_structure(&base) {
            return;
        }

        let strict_match = cur_fn.attrs.iter().any(|a| a.name == "verify.strict_match");
        if strict_match {
            for arm in arms {
                if arm.guard.is_none()
                    && arm
                        .patterns
                        .iter()
                        .any(|p| self.pat_is_wildcard_for_exhaustiveness(p))
                {
                    self.diagnostics.push(Diagnostic {
                        code: "E0302".into(),
                        message: format!(
                            "`@verify.strict_match` forbids catch-all wildcard pattern on `{}`: enumerate all cases explicitly",
                            base.display_name()
                        ),
                        span: arm.span,
                        notes: vec![
                            "remove the catch-all `_` arm or remove `@verify.strict_match` if a fallback policy is intended".into(),
                        ],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }

        let unguarded_rows: Vec<Vec<Pattern>> = arms
            .iter()
            .filter(|a| a.guard.is_none())
            .flat_map(|a| a.patterns.iter())
            .map(|p| vec![p.clone()])
            .collect();

        let missing = self.find_missing_pattern_rows(&[base.clone()], &unguarded_rows, 16, 0);
        if missing.is_empty() {
            self.proofs.push(ProofRecord {
                obligation: format!("exhaustive match on `{}`", base.display_name()),
                tier: ProofTier::L0Fast,
                span,
            });
        } else {
            let formatted: Vec<String> = missing
                .into_iter()
                .filter_map(|mut row| row.pop())
                .collect();
            self.diagnostics.push(Diagnostic {
                code: "E0301".into(),
                message: format!(
                    "non-exhaustive `match` on `{}`: missing pattern(s) {}",
                    base.display_name(),
                    formatted.join(", ")
                ),
                span,
                notes: vec!["handle all variants explicitly or add a wildcard `_ => ...` arm".into()],
                counterexample: BTreeMap::new(),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_predicate_obligation(
        &mut self,
        pred: &Expr,
        self_val_expr: Option<&Expr>,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        context: &str,
        fail_code: &str,
        unknown_code: &str,
        span: Span,
    ) {
        let mut check_env = env.clone();
        let val_sym = self.alloc_val_symbol();
        let self_var_name = if let Some(se) = self_val_expr {
            check_env.remove_var_and_fields(&val_sym);
            let abs = env.eval_abs_int(se, None);
            check_env.set_int(val_sym.clone(), abs);
            if let Some(sk) = env.expr_float_scalar(se, None) {
                check_env.float_precisions.insert(val_sym.clone(), sk);
            }
            if let Some((lo, hi)) = env.eval_abs_float(se, None) {
                check_env.floats.insert(val_sym.clone(), (lo, hi));
            }
            if env.eval_is_finite(se, None) {
                check_env.finite_floats.insert(val_sym.clone());
            }
            Some(val_sym.as_str())
        } else {
            None
        };

        match check_env.check_predicate(pred, self_var_name) {
            L0Result::Proved => {
                self.proofs.push(ProofRecord {
                    obligation: context.to_string(),
                    tier: ProofTier::L0Fast,
                    span,
                });
            }
            L0Result::Disproved(reason) => {
                self.diagnostics.push(Diagnostic {
                    code: fail_code.into(),
                    message: format!("{} violated", context),
                    span,
                    notes: vec![reason],
                    counterexample: BTreeMap::new(),
                });
            }
            L0Result::Unknown => {
                let mut q = self.new_smt_query();
                self.declare_query_vars(&mut q, smt_int_vars);
                let mut subst = BTreeMap::new();
                if let Some(se) = self_val_expr {
                    let fvars = q.float_var_sorts();
                    let ffns = q.float_fn_sorts();
                    match crate::smt::expr_float_sort_with_aliases(
                        se,
                        &BTreeMap::new(),
                        &fvars,
                        &ffns,
                        &self.type_aliases,
                        Some(crate::smt::SmtSort::Float64),
                    ) {
                        Some(crate::smt::SmtSort::Float32) => q.declare_f32(val_sym.clone()),
                        Some(crate::smt::SmtSort::Float64 | crate::smt::SmtSort::Real) => {
                            q.declare_f64(val_sym.clone());
                        }
                        _ => {
                            let is_bool = matches!(&se.kind, ExprKind::Bool(_))
                                || matches!(&se.kind, ExprKind::Ident(n) if self.cur_bool_vars.contains(n));
                            if is_bool {
                                q.declare_bool(val_sym.clone());
                            } else {
                                q.declare_int(val_sym.clone());
                            }
                        }
                    }
                    subst.insert("self".into(), val_sym.clone());
                    if q.add_binding_eq(&val_sym, se, &BTreeMap::new()).is_err() {
                        self.diagnostics.push(Diagnostic {
                            code: unknown_code.into(),
                            message: format!("unproved {} (Fail-Closed)", context),
                            span,
                            notes: vec!["expression outside supported SMT fragment".into()],
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                }
                for (p, s) in smt_premises {
                    let _ = q.add_premise_expr(p, s);
                }
                if let Err(e) = q.set_goal_expr(pred, &subst) {
                    self.diagnostics.push(Diagnostic {
                        code: unknown_code.into(),
                        message: format!("unproved {} (Fail-Closed)", context),
                        span,
                        notes: vec![e],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                match q.solve() {
                    SmtOutcome::Proved => self.proofs.push(ProofRecord {
                        obligation: context.to_string(),
                        tier: ProofTier::L1Smt,
                        span,
                    }),
                    SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                        code: fail_code.into(),
                        message: format!("{} may be violated", context),
                        span,
                        notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                        counterexample: ce,
                    }),
                    SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                        code: unknown_code.into(),
                        message: format!("unproved {} (Fail-Closed)", context),
                        span,
                        notes: vec![msg],
                        counterexample: BTreeMap::new(),
                    }),
                }
            }
        }
    }

    pub(super) fn check_record_construction(
        &mut self,
        rec: &RecordDecl,
        provided: &[(String, Expr)],
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        span: Span,
    ) {
        let mut local_env = env.clone();
        let mut local_vars = smt_int_vars.clone();
        let mut local_premises = smt_premises.to_vec();
        let mut field_exprs: BTreeMap<String, Expr> = BTreeMap::new();

        for (fname, fexpr) in provided {
            field_exprs.insert(fname.clone(), fexpr.clone());
        }

        for f in &rec.fields {
            let Some(val_expr) = field_exprs.get(&f.name) else {
                continue;
            };
            let abs = local_env.eval_abs_int(val_expr, None);
            local_env.set_int(f.name.clone(), abs);
            if let ExprKind::Ident(vname) = &val_expr.kind {
                let extra: Vec<String> = local_env
                    .proved_calls
                    .iter()
                    .filter_map(|c| {
                        let pat = format!("({})", vname);
                        if c.ends_with(&pat) {
                            Some(format!("{}({})", &c[..c.len() - pat.len()], f.name))
                        } else {
                            None
                        }
                    })
                    .collect();
                for e in extra {
                    local_env.proved_calls.insert(e);
                }
            }
            local_vars.insert(f.name.clone());
            let eq = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Eq,
                    left: Box::new(Expr {
                        kind: ExprKind::Ident(f.name.clone()),
                        span: val_expr.span,
                    }),
                    right: Box::new(val_expr.clone()),
                },
                span: val_expr.span,
            };
            local_premises.push((eq, BTreeMap::new()));
            // Propagate list/text length equality (`len(field) == len(val_var)`) for record invariants
            if matches!(
                self.resolve_base_type(&f.ty),
                TypeExpr::Named { ref name, .. } if name == "List" || name == "Text" || name == "Bytes"
            ) {
                let mk_len = |arg: Expr| Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(Expr {
                            kind: ExprKind::Ident("len".into()),
                            span: val_expr.span,
                        }),
                        args: vec![CallArg {
                            name: None,
                            value: arg,
                        }],
                    },
                    span: val_expr.span,
                };
                if let Some(src_var) = expr_simple_path(val_expr) {
                    let src_len = format!("len({})", src_var);
                    let dst_len = format!("len({})", f.name);
                    if src_len != dst_len {
                        local_env.set_int(dst_len.clone(), local_env.get_int(&src_len));
                        local_env.diffs.insert((dst_len.clone(), src_len.clone()), 0);
                        local_env.diffs.insert((src_len.clone(), dst_len.clone()), 0);
                        let src_lk = format!("__len__{}", src_var.replace('.', "__"));
                        let dst_lk = format!("__len__{}", f.name);
                        local_env.set_int(dst_lk, local_env.get_int(&src_lk));
                        local_premises.push((
                            Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Eq,
                                    left: Box::new(mk_len(Expr {
                                        kind: ExprKind::Ident(f.name.clone()),
                                        span: val_expr.span,
                                    })),
                                    right: Box::new(mk_len(val_expr.clone())),
                                },
                                span: val_expr.span,
                            },
                            BTreeMap::new(),
                        ));
                    }
                } else if let ExprKind::List(elems) = &val_expr.kind {
                    let n = elems.len() as i64;
                    local_env.set_int(format!("len({})", f.name), AbsInt::exact(n as i128));
                    local_env.set_int(format!("__len__{}", f.name), AbsInt::exact(n as i128));
                    local_premises.push((
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Eq,
                                left: Box::new(mk_len(Expr {
                                    kind: ExprKind::Ident(f.name.clone()),
                                    span: val_expr.span,
                                })),
                                right: Box::new(Expr { kind: ExprKind::Int(n), span: val_expr.span }),
                            },
                            span: val_expr.span,
                        },
                        BTreeMap::new(),
                    ));
                } else if let ExprKind::Call { callee, args } = &val_expr.kind {
                    if let ExprKind::Ident(cn) = &callee.kind {
                        if cn == "list_filled" && args.len() == 2 && self.expr_smt_encodable(&args[0].value) {
                            let n_expr = &args[0].value;
                            let n_abs = local_env.eval_abs_int(n_expr, None);
                            let fl_min = n_abs.interval.min.max(0);
                            let fl_max = n_abs.interval.max.max(0);
                            local_env.set_int(
                                format!("__len__{}", f.name),
                                AbsInt::top().refine_interval(Interval { min: fl_min, max: fl_max }),
                            );
                            let rhs_len = if n_abs.interval.min >= 0 {
                                n_expr.clone()
                            } else {
                                Expr {
                                    kind: ExprKind::If {
                                        cond: Box::new(Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::Ge,
                                                left: Box::new(n_expr.clone()),
                                                right: Box::new(Expr { kind: ExprKind::Int(0), span: val_expr.span }),
                                            },
                                            span: val_expr.span,
                                        }),
                                        then_block: Block {
                                            stmts: vec![],
                                            tail: Some(Box::new(n_expr.clone())),
                                            span: val_expr.span,
                                        },
                                        else_branch: Some(Box::new(Expr { kind: ExprKind::Int(0), span: val_expr.span })),
                                    },
                                    span: val_expr.span,
                                }
                            };
                            local_premises.push((
                                Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Eq,
                                        left: Box::new(mk_len(Expr {
                                            kind: ExprKind::Ident(f.name.clone()),
                                            span: val_expr.span,
                                        })),
                                        right: Box::new(rhs_len),
                                    },
                                    span: val_expr.span,
                                },
                                BTreeMap::new(),
                            ));
                        }
                    }
                }
            }
            // Propagate nested record field facts (e.g. `weight = Parameter.new(...)` -> `weight.rows == in_features`)
            if let TypeExpr::Named { name: sub_rname, .. } = self.resolve_base_type(&f.ty) {
                if let Some(sub_rec) = self.records.get(&sub_rname).cloned() {
                    let src_pfx = self
                        .cur_call_ret_syms
                        .get(&(val_expr.span.start, val_expr.span.end))
                        .cloned()
                        .or_else(|| expr_simple_path(val_expr));
                    if let Some(spfx) = src_pfx {
                        for sf in &sub_rec.fields {
                            let src_k = format!("{}.{}", spfx, sf.name);
                            let dst_k = format!("{}.{}", f.name, sf.name);
                            local_env.set_int(dst_k.clone(), local_env.get_int(&src_k));
                            if self.is_int_ty(&sf.ty) {
                                local_env.diffs.insert((dst_k.clone(), src_k.clone()), 0);
                                local_env.diffs.insert((src_k.clone(), dst_k.clone()), 0);
                                local_vars.insert(dst_k.clone());
                                local_premises.push((
                                    Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Eq,
                                            left: Box::new(Expr {
                                                kind: ExprKind::Ident(dst_k),
                                                span: val_expr.span,
                                            }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Ident(src_k),
                                                span: val_expr.span,
                                            }),
                                        },
                                        span: val_expr.span,
                                    },
                                    BTreeMap::new(),
                                ));
                            }
                        }
                    }
                }
            }

            self.check_expr_satisfies_type(
                val_expr,
                &f.ty,
                &local_env,
                &local_vars,
                &local_premises,
                &format!("field `{}` of `{}`", f.name, rec.name),
                val_expr.span,
            );

            if let Some(pred) = &f.predicate {
                match local_env.check_predicate(pred, Some(&f.name)) {
                    L0Result::Proved => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("record `{}` field `{}` refinement", rec.name, f.name),
                            tier: ProofTier::L0Fast,
                            span: val_expr.span,
                        });
                    }
                    L0Result::Disproved(reason) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0412".into(),
                            message: format!(
                                "refinement constraint not satisfied for field `{}` of `{}`",
                                f.name, rec.name
                            ),
                            span: val_expr.span,
                            notes: vec![
                                reason,
                                format!("hint: use `{}.parse(...)` for unchecked runtime inputs", rec.name),
                            ],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    L0Result::Unknown => {
                        let mut q = self.new_smt_query();
                        for v in &local_vars {
                            q.declare_int(v.clone());
                        }
                        for (p, s) in &local_premises {
                            let _ = q.add_premise_expr(p, s);
                        }
                        let mut subst = BTreeMap::new();
                        subst.insert("self".into(), f.name.clone());
                        if let Err(e) = q.set_goal_expr(pred, &subst) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0413".into(),
                                message: format!(
                                    "cannot statically prove refinement for `{}.{}` (Fail-Closed)",
                                    rec.name, f.name
                                ),
                                span: val_expr.span,
                                notes: vec![e],
                                counterexample: BTreeMap::new(),
                            });
                            continue;
                        }
                        match q.solve() {
                            SmtOutcome::Proved => {
                                self.proofs.push(ProofRecord {
                                    obligation: format!(
                                        "record `{}` field `{}` refinement",
                                        rec.name, f.name
                                    ),
                                    tier: ProofTier::L1Smt,
                                    span: val_expr.span,
                                });
                            }
                            SmtOutcome::Counterexample(ce) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0412".into(),
                                    message: format!(
                                        "refinement constraint not satisfied for field `{}` of `{}`",
                                        f.name, rec.name
                                    ),
                                    span: val_expr.span,
                                    notes: vec![
                                        "counterexample found by L1 SMT (Z3)".into(),
                                        format!("hint: use `{}.parse(...)` for unchecked runtime inputs", rec.name),
                                    ],
                                    counterexample: ce,
                                });
                            }
                            SmtOutcome::Unknown(msg) => {
                                self.diagnostics.push(Diagnostic {
                                    code: "E0413".into(),
                                    message: format!(
                                        "unproved refinement for `{}.{}` (Fail-Closed)",
                                        rec.name, f.name
                                    ),
                                    span: val_expr.span,
                                    notes: vec![msg],
                                    counterexample: BTreeMap::new(),
                                });
                            }
                        }
                    }
                }
            }
        }

        for wc in &rec.where_clauses {
            let rewritten = substitute_self_fields(wc);
            match local_env.check_predicate(&rewritten, None) {
                L0Result::Proved => {
                    self.proofs.push(ProofRecord {
                        obligation: format!("record `{}` invariant", rec.name),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                }
                L0Result::Disproved(reason) => {
                    self.diagnostics.push(Diagnostic {
                        code: "E0414".into(),
                        message: format!("record invariant not satisfied for `{}`", rec.name),
                        span,
                        notes: vec![reason],
                        counterexample: BTreeMap::new(),
                    });
                }
                L0Result::Unknown => {
                    let mut q = self.new_smt_query();
                    self.declare_query_vars(&mut q, &local_vars);
                    for (p, s) in &local_premises {
                        let _ = q.add_premise_expr(p, s);
                    }
                    match q.set_goal_expr(&rewritten, &BTreeMap::new()) {
                        Ok(()) => match q.solve() {
                            SmtOutcome::Proved => self.proofs.push(ProofRecord {
                                obligation: format!("record `{}` invariant", rec.name),
                                tier: ProofTier::L1Smt,
                                span,
                            }),
                            SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                                code: "E0414".into(),
                                message: format!("record invariant not satisfied for `{}`", rec.name),
                                span,
                                notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                                counterexample: ce,
                            }),
                            SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                                code: "E0415".into(),
                                message: format!("unproved record invariant for `{}` (Fail-Closed)", rec.name),
                                span,
                                notes: vec![msg],
                                counterexample: BTreeMap::new(),
                            }),
                        },
                        Err(err_msg) => self.diagnostics.push(Diagnostic {
                            code: "E0415".into(),
                            message: format!(
                                "cannot statically prove record invariant for `{}` (Fail-Closed)",
                                rec.name
                            ),
                            span,
                            notes: vec![err_msg],
                            counterexample: BTreeMap::new(),
                        }),
                    }
                }
            }
        }
    }

    pub(super) fn canonicalize_call_args(
        &mut self,
        kind_word: &str,
        label: &str,
        params: &[ParamDecl],
        args: &[CallArg],
        span: Span,
    ) -> (Vec<Option<ResolvedCallArg>>, bool) {
        match resolve_call_args(params, args, span) {
            Ok(resolved) => (resolved.into_iter().map(Some).collect(), true),
            Err(errs) => {
                for e in errs {
                    let (msg, err_span) = match e {
                        CallArgError::PositionalAfterNamed { span: s } => (
                            format!(
                                "positional argument cannot follow named argument in call to `{}`",
                                label
                            ),
                            s,
                        ),
                        CallArgError::UnknownNamed { name, span: s } => (
                            format!(
                                "unknown named argument `{}` for {} `{}`",
                                name, kind_word, label
                            ),
                            s,
                        ),
                        CallArgError::DuplicateArg { name, span: s } => (
                            format!(
                                "duplicate argument `{}` for {} `{}`",
                                name, kind_word, label
                            ),
                            s,
                        ),
                        CallArgError::TooManyPositional {
                            expected_min,
                            expected_max,
                            found,
                            span: s,
                        } => {
                            if expected_min == expected_max {
                                (
                                    format!(
                                        "{} `{}` expects {} argument(s), found {}",
                                        kind_word, label, expected_max, found
                                    ),
                                    s,
                                )
                            } else {
                                (
                                    format!(
                                        "{} `{}` expects at most {} argument(s), found {}",
                                        kind_word, label, expected_max, found
                                    ),
                                    s,
                                )
                            }
                        }
                        CallArgError::MissingRequired {
                            missing,
                            expected_min,
                            expected_max,
                            found,
                            span: s,
                        } => {
                            if expected_min == expected_max {
                                (
                                    format!(
                                        "{} `{}` expects {} argument(s), found {}",
                                        kind_word, label, expected_min, found
                                    ),
                                    s,
                                )
                            } else if expected_max == usize::MAX {
                                (
                                    format!(
                                        "{} `{}` missing required argument(s) `{}` (expects at least {} argument(s), found {})",
                                        kind_word,
                                        label,
                                        missing.join("`, `"),
                                        expected_min,
                                        found
                                    ),
                                    s,
                                )
                            } else {
                                (
                                    format!(
                                        "{} `{}` missing required argument(s) `{}` (expects {}-{} argument(s), found {})",
                                        kind_word,
                                        label,
                                        missing.join("`, `"),
                                        expected_min,
                                        expected_max,
                                        found
                                    ),
                                    s,
                                )
                            }
                        }
                    };
                    self.diagnostics.push(Diagnostic {
                        code: "E0202".into(),
                        message: msg,
                        span: err_span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
                (resolve_call_args_best_effort(params, args), false)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_method_call_contract(
        &mut self,
        label: &str,
        mdecl: &FnDecl,
        recv: Option<&Expr>,
        args: &[CallArg],
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        span: Span,
    ) {
        if label == "TaskScope.spawn"
            || label == "AsyncScope.spawn_async"
            || ((label.ends_with(".spawn") || label.ends_with(".spawn_async"))
                && mdecl.params.get(1).is_some_and(|p| {
                    matches!(self.resolve_base_type(&p.ty), TypeExpr::Fn { .. })
                }))
        {
            if let Some(arg0) = args.first() {
                self.check_spawn_closure_send(&arg0.value, label, var_types);
            }
        }
        if cur_fn.is_pure && !mdecl.is_pure {
            self.diagnostics.push(Diagnostic {
                code: "E0610".into(),
                message: format!(
                    "purity violation: `pure fn {}` cannot call non-pure method `{}`",
                    cur_fn.name, label
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
        if cur_fn.attrs.iter().any(|a| a.name == "mem.no_heap")
            && !mdecl.attrs.iter().any(|a| a.name == "mem.no_heap")
        {
            self.diagnostics.push(Diagnostic {
                code: "E0701".into(),
                message: format!(
                    "`@mem.no_heap` contract violated in `{}`: method `{}` is not `@mem.no_heap`",
                    cur_fn.name, label
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }

        let has_self = recv.is_some() && mdecl.params.first().is_some_and(|p| p.name == "self");
        let explicit_params = if has_self {
            &mdecl.params[1..]
        } else {
            &mdecl.params[..]
        };

        if has_self {
            if let Some(r_expr) = recv {
                if mdecl.params[0].is_inout {
                    let root_var = match &r_expr.kind {
                        ExprKind::Ident(v) => Some(v.as_str()),
                        ExprKind::Field { target, .. } => match &target.kind {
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
                                    "cannot call `inout self` method `{}` on immutable binding `{}`",
                                    label, v
                                ),
                                span: r_expr.span,
                                notes: vec![format!("declare `{}` with `var` or `inout`", v)],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
        }

        let (resolved_slots, arity_ok) =
            self.canonicalize_call_args("method", label, explicit_params, args, span);

        let mut param_arg_map: BTreeMap<String, Expr> = BTreeMap::new();
        let mut excl_inout_paths: Vec<(Vec<String>, Span, String)> = Vec::new();
        let mut excl_read_paths: Vec<(Vec<String>, Span, TypeExpr)> = Vec::new();
        let mut mutated_inout_targets: Vec<(String, TypeExpr)> = Vec::new();
        if let Some(r_expr) = recv {
            let eff_recv = if !matches!(r_expr.kind, ExprKind::Ident(_)) {
                self.cur_call_ret_syms
                    .get(&(r_expr.span.start, r_expr.span.end))
                    .map(|sym| Expr {
                        kind: ExprKind::Ident(sym.clone()),
                        span: r_expr.span,
                    })
                    .unwrap_or_else(|| r_expr.clone())
            } else {
                r_expr.clone()
            };
            param_arg_map.insert("self".into(), eff_recv);
            if let Some(rp) = extract_access_path(r_expr) {
                if has_self && mdecl.params[0].is_inout {
                    excl_inout_paths.push((rp, r_expr.span, "self".into()));
                    if let Some(rpath) = expr_simple_path(r_expr) {
                        let rty = self.infer_expr_type(r_expr, var_types);
                        mutated_inout_targets.push((rpath, rty));
                    }
                } else {
                    let rty = self.infer_expr_type(r_expr, var_types);
                    excl_read_paths.push((rp, r_expr.span, rty));
                }
            }
        }
        for (p, opt_ra) in explicit_params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            let eff_arg = if !ra.is_default && !matches!(a.value.kind, ExprKind::Ident(_)) {
                self.cur_call_ret_syms
                    .get(&(a.value.span.start, a.value.span.end))
                    .map(|sym| Expr {
                        kind: ExprKind::Ident(sym.clone()),
                        span: a.value.span,
                    })
                    .unwrap_or_else(|| a.value.clone())
            } else {
                a.value.clone()
            };
            param_arg_map.insert(p.name.clone(), eff_arg);
            if ra.is_default {
                self.check_expr_satisfies_type(
                    &a.value,
                    &p.ty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("default argument `{}` of `{}`", p.name, label),
                    span,
                );
                if let Some(pred) = &p.predicate {
                    self.check_predicate_obligation(
                        pred,
                        Some(&a.value),
                        env,
                        smt_int_vars,
                        smt_premises,
                        &format!("parameter `{}` predicate of `{}`", p.name, label),
                        "E0440",
                        "E0441",
                        span,
                    );
                }
                continue;
            }
            let eff_pty = p.effective_type();
            if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                self.check_lambda(params, ret_ty.as_ref(), body, Some(&eff_pty), var_types, a.value.span);
            }
            let actual_ty = self.infer_expr_type_expected(&a.value, Some(&eff_pty), var_types);
            if let Some(ap) = extract_access_path(&a.value) {
                if p.is_inout {
                    for (prev_p, _, prev_lbl) in &excl_inout_paths {
                        if access_paths_overlap(prev_p, &ap) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0820".into(),
                                message: format!(
                                    "Law of Exclusivity violation in `{}`: `inout` parameter `{}` (`{}`) overlaps with `inout` `{}` (`{}`)",
                                    label,
                                    p.name,
                                    ap.join("."),
                                    prev_lbl,
                                    prev_p.join(".")
                                ),
                                span: a.value.span,
                                notes: vec!["disjoint fields (e.g. `r.a`, `r.b`) are permitted, but overlapping mutable projections are forbidden".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    excl_inout_paths.push((ap, a.value.span, p.name.clone()));
                } else {
                    excl_read_paths.push((ap, a.value.span, actual_ty.clone()));
                }
            }
            if let TypeExpr::Dyn { interface, .. } = &eff_pty {
                if !self.type_implements(&actual_ty, interface) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0505".into(),
                        message: format!(
                            "argument `{}` of `{}`: type `{}` does not implement interface `{}`",
                            p.name,
                            label,
                            actual_ty.display_name(),
                            interface
                        ),
                        span: a.value.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            } else if p.is_variadic {
                if let ExprKind::List(ref elems) = a.value.kind {
                    for elem in elems {
                        let ety = self.infer_expr_type_expected(elem, Some(&p.ty), var_types);
                        if !self.types_compatible(&p.ty, &ety) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch for variadic argument `{}` of `{}`: expected `{}`, found `{}`",
                                    p.name,
                                    label,
                                    p.ty.display_name(),
                                    ety.display_name()
                                ),
                                span: elem.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        self.check_expr_satisfies_type(
                            elem,
                            &p.ty,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("variadic argument `{}` of `{}`", p.name, label),
                            elem.span,
                        );
                    }
                }
            } else if !self.types_compatible(&eff_pty, &actual_ty) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "type mismatch for argument `{}` of `{}`: expected `{}`, found `{}`",
                        p.name,
                        label,
                        eff_pty.display_name(),
                        actual_ty.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
            if p.is_inout {
                if let ExprKind::Ident(v) = &a.value.kind {
                    if active_mutate.as_deref() == Some(v.as_str()) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0502".into(),
                            message: format!(
                                "cannot pass `{}` (currently unsealed inside `mutate {}`) to `{}`",
                                v, v, label
                            ),
                            span: a.value.span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if !mutable_vars.contains(v) && var_types.contains_key(v) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0203".into(),
                            message: format!(
                                "cannot pass immutable binding `{}` to `inout` parameter `{}` of `{}`",
                                v, p.name, label
                            ),
                            span: a.value.span,
                            notes: vec![format!("declare `{}` with `var`", v)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                if let Some(tpath) = expr_simple_path(&a.value) {
                    mutated_inout_targets.push((tpath, p.ty.clone()));
                }
            }
            if !p.is_variadic {
                self.check_expr_satisfies_type(
                    &a.value,
                    &eff_pty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("argument `{}` of `{}`", p.name, label),
                    a.value.span,
                );
            }
            if let Some(pred) = &p.predicate {
                self.check_predicate_obligation(
                    pred,
                    Some(&a.value),
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("parameter `{}` predicate of `{}`", p.name, label),
                    "E0440",
                    "E0441",
                    a.value.span,
                );
            }
        }
        for (ip, _, iname) in &excl_inout_paths {
            for (rp, rspan, rty) in &excl_read_paths {
                let is_scalar = matches!(
                    self.resolve_base_type(rty),
                    TypeExpr::Named { name, .. }
                        if matches!(
                            name.as_str(),
                            "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                            | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                            | "Float" | "Float32" | "Float64" | "Bool"
                        )
                );
                if access_paths_overlap(ip, rp) && (!is_scalar || (ip.len() == 1 && rp.len() == 1 && ip[0] == rp[0])) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0820".into(),
                        message: format!(
                            "Law of Exclusivity violation in `{}`: read argument `{}` aliases `inout` `{}` (`{}`)",
                            label,
                            rp.join("."),
                            iname,
                            ip.join(".")
                        ),
                        span: *rspan,
                        notes: vec!["copy the needed value into a separate `let` binding before mutating via `inout`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }
        for req in &mdecl.requires {
            let instantiated = substitute_expr_idents(req, &param_arg_map);
            self.check_predicate_obligation(
                &instantiated,
                None,
                env,
                smt_int_vars,
                smt_premises,
                &format!("precondition `requires` of `{}`", label),
                "E0440",
                "E0441",
                span,
            );
        }
        let mut inout_param_names = BTreeSet::new();
        if has_self && mdecl.params[0].is_inout {
            inout_param_names.insert("self".to_string());
        }
        for p in explicit_params {
            if p.is_inout {
                inout_param_names.insert(p.name.clone());
            }
        }
        self.apply_call_postconditions(
            label,
            mdecl,
            mdecl.ret_ty.as_ref(),
            arity_ok,
            &inout_param_names,
            &mutated_inout_targets,
            &param_arg_map,
            env,
            smt_int_vars,
            smt_premises,
            span,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_direct_fn_call(
        &mut self,
        fname: &str,
        fdecl: &FnDecl,
        args: &[CallArg],
        cur_fn: &FnDecl,
        env: &mut L0Env,
        smt_int_vars: &mut BTreeSet<String>,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
        var_types: &BTreeMap<String, TypeExpr>,
        mutable_vars: &BTreeSet<String>,
        active_mutate: &Option<String>,
        span: Span,
    ) {
        let (resolved_slots, arity_ok) =
            self.canonicalize_call_args("function", fname, &fdecl.params, args, span);
        // Infer generic type parameter bindings (two-pass: non-lambda then lambda) & verify interface bounds!
        let mut inferred_tp: BTreeMap<String, TypeExpr> = BTreeMap::new();
        if !fdecl.type_params.is_empty() {
            for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
                let Some(ra) = opt_ra else { continue; };
                let a = &ra.arg;
                if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                    let aty = self.infer_expr_type(&a.value, var_types);
                    self.unify_type_pattern(&p.ty, &aty, &fdecl.type_params, &mut inferred_tp);
                }
            }
            self.expand_assoc_projections(&mut inferred_tp);
            for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
                let Some(ra) = opt_ra else { continue; };
                let a = &ra.arg;
                if matches!(a.value.kind, ExprKind::Lambda { .. }) {
                    let expected_pty = subst_type_expr(&p.ty, &inferred_tp);
                    let aty = self.infer_expr_type_expected(&a.value, Some(&expected_pty), var_types);
                    self.unify_type_pattern(&p.ty, &aty, &fdecl.type_params, &mut inferred_tp);
                }
            }
            self.expand_assoc_projections(&mut inferred_tp);
            for (tp, concrete_ty) in &inferred_tp {
                if let Some(bounds) = fdecl.type_param_bounds.get(tp) {
                    for b in bounds {
                        if !self.type_implements(concrete_ty, b) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0505".into(),
                                message: format!(
                                    "type `{}` does not implement interface `{}` required by `{}`",
                                    concrete_ty.display_name(),
                                    b,
                                    fname
                                ),
                                span,
                                notes: vec![format!("add `impl {} for {} {{ ... }}`", b, concrete_ty.display_name())],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                }
            }
        }
        let mut inout_vars_seen = BTreeSet::new();
        let mut param_arg_map: BTreeMap<String, Expr> = BTreeMap::new();
        let mut mutated_inout_targets: Vec<(String, TypeExpr)> = Vec::new();
        for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            let eff_arg = if !ra.is_default && !matches!(a.value.kind, ExprKind::Ident(_)) {
                self.cur_call_ret_syms
                    .get(&(a.value.span.start, a.value.span.end))
                    .map(|sym| Expr {
                        kind: ExprKind::Ident(sym.clone()),
                        span: a.value.span,
                    })
                    .unwrap_or_else(|| a.value.clone())
            } else {
                a.value.clone()
            };
            param_arg_map.insert(p.name.clone(), eff_arg);
            let raw_eff_pty = p.effective_type();
            let expected_pty = if inferred_tp.is_empty() {
                raw_eff_pty
            } else {
                subst_type_expr(&raw_eff_pty, &inferred_tp)
            };
            let expected_elem_pty = if inferred_tp.is_empty() {
                p.ty.clone()
            } else {
                subst_type_expr(&p.ty, &inferred_tp)
            };
            if ra.is_default {
                self.check_expr_satisfies_type(
                    &a.value,
                    &expected_pty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("default argument `{}` of `{}`", p.name, fname),
                    span,
                );
                if let Some(pred) = &p.predicate {
                    self.check_predicate_obligation(
                        pred,
                        Some(&a.value),
                        env,
                        smt_int_vars,
                        smt_premises,
                        &format!("parameter `{}` predicate of `{}`", p.name, fname),
                        "E0440",
                        "E0441",
                        span,
                    );
                }
                continue;
            }
            if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                self.check_lambda(params, ret_ty.as_ref(), body, Some(&expected_pty), var_types, a.value.span);
            }
            let actual_ty = self.infer_expr_type_expected(&a.value, Some(&expected_pty), var_types);
            if let TypeExpr::Dyn { interface, .. } = &expected_pty {
                if !self.type_implements(&actual_ty, interface) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0505".into(),
                        message: format!(
                            "argument `{}` of `{}`: type `{}` does not implement interface `{}`",
                            p.name,
                            fname,
                            actual_ty.display_name(),
                            interface
                        ),
                        span: a.value.span,
                        notes: vec![format!("add `impl {} for {} {{ ... }}`", interface, actual_ty.display_name())],
                        counterexample: BTreeMap::new(),
                    });
                } else if !matches!(actual_ty, TypeExpr::Dyn { .. })
                    && cur_fn.attrs.iter().any(|at| at.name == "mem.no_heap")
                {
                    self.diagnostics.push(Diagnostic {
                        code: "E0701".into(),
                        message: format!(
                            "`@mem.no_heap` contract violated in `{}`: boxing `{}` into `dyn {}` allocates",
                            cur_fn.name,
                            actual_ty.display_name(),
                            interface
                        ),
                        span: a.value.span,
                        notes: vec![],
                        counterexample: BTreeMap::new(),
                    });
                }
            } else if p.is_variadic {
                if let ExprKind::List(ref elems) = a.value.kind {
                    for elem in elems {
                        let ety = self.infer_expr_type_expected(elem, Some(&expected_elem_pty), var_types);
                        if !self.types_compatible(&expected_elem_pty, &ety) {
                            self.diagnostics.push(Diagnostic {
                                code: "E0205".into(),
                                message: format!(
                                    "type mismatch for variadic argument `{}` of `{}`: expected `{}`, found `{}`",
                                    p.name,
                                    fname,
                                    expected_elem_pty.display_name(),
                                    ety.display_name()
                                ),
                                span: elem.span,
                                notes: vec![],
                                counterexample: BTreeMap::new(),
                            });
                        }
                        self.check_expr_satisfies_type(
                            elem,
                            &expected_elem_pty,
                            env,
                            smt_int_vars,
                            smt_premises,
                            &format!("variadic argument `{}` of `{}`", p.name, fname),
                            elem.span,
                        );
                    }
                }
            } else if !self.types_compatible(&expected_pty, &actual_ty) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "type mismatch for argument `{}` of `{}`: expected `{}`, found `{}`",
                        p.name,
                        fname,
                        expected_pty.display_name(),
                        actual_ty.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
            if p.is_inout {
                if let ExprKind::Ident(v) = &a.value.kind {
                    if !inout_vars_seen.insert(v.clone()) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0501".into(),
                            message: format!(
                                "MVS exclusivity violation: variable `{}` passed to multiple `inout` parameters of `{}`",
                                v, fname
                            ),
                            span: a.value.span,
                            notes: vec!["Taut forbids overlapping mutable aliases".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if active_mutate.as_deref() == Some(v.as_str()) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0502".into(),
                            message: format!(
                                "cannot pass `{}` (currently unsealed inside `mutate {}`) to `{}`",
                                v, v, fname
                            ),
                            span: a.value.span,
                            notes: vec!["record invariant is temporarily suspended inside `mutate`".into()],
                            counterexample: BTreeMap::new(),
                        });
                    }
                    if !mutable_vars.contains(v) && var_types.contains_key(v) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0203".into(),
                            message: format!(
                                "cannot pass immutable binding `{}` to `inout` parameter `{}` of `{}`",
                                v, p.name, fname
                            ),
                            span: a.value.span,
                            notes: vec![format!("declare `{}` with `var`", v)],
                            counterexample: BTreeMap::new(),
                        });
                    }
                }
                if let Some(tpath) = expr_simple_path(&a.value) {
                    mutated_inout_targets.push((tpath, expected_pty.clone()));
                }
            }
            if !p.is_variadic {
                self.check_expr_satisfies_type(
                    &a.value,
                    &expected_pty,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("argument `{}` of `{}`", p.name, fname),
                    a.value.span,
                );
            }
            if let Some(pred) = &p.predicate {
                self.check_predicate_obligation(
                    pred,
                    Some(&a.value),
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("parameter `{}` predicate of `{}`", p.name, fname),
                    "E0440",
                    "E0441",
                    a.value.span,
                );
            }
        }
        // Law of Exclusivity (`E0820`): reject overlapping `inout` projections (`f(r, r.x)`)
        // and simultaneous mutable + read aliases (`f(inout r, r)`).
        let mut fn_inout_paths: Vec<(Vec<String>, Span, String)> = Vec::new();
        let mut fn_read_paths: Vec<(Vec<String>, Span, TypeExpr)> = Vec::new();
        for (p, opt_ra) in fdecl.params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            if ra.is_default {
                continue;
            }
            let a = &ra.arg;
            if let Some(ap) = extract_access_path(&a.value) {
                if p.is_inout {
                    for (prev_p, _, prev_name) in &fn_inout_paths {
                        if access_paths_overlap(prev_p, &ap)
                            && !(prev_p.len() == 1 && ap.len() == 1 && prev_p[0] == ap[0])
                        {
                            self.diagnostics.push(Diagnostic {
                                code: "E0820".into(),
                                message: format!(
                                    "Law of Exclusivity violation in `{}`: `inout` argument `{}` (`{}`) overlaps with `inout` `{}` (`{}`)",
                                    fname,
                                    p.name,
                                    ap.join("."),
                                    prev_name,
                                    prev_p.join(".")
                                ),
                                span: a.value.span,
                                notes: vec!["disjoint fields (e.g. `r.a`, `r.b`) are permitted, but overlapping mutable projections are forbidden".into()],
                                counterexample: BTreeMap::new(),
                            });
                        }
                    }
                    fn_inout_paths.push((ap, a.value.span, p.name.clone()));
                } else {
                    let rty = self.infer_expr_type(&a.value, var_types);
                    fn_read_paths.push((ap, a.value.span, rty));
                }
            }
        }
        for (ip, _, iname) in &fn_inout_paths {
            for (rp, rspan, rty) in &fn_read_paths {
                let is_scalar = matches!(
                    self.resolve_base_type(rty),
                    TypeExpr::Named { name, .. }
                        if matches!(
                            name.as_str(),
                            "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize"
                            | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte"
                            | "Float" | "Float32" | "Float64" | "Bool"
                        )
                );
                if access_paths_overlap(ip, rp) && (!is_scalar || (ip.len() == 1 && rp.len() == 1 && ip[0] == rp[0])) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0820".into(),
                        message: format!(
                            "Law of Exclusivity violation in `{}`: read argument `{}` aliases `inout` parameter `{}` (`{}`)",
                            fname,
                            rp.join("."),
                            iname,
                            ip.join(".")
                        ),
                        span: *rspan,
                        notes: vec!["copy the needed value into a separate `let` binding before mutating via `inout`".into()],
                        counterexample: BTreeMap::new(),
                    });
                }
            }
        }
        for req in &fdecl.requires {
            let instantiated = substitute_expr_idents(req, &param_arg_map);
            self.check_predicate_obligation(
                &instantiated,
                None,
                env,
                smt_int_vars,
                smt_premises,
                &format!("precondition `requires` of `{}`", fname),
                "E0440",
                "E0441",
                span,
            );
        }
        let inout_param_names: BTreeSet<String> = fdecl
            .params
            .iter()
            .filter(|p| p.is_inout)
            .map(|p| p.name.clone())
            .collect();
        let inst_ret_ty = fdecl.ret_ty.as_ref().map(|rt| {
            if inferred_tp.is_empty() {
                rt.clone()
            } else {
                subst_type_expr(rt, &inferred_tp)
            }
        });
        self.apply_call_postconditions(
            fname,
            fdecl,
            inst_ret_ty.as_ref(),
            arity_ok,
            &inout_param_names,
            &mutated_inout_targets,
            &param_arg_map,
            env,
            smt_int_vars,
            smt_premises,
            span,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_indirect_fn_call(
        &mut self,
        label: &str,
        expected_params: &[TypeExpr],
        args: &[CallArg],
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) {
        if args.len() != expected_params.len() {
            self.diagnostics.push(Diagnostic {
                code: "E0202".into(),
                message: format!(
                    "function value `{}` expects {} argument(s), found {}",
                    label,
                    expected_params.len(),
                    args.len()
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
        for (idx, (ep, a)) in expected_params.iter().zip(args.iter()).enumerate() {
            if let ExprKind::Lambda { params, ret_ty, body } = &a.value.kind {
                self.check_lambda(params, ret_ty.as_ref(), body, Some(ep), var_types, a.value.span);
            }
            let actual = self.infer_expr_type_expected(&a.value, Some(ep), var_types);
            if !self.types_compatible(ep, &actual) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "type mismatch calling `{}`: expected `{}`, found `{}`",
                        label,
                        ep.display_name(),
                        actual.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            } else {
                self.check_expr_satisfies_type(
                    &a.value,
                    ep,
                    env,
                    smt_int_vars,
                    smt_premises,
                    &format!("argument #{} of higher-order `{}`", idx + 1, label),
                    a.value.span,
                );
            }
        }
    }

    pub(super) fn check_variant_ctor_args(
        &mut self,
        label: &str,
        vi: &VariantInfo,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) {
        if args.len() != vi.payload_tys.len() {
            self.diagnostics.push(Diagnostic {
                code: "E0202".into(),
                message: format!(
                    "variant `{}` expects {} argument(s), found {}",
                    label,
                    vi.payload_tys.len(),
                    args.len()
                ),
                span,
                notes: vec![],
                counterexample: BTreeMap::new(),
            });
        }
        let mut esubst = BTreeMap::new();
        if let Some(ed) = self.enums.get(&vi.enum_name).cloned() {
            if !ed.type_params.is_empty() {
                for (pty, a) in vi.payload_tys.iter().zip(args.iter()) {
                    let aty = self.infer_expr_type(&a.value, var_types);
                    self.unify_type_pattern(pty, &aty, &ed.type_params, &mut esubst);
                }
                for (tp, ta) in &esubst {
                    if ta.display_name() != "Any" && !self.cur_type_params.contains(&ta.display_name()) {
                        if let Some(bounds) = ed.type_param_bounds.get(tp) {
                            for b in bounds {
                                if !self.type_implements(ta, b) {
                                    self.diagnostics.push(Diagnostic {
                                        code: "E0505".into(),
                                        message: format!(
                                            "type `{}` does not satisfy interface bound `{}` for type parameter `{}` of `{}`",
                                            ta.display_name(),
                                            b,
                                            tp,
                                            ed.name
                                        ),
                                        span,
                                        notes: vec![format!("add `impl {} for {} {{ ... }}`", b, ta.display_name())],
                                        counterexample: BTreeMap::new(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        for (pty, a) in vi.payload_tys.iter().zip(args.iter()) {
            let expected = if esubst.is_empty() {
                pty.clone()
            } else {
                subst_type_expr(pty, &esubst)
            };
            let actual_ty = self.infer_expr_type(&a.value, var_types);
            if !self.types_compatible(&expected, &actual_ty) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "variant `{}` payload expects `{}`, found `{}`",
                        label,
                        expected.display_name(),
                        actual_ty.display_name()
                    ),
                    span: a.value.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
        }
    }

    pub(super) fn check_lambda(
        &mut self,
        params: &[LambdaParam],
        ret_ty: Option<&TypeExpr>,
        body: &Expr,
        expected: Option<&TypeExpr>,
        outer_var_types: &BTreeMap<String, TypeExpr>,
        span: Span,
    ) {
        let (exp_params, exp_ret): (Vec<TypeExpr>, Option<TypeExpr>) =
            match expected.map(|t| self.resolve_base_type(t)) {
                Some(TypeExpr::Fn { params: ep, ret: er, .. }) => (ep, er.map(|r| *r)),
                _ => (Vec::new(), None),
            };
        let mut lam_vars = outer_var_types.clone();
        let mut lam_env = L0Env {
            pure_fns: self.pure_fns.clone(),
            pure_fn_overloads: self.pure_fn_overloads.clone(),
            type_aliases: self.type_aliases.clone(),
            ..Default::default()
        };
        let mut lam_smt_vars = BTreeSet::new();
        let mut lam_premises = Vec::new();
        let prev_shadowed_consts = self.cur_shadowed_consts.clone();
        let prev_used_idents = self.cur_used_idents.clone();
        let prev_call_ret_syms = std::mem::take(&mut self.cur_call_ret_syms);
        let mut lam_scope: BTreeSet<String> = outer_var_types.keys().cloned().collect();
        for cname in self.consts.keys() {
            lam_scope.insert(cname.clone());
            self.cur_used_idents.insert(cname.clone());
        }
        for k in outer_var_types.keys() {
            self.cur_used_idents.insert(k.clone());
        }
        for p in params {
            self.cur_used_idents.insert(p.name.clone());
        }
        collect_all_idents_expr(body, &mut self.cur_used_idents);
        for reserved in ["result", "__val", "self", "__elem__"] {
            lam_scope.insert(reserved.to_string());
            self.cur_used_idents.insert(reserved.to_string());
        }
        let mut lam_canon_map = BTreeMap::new();
        let mut lam_scope_vars = BTreeMap::new();
        for (i, p) in params.iter().enumerate() {
            let pty = p
                .ty
                .clone()
                .or_else(|| exp_params.get(i).cloned())
                .unwrap_or_else(|| named_ty("Any"));
            if p.name != "_" {
                if let Some(clean) = unshadow_semantic_name(&p.name) {
                    self.push_semantic_binding_def(span, clean.clone(), p.span);
                    if let Some(disp) = semantic_display_type(&pty) {
                        lam_scope_vars.insert(clean, disp);
                    }
                }
                if self.consts.contains_key(&p.name) {
                    self.cur_shadowed_consts.insert(p.name.clone());
                }
                let eff_name = if p.name == "result" || p.name.contains("__") {
                    let fresh = self.fresh_internal_name("__up");
                    lam_canon_map.insert(p.name.clone(), fresh.clone());
                    fresh
                } else {
                    p.name.clone()
                };
                lam_scope.insert(p.name.clone());
                lam_scope.insert(eff_name.clone());
                self.cur_used_idents.insert(eff_name.clone());
                lam_vars.insert(eff_name.clone(), pty.clone());
                self.assume_type_facts(&eff_name, &pty, &mut lam_env, &mut lam_smt_vars, &mut lam_premises);
            }
        }
        self.push_semantic_scope(span, lam_scope_vars);
        let empty_old = BTreeMap::new();
        let alpha_lam_body =
            self.alpha_rename_expr_with_init(body, &lam_scope, &lam_canon_map, &empty_old);
        let body = &alpha_lam_body;
        let effective_ret = ret_ty.cloned().or(exp_ret);
        let synth_fn = FnDecl {
            attrs: vec![],
            is_pub: false,
            is_pure: false,
            is_async: false,
            is_test: false,
            is_unsafe: false,
            is_comptime: false,
            is_ghost: false,
            name: "<lambda>".into(),
            type_params: vec![],
            type_param_bounds: BTreeMap::new(),
            params: vec![],
            ret_ty: effective_ret.clone(),
            requires: vec![],
            ensures: vec![],
            body: Block { stmts: vec![], tail: None, span },
            span,
        };
        let mut lam_mut = self.cur_outer_mutable_vars.clone();
        for p in params {
            lam_mut.remove(&p.name);
        }
        let mut lam_saw_return = false;
        self.check_expr(
            body,
            &synth_fn,
            &mut lam_env,
            &mut lam_smt_vars,
            &mut lam_premises,
            &lam_vars,
            &lam_mut,
            &None,
            &mut lam_saw_return,
        );
        if let Some(rt) = ret_ty {
            let actual = self.infer_expr_type_expected(body, Some(rt), &lam_vars);
            if !self.types_compatible(rt, &actual) {
                self.diagnostics.push(Diagnostic {
                    code: "E0205".into(),
                    message: format!(
                        "lambda return type mismatch: expected `{}`, found `{}`",
                        rt.display_name(),
                        actual.display_name()
                    ),
                    span: body.span,
                    notes: vec![],
                    counterexample: BTreeMap::new(),
                });
            }
        }
        if let Some(eff_rt) = &effective_ret {
            self.check_expr_satisfies_type(
                body,
                eff_rt,
                &lam_env,
                &lam_smt_vars,
                &lam_premises,
                "higher-order lambda return",
                body.span,
            );
        }
        let _ = &mut lam_mut;
        self.cur_shadowed_consts = prev_shadowed_consts;
        self.cur_used_idents = prev_used_idents;
        self.cur_call_ret_syms = prev_call_ret_syms;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_expr_satisfies_type(
        &mut self,
        expr: &Expr,
        ty: &TypeExpr,
        env: &L0Env,
        smt_int_vars: &BTreeSet<String>,
        smt_premises: &[(Expr, BTreeMap<String, String>)],
        context: &str,
        span: Span,
    ) {
        let TypeExpr::Named { name, .. } = ty else {
            return;
        };
        // Check exact-width scalar range bounds (e.g. `let x UInt8 = 256` rejected at L0!)
        if let Some(sk) = ScalarKind::from_name(name) {
            if sk.is_int() && sk != ScalarKind::I64 {
                if let (Some(lo), Some(hi)) = (sk.min_i128(), sk.max_i128()) {
                    let abs = if sk == ScalarKind::U64 {
                        if let ExprKind::Int(n) = &expr.kind {
                            AbsInt::exact((*n as u64) as i128)
                        } else {
                            env.eval_abs_int(expr, None)
                        }
                    } else {
                        env.eval_abs_int(expr, None)
                    };
                    if abs.interval.max < lo || abs.interval.min > hi {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!(
                                "{} violates range of `{}` ({}..={})",
                                context, name, lo, hi
                            ),
                            span,
                            notes: vec![format!(
                                "value interval [{}, {}] is outside {}..={}",
                                abs.interval.min, abs.interval.max, lo, hi
                            )],
                            counterexample: BTreeMap::new(),
                        });
                    } else if abs.interval.min >= lo && abs.interval.max <= hi {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} fits in `{}` ({}..={})", context, name, lo, hi),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                    }
                }
            }
            return;
        }
        let Some(pred_owned) = self.resolve_alias_predicate(ty) else {
            return;
        };
        let pred = &pred_owned;

        // Float refinement verification: structural branch/block/match decomposition -> L0 -> L1 Z3 IEEE-754!
        if self.is_float_ty(ty) {
            if let ExprKind::If { cond, then_block, else_branch: Some(eb) } = &expr.kind {
                let mut cond_muts = BTreeSet::new();
                self.collect_mutated_targets_in_expr_opt(cond, None, &mut cond_muts);
                if cond_muts.is_empty() {
                    let diag_before = self.diagnostics.len();
                    let proofs_before = self.proofs.len();
                    let mut then_env = env.clone();
                    then_env.assume_expr(cond, None);
                    then_env.assume_float_expr(cond, None);
                    let mut then_prems = smt_premises.to_vec();
                    if self.expr_smt_encodable(cond) {
                        then_prems.push((cond.as_ref().clone(), BTreeMap::new()));
                    }
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    let mut else_env = env.clone();
                    else_env.assume_expr(&neg_cond, None);
                    else_env.assume_float_expr(&neg_cond, None);
                    let mut else_prems = smt_premises.to_vec();
                    if self.expr_smt_encodable(&neg_cond) {
                        else_prems.push((neg_cond, BTreeMap::new()));
                    }
                    let then_expr = Expr {
                        kind: ExprKind::Block(then_block.clone()),
                        span: then_block.span,
                    };
                    self.check_expr_satisfies_type(
                        &then_expr,
                        ty,
                        &then_env,
                        smt_int_vars,
                        &then_prems,
                        context,
                        span,
                    );
                    self.check_expr_satisfies_type(
                        eb,
                        ty,
                        &else_env,
                        smt_int_vars,
                        &else_prems,
                        context,
                        span,
                    );
                    if self.diagnostics.len() == diag_before {
                        return;
                    }
                    self.diagnostics.truncate(diag_before);
                    self.proofs.truncate(proofs_before);
                }
            } else if let ExprKind::Block(blk) = &expr.kind {
                let only_pure_lets = blk
                    .stmts
                    .iter()
                    .all(|s| matches!(s, Stmt::Let { .. } | Stmt::Expr { .. }));
                if only_pure_lets {
                    if let Some(tail_e) = &blk.tail {
                        let mut invalidated: BTreeSet<String> = blk
                            .stmts
                            .iter()
                            .filter_map(|s| match s {
                                Stmt::Let { name, .. } => Some(name.clone()),
                                _ => None,
                            })
                            .collect();
                        self.collect_mutated_targets_in_block_opt(blk, None, &mut invalidated);
                        let mut inner_env = env.clone();
                        for s in &invalidated {
                            inner_env.remove_var_and_fields(s);
                        }
                        let inner_prems: Vec<(Expr, BTreeMap<String, String>)> = if invalidated.is_empty() {
                            smt_premises.to_vec()
                        } else {
                            smt_premises
                                .iter()
                                .filter(|(p, sub)| {
                                    !invalidated
                                        .iter()
                                        .any(|tgt| premise_mentions_target(p, sub, tgt))
                                })
                                .cloned()
                                .collect()
                        };
                        let diag_before = self.diagnostics.len();
                        let proofs_before = self.proofs.len();
                        self.check_expr_satisfies_type(
                            tail_e,
                            ty,
                            &inner_env,
                            smt_int_vars,
                            &inner_prems,
                            context,
                            span,
                        );
                        if self.diagnostics.len() == diag_before {
                            return;
                        }
                        self.diagnostics.truncate(diag_before);
                        self.proofs.truncate(proofs_before);
                    }
                }
            } else if let ExprKind::Match { scrutinee, arms } = &expr.kind {
                if !arms.is_empty() {
                    let diag_before = self.diagnostics.len();
                    let proofs_before = self.proofs.len();
                    let mut prior_muts = BTreeSet::new();
                    self.collect_mutated_targets_in_expr_opt(scrutinee, None, &mut prior_muts);
                    for arm in arms {
                        if let Some(g) = &arm.guard {
                            self.collect_mutated_targets_in_expr_opt(g, None, &mut prior_muts);
                        }
                        let mut bound = BTreeSet::new();
                        for pat in &arm.patterns {
                            collect_pattern_bindings(pat, &mut bound);
                        }
                        let mut arm_env = env.clone();
                        for b in bound.iter().chain(prior_muts.iter()) {
                            arm_env.remove_var_and_fields(b);
                        }
                        let arm_prems: Vec<(Expr, BTreeMap<String, String>)> =
                            if bound.is_empty() && prior_muts.is_empty() {
                                smt_premises.to_vec()
                            } else {
                                smt_premises
                                    .iter()
                                    .filter(|(p, sub)| {
                                        !bound.iter().chain(prior_muts.iter()).any(|tgt| {
                                            premise_mentions_target(p, sub, tgt)
                                        })
                                    })
                                    .cloned()
                                    .collect()
                            };
                        self.check_expr_satisfies_type(
                            &arm.body,
                            ty,
                            &arm_env,
                            smt_int_vars,
                            &arm_prems,
                            context,
                            span,
                        );
                    }
                    if self.diagnostics.len() == diag_before {
                        return;
                    }
                    self.diagnostics.truncate(diag_before);
                    self.proofs.truncate(proofs_before);
                }
            }
            let val_fscalar = self.float_scalar_of_ty(ty);
            let val_fsort = self
                .float_sort_of_ty(ty)
                .unwrap_or(crate::smt::SmtSort::Float64);
            if let Some(fval) = eval_const_float_for_scalar(
                expr,
                &self.consts,
                &self.cur_shadowed_consts,
                val_fscalar,
            ) {
                match check_float_refinement_l0(pred, fval) {
                    Some(true) => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies float refinement `{}`", context, name),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                        return;
                    }
                    Some(false) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!(
                                "{} ({}) violates float refinement `{}`",
                                context, fval, name
                            ),
                            span,
                            notes: vec![],
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                    None => {}
                }
            }
            // Strip `is_finite(self)` conjuncts when L0 already proves `expr` is finite (in its actual precision!).
            let expr_is_finite = env.eval_is_finite_with_prec(expr, None, val_fscalar);
            let stripped_pred_owned: Option<Expr> = if expr_is_finite {
                strip_is_finite_conjuncts(pred)
            } else {
                None
            };
            let effective_pred: &Expr = match &stripped_pred_owned {
                Some(ep) => ep,
                None => pred,
            };
            let val_sym = self.alloc_val_symbol();
            // L0 symbolic finiteness & predicate check (handles `is_finite(self)` / `FiniteFloat`!)
            {
                let mut fenv = env.clone();
                fenv.remove_var_and_fields(&val_sym);
                if let Some(sk) = val_fscalar {
                    fenv.float_precisions.insert(val_sym.clone(), sk);
                }
                if expr_is_finite {
                    fenv.finite_floats.insert(val_sym.clone());
                }
                if let Some((lo, hi)) = env.eval_abs_float_with_prec(expr, None, val_fscalar) {
                    fenv.floats.insert(val_sym.clone(), (lo, hi));
                }
                if fenv.check_predicate(effective_pred, Some(&val_sym)) == L0Result::Proved {
                    self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies float refinement `{}`", context, name),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                    return;
                }
            }
            // L0 symbolic float interval check (strictly sound for convex predicates & finite intervals
            // computed in the expression's ACTUAL precision — `Float64` or `Float32`!)
            if matches!(val_fscalar, Some(ScalarKind::F64 | ScalarKind::F32)) {
                if let Some((lo, hi)) = env.eval_abs_float_with_prec(expr, None, val_fscalar) {
                    if lo.is_finite()
                        && hi.is_finite()
                        && lo <= hi
                        && check_float_interval_l0(effective_pred, lo, hi) == Some(true)
                    {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies float refinement `{}` (interval [{}, {}])", context, name, lo, hi),
                            tier: ProofTier::L0Fast,
                            span,
                        });
                        return;
                    }
                }
            }
            // L1 Z3 IEEE-754 Floating-Point symbolic proof (`Float64`/`Float32`), with sound
            // Stage-1 dead-binding pruning (avoids bit-blasting unrelated `fp.div`/`fp.mul` locals)
            // and sound IEEE-754 RNE Real-abstraction fallback ONLY when `QF_FP` returns `Unknown`
            // on provably finite & bounded variables (never overriding a `Counterexample`!).
            let mut fail_note: String = "expression outside supported float SMT fragment".into();
            if self.expr_smt_encodable(expr) {
                let mut subst = BTreeMap::new();
                subst.insert("self".into(), val_sym.clone());
                let mut needed_vars = BTreeSet::new();
                collect_expr_var_refs(expr, &BTreeMap::new(), &mut needed_vars);
                collect_expr_var_refs(pred, &subst, &mut needed_vars);

                let run_float_smt = |prems: &[(Expr, BTreeMap<String, String>)]| -> Result<SmtOutcome, String> {
                    let mut q = self.new_smt_query();
                    self.declare_query_vars(&mut q, smt_int_vars);
                    match val_fsort {
                        crate::smt::SmtSort::Float32 => q.declare_f32(val_sym.clone()),
                        _ => q.declare_f64(val_sym.clone()),
                    }
                    for (p, s) in prems {
                        let _ = q.add_premise_expr(p, s);
                    }
                    q.add_binding_eq(&val_sym, expr, &BTreeMap::new())?;
                    q.set_goal_expr(pred, &subst)?;
                    Ok(q.solve())
                };

                // Stage 1 (strictly sound subset): keep only premises relevant to `needed_vars`
                // and drop dead `(__smt_bind_eq lhs rhs)` bindings for unrelated variables.
                let relevant_prems: Vec<(Expr, BTreeMap<String, String>)> = smt_premises
                    .iter()
                    .filter(|(p, s)| {
                        if let ExprKind::Call { callee, args } = &p.kind {
                            if matches!(&callee.kind, ExprKind::Ident(f) if f == "__smt_bind_eq")
                                && args.len() == 2
                            {
                                let mut lhs_vars = BTreeSet::new();
                                collect_expr_var_refs(&args[0].value, s, &mut lhs_vars);
                                return !lhs_vars.is_disjoint(&needed_vars);
                            }
                        }
                        let mut pvars = BTreeSet::new();
                        collect_expr_var_refs(p, s, &mut pvars);
                        !pvars.is_disjoint(&needed_vars)
                    })
                    .cloned()
                    .collect();

                let stage1_outcome = if relevant_prems.len() < smt_premises.len() {
                    run_float_smt(&relevant_prems)
                } else {
                    Err("skip".into())
                };
                if matches!(stage1_outcome, Ok(SmtOutcome::Proved)) {
                    self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies float refinement `{}`", context, name),
                        tier: ProofTier::L1Smt,
                        span,
                    });
                    return;
                }

                // Stage 2: full premises (required before emitting Counterexample or Unknown!)
                match run_float_smt(smt_premises) {
                    Ok(SmtOutcome::Proved) => {
                        self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies float refinement `{}`", context, name),
                            tier: ProofTier::L1Smt,
                            span,
                        });
                        return;
                    }
                    Ok(SmtOutcome::Counterexample(ce)) => {
                        self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!("{} may violate float refinement `{}`", context, name),
                            span,
                            notes: vec!["counterexample found by L1 SMT (Z3 IEEE-754)".into()],
                            counterexample: ce,
                        });
                        return;
                    }
                    Ok(SmtOutcome::Unknown(msg)) => {
                        if let Some(bounds) = self.collect_bounded_floats_for_expr(expr, env) {
                            if crate::smt::try_prove_bounded_ieee_real_abstraction(
                                expr,
                                effective_pred,
                                &subst,
                                &val_sym,
                                &bounds,
                                smt_premises,
                                &self.smt_pure_fns,
                            ) {
                                self.proofs.push(ProofRecord {
                                    obligation: format!(
                                        "{} satisfies float refinement `{}`",
                                        context, name
                                    ),
                                    tier: ProofTier::L1Smt,
                                    span,
                                });
                                return;
                            }
                        }
                        fail_note = msg;
                    }
                    Err(e) => {
                        fail_note = e;
                    }
                }
            }
            // Fail-Closed: never silently accept an unproved float refinement!
            self.diagnostics.push(Diagnostic {
                code: "E0411".into(),
                message: format!(
                    "unproved float refinement `{}` for {} (Fail-Closed)",
                    name, context
                ),
                span,
                notes: vec![fail_note],
                counterexample: BTreeMap::new(),
            });
            return;
        }

        // Record-level refinement alias fast path (e.g. `type Matrix[R, C] = Tensor2D where self.rows == R && self.cols == C`):
        // Supports `Ident(v)`, `RecordLit { fields }`, and `Call` (instantiating callee `ensures` & return refinement)!
        let pred_uses_self_field = expr_mentions_self_field(pred);
        if pred_uses_self_field {
            let mut extra_smt_premises: Vec<(Expr, BTreeMap<String, String>)> = Vec::new();
            let mut extra_smt_vars: BTreeSet<String> = BTreeSet::new();
            let (l0_res, l1_goal, l1_subst) = if let Some(crs) = self
                .cur_call_ret_syms
                .get(&(expr.span.start, expr.span.end))
                .cloned()
            {
                let mut s = BTreeMap::new();
                s.insert("self".into(), crs.clone());
                (env.check_predicate(pred, Some(&crs)), pred.clone(), s)
            } else {
                match &expr.kind {
                ExprKind::Ident(vname) => {
                    let mut s = BTreeMap::new();
                    s.insert("self".into(), vname.clone());
                    (env.check_predicate(pred, Some(vname)), pred.clone(), s)
                }
                ExprKind::RecordLit { fields, .. } => {
                    let rewritten = substitute_self_fields_from_lit(pred, fields);
                    (env.check_predicate(&rewritten, None), rewritten, BTreeMap::new())
                }
                ExprKind::Call { callee, args } => {
                    let fd_opt = self
                        .cur_resolved_calls
                        .get(&(expr.span.start, expr.span.end))
                        .cloned()
                        .or_else(|| match &callee.kind {
                            ExprKind::Ident(fnm) => self.all_fns.get(fnm).cloned().or_else(|| {
                                if self.is_known_type_name(fnm) {
                                    self.resolve_assoc_method_sig(fnm, "new")
                                } else {
                                    None
                                }
                            }),
                            ExprKind::Field { target, field } => {
                                if let ExprKind::Ident(tname) = &target.kind {
                                    self.resolve_assoc_method_sig(tname, field)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        });
                    if let Some(fdecl) = fd_opt {
                        let mut call_env = env.clone();
                        let res_sym = "__call_res".to_string();
                        extra_smt_vars.insert(res_sym.clone());
                        if let Some(rt) = &fdecl.ret_ty {
                            self.assume_type_facts(
                                &res_sym,
                                rt,
                                &mut call_env,
                                &mut extra_smt_vars,
                                &mut extra_smt_premises,
                            );
                        }
                        if !fdecl.ensures.is_empty() {
                            if let Ok(resolved) = resolve_call_args(&fdecl.params, args, span) {
                                let mut map = BTreeMap::new();
                                map.insert(
                                    "result".to_string(),
                                    Expr { kind: ExprKind::Ident(res_sym.clone()), span },
                                );
                                for (p, ra) in fdecl.params.iter().zip(resolved.iter()) {
                                    map.insert(p.name.clone(), ra.arg.value.clone());
                                }
                                for ens in &fdecl.ensures {
                                    let inst = substitute_expr_idents(ens, &map);
                                    call_env.assume_expr(&inst, None);
                                    extra_smt_premises.push((inst, BTreeMap::new()));
                                }
                            }
                        }
                        let mut s = BTreeMap::new();
                        s.insert("self".into(), res_sym.clone());
                        (call_env.check_predicate(pred, Some(&res_sym)), pred.clone(), s)
                    } else {
                        (L0Result::Unknown, pred.clone(), BTreeMap::new())
                    }
                }
                _ => (L0Result::Unknown, pred.clone(), BTreeMap::new()),
            }
            };
            match l0_res {
                L0Result::Proved => {
                    self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies `{}`", context, name),
                        tier: ProofTier::L0Fast,
                        span,
                    });
                    return;
                }
                L0Result::Disproved(reason) => {
                    self.diagnostics.push(Diagnostic {
                        code: "E0410".into(),
                        message: format!("{} violates refinement type `{}`", context, name),
                        span,
                        notes: vec![reason],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                L0Result::Unknown => {
                    let mut q = self.new_smt_query();
                    self.declare_query_vars(&mut q, smt_int_vars);
                    for v in &extra_smt_vars {
                        if v != "_"
                            && !self.cur_float_sorts.contains_key(v)
                            && !self.cur_bool_vars.contains(v)
                        {
                            q.declare_int(v.clone());
                        }
                    }
                    for (p, s) in smt_premises.iter().chain(extra_smt_premises.iter()) {
                        let _ = q.add_premise_expr(p, s);
                    }
                    if let Err(e) = q.set_goal_expr(&l1_goal, &l1_subst) {
                        self.diagnostics.push(Diagnostic {
                            code: "E0411".into(),
                            message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                            span,
                            notes: vec![e],
                            counterexample: BTreeMap::new(),
                        });
                        return;
                    }
                    match q.solve() {
                        SmtOutcome::Proved => self.proofs.push(ProofRecord {
                            obligation: format!("{} satisfies `{}`", context, name),
                            tier: ProofTier::L1Smt,
                            span,
                        }),
                        SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                            code: "E0410".into(),
                            message: format!("{} may violate refinement type `{}`", context, name),
                            span,
                            notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                            counterexample: ce,
                        }),
                        SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                            code: "E0411".into(),
                            message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                            span,
                            notes: vec![msg],
                            counterexample: BTreeMap::new(),
                        }),
                    }
                    return;
                }
            }
        }

        let val_sym = self.alloc_val_symbol();
        let mut check_env = env.clone();
        check_env.remove_var_and_fields(&val_sym);
        let call_ret_opt = self
            .cur_call_ret_syms
            .get(&(expr.span.start, expr.span.end))
            .cloned();
        if let Some(crs) = &call_ret_opt {
            check_env.rename_symbol(crs, &val_sym);
        } else {
            let abs = env.eval_abs_int(expr, None);
            check_env.set_int(val_sym.clone(), abs);
        }
        if let ExprKind::Ident(vname) = &expr.kind {
            let extra: Vec<String> = env
                .proved_calls
                .iter()
                .filter_map(|c| {
                    let pat = format!("({})", vname);
                    if c.ends_with(&pat) {
                        Some(format!("{}({})", &c[..c.len() - pat.len()], val_sym))
                    } else {
                        None
                    }
                })
                .collect();
            for e in extra {
                check_env.proved_calls.insert(e);
            }
        }

        match check_env.check_predicate(pred, Some(&val_sym)) {
            L0Result::Proved => {
                self.proofs.push(ProofRecord {
                    obligation: format!("{} satisfies `{}`", context, name),
                    tier: ProofTier::L0Fast,
                    span,
                });
            }
            L0Result::Disproved(reason) => {
                self.diagnostics.push(Diagnostic {
                    code: "E0410".into(),
                    message: format!("{} violates refinement type `{}`", context, name),
                    span,
                    notes: vec![reason],
                    counterexample: BTreeMap::new(),
                });
            }
            L0Result::Unknown => {
                let mut q = self.new_smt_query();
                self.declare_query_vars(&mut q, smt_int_vars);
                q.declare_int(val_sym.clone());
                for (p, s) in smt_premises {
                    let _ = q.add_premise_expr(p, s);
                }
                if let Some(crs) = &call_ret_opt {
                    q.declare_int(crs.clone());
                    q.premises.push(format!("(= {} {})", val_sym, crs));
                } else if q.add_binding_eq(&val_sym, expr, &BTreeMap::new()).is_err() {
                    self.diagnostics.push(Diagnostic {
                        code: "E0411".into(),
                        message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                        span,
                        notes: vec!["expression outside supported SMT fragment".into()],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                let mut subst = BTreeMap::new();
                subst.insert("self".into(), val_sym);
                if let Err(e) = q.set_goal_expr(pred, &subst) {
                    self.diagnostics.push(Diagnostic {
                        code: "E0411".into(),
                        message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                        span,
                        notes: vec![e],
                        counterexample: BTreeMap::new(),
                    });
                    return;
                }
                match q.solve() {
                    SmtOutcome::Proved => self.proofs.push(ProofRecord {
                        obligation: format!("{} satisfies `{}`", context, name),
                        tier: ProofTier::L1Smt,
                        span,
                    }),
                    SmtOutcome::Counterexample(ce) => self.diagnostics.push(Diagnostic {
                        code: "E0410".into(),
                        message: format!("{} may violate refinement type `{}`", context, name),
                        span,
                        notes: vec!["counterexample found by L1 SMT (Z3)".into()],
                        counterexample: ce,
                    }),
                    SmtOutcome::Unknown(msg) => self.diagnostics.push(Diagnostic {
                        code: "E0411".into(),
                        message: format!("unproved refinement `{}` for {} (Fail-Closed)", name, context),
                        span,
                        notes: vec![msg],
                        counterexample: BTreeMap::new(),
                    }),
                }
            }
        }
    }

}
