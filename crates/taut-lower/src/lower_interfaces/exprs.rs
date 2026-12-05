use super::*;

impl LowerCtx {
    pub(super) fn lower_expr(
        &mut self,
        expr: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
        expected_ty: Option<&TypeExpr>,
    ) -> Expr {
        let sp = expr.span;
        let kind = match &expr.kind {
            ExprKind::Float(x) => {
                if let Some(exp) = expected_ty {
                    if matches!(self.resolve_alias(exp), TypeExpr::Named { ref name, .. } if name == "Float32") {
                        return Expr {
                            kind: ExprKind::Cast {
                                expr: Box::new(Expr {
                                    kind: ExprKind::Float(*x),
                                    span: sp,
                                }),
                                ty: named_ty("Float32"),
                            },
                            span: sp,
                        };
                    }
                }
                ExprKind::Float(*x)
            }
            ExprKind::Ident(s) => {
                if self.boxed_cells.contains_key(s) {
                    return Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(Expr {
                                kind: ExprKind::Ident("__cell_get".into()),
                                span: sp,
                            }),
                            args: vec![CallArg {
                                name: None,
                                value: Expr {
                                    kind: ExprKind::Ident(s.clone()),
                                    span: sp,
                                },
                            }],
                        },
                        span: sp,
                    };
                }
                if !var_types.contains_key(s) {
                    if let Some((_, cval)) = self.consts.get(s).cloned() {
                        return self.lower_expr(&cval, var_types, ret_ty, expected_ty);
                    }
                }
                ExprKind::Ident(s.clone())
            }
            ExprKind::Unsafe(b) => {
                let mut lv = var_types.clone();
                ExprKind::Block(self.lower_block(b, &mut lv, expected_ty))
            }
            ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
                expr: Box::new(self.lower_expr(inner, var_types, ret_ty, None)),
                ty: ty.clone(),
            },
            ExprKind::TryCast { expr: inner, ty } => {
                let src_ty = self.infer_expr_ty(inner, var_types);
                let lv = self.lower_expr(inner, var_types, ret_ty, None);
                if self.is_refinement_cast_infallible(&src_ty, ty, sp) {
                    let cast_v = if self.resolve_alias(&src_ty).display_name()
                        != self.resolve_alias(ty).display_name()
                    {
                        Expr {
                            kind: ExprKind::Cast {
                                expr: Box::new(lv),
                                ty: ty.clone(),
                            },
                            span: sp,
                        }
                    } else {
                        lv
                    };
                    return Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(Expr {
                                kind: ExprKind::Ident("Ok".into()),
                                span: sp,
                            }),
                            args: vec![CallArg {
                                name: None,
                                value: cast_v,
                            }],
                        },
                        span: sp,
                    };
                }
                return self.lower_fallible_refinement_check(
                    lv, &src_ty, ty, var_types, ret_ty, sp,
                );
            }
            ExprKind::ArrayRepeat { value, len } => {
                let exp_elem = match expected_ty.map(|t| self.resolve_alias(t)) {
                    Some(TypeExpr::Array { elem, .. }) => Some(*elem),
                    _ => None,
                };
                ExprKind::ArrayRepeat {
                    value: Box::new(self.lower_expr(value, var_types, ret_ty, exp_elem.as_ref())),
                    len: *len,
                }
            }
            ExprKind::Binary { op, left, right } => {
                let arith_exp = if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                ) {
                    expected_ty
                } else {
                    None
                };
                let ll0 = self.lower_expr(left, var_types, ret_ty, arith_exp);
                let l_inferred = self.infer_expr_ty(&ll0, var_types);
                let r_exp = if matches!(self.resolve_alias(&l_inferred), TypeExpr::Named { ref name, .. } if name == "Float32") {
                    Some(named_ty("Float32"))
                } else {
                    arith_exp.cloned()
                };
                let lr = self.lower_expr(right, var_types, ret_ty, r_exp.as_ref());
                let r_inferred = self.infer_expr_ty(&lr, var_types);
                let ll = if matches!(left.kind, ExprKind::Float(_))
                    && matches!(self.resolve_alias(&r_inferred), TypeExpr::Named { ref name, .. } if name == "Float32")
                    && !matches!(self.resolve_alias(&l_inferred), TypeExpr::Named { ref name, .. } if name == "Float32")
                {
                    self.lower_expr(left, var_types, ret_ty, Some(&named_ty("Float32")))
                } else {
                    ll0
                };
                // First-class SIMD arithmetic/bitwise operators (+, -, *, /, ^) lower directly to
                // simd_*_binop builtins so LLVM AOT fuses them in vector registers with zero boxing.
                let l_simd_ty = self.resolve_alias(&self.infer_expr_ty(&ll, var_types));
                if let Some(sk) = taut_syntax::layout::SimdKind::from_type_expr(&l_simd_ty) {
                    if let Some((builtin, code)) = sk.binop_builtin(*op) {
                        return Expr {
                            kind: ExprKind::Call {
                                callee: Box::new(Expr {
                                    kind: ExprKind::Ident(builtin.to_string()),
                                    span: sp,
                                }),
                                args: vec![
                                    CallArg { name: None, value: ll },
                                    CallArg { name: None, value: lr },
                                    CallArg {
                                        name: None,
                                        value: Expr { kind: ExprKind::Int(code), span: sp },
                                    },
                                ],
                            },
                            span: sp,
                        };
                    }
                }
                if let Some(op_method) = match op {
                    BinOp::Add => Some("add"),
                    BinOp::Sub => Some("sub"),
                    BinOp::Mul => Some("mul"),
                    BinOp::Div => Some("div"),
                    BinOp::MatMul => Some("matmul"),
                    _ => None,
                } {
                    if let Some(call_expr) = self.lower_user_op(op_method, ll.clone(), Some(lr.clone()), var_types, sp) {
                        return call_expr;
                    }
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    let lty = self.infer_expr_ty(&ll, var_types);
                    let lbase = self.resolve_alias(&lty);
                    if let TypeExpr::Named { name, args: rargs, .. } = &lbase {
                        let is_prim = ScalarKind::from_name(name).is_some()
                            || self.bitfields.contains_key(name)
                            || matches!(
                                name.as_str(),
                                "Bool" | "Text" | "Any" | "Ptr" | "MutPtr" | "CStr"
                            );
                        if !is_prim {
                            let lookup_name = if let TypeExpr::Named { name: orig, .. } = &lty {
                                if self.has_concrete_method(orig, "eq") {
                                    orig.clone()
                                } else {
                                    name.clone()
                                }
                            } else {
                                name.clone()
                            };
                            let eq_rhs = vec![CallArg { name: None, value: lr.clone() }];
                            if let Some(mname) = self.resolve_concrete_method(
                                &lookup_name,
                                "eq",
                                true,
                                &[],
                                &eq_rhs,
                                var_types,
                            ) {
                                let full_args = vec![
                                    CallArg { name: None, value: ll },
                                    CallArg { name: None, value: lr },
                                ];
                                let final_fn = if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                    let mut subst = BTreeMap::new();
                                    for (tp, ra) in tmpl.type_params.iter().zip(rargs.iter()) {
                                        if ra.display_name() != "Any" {
                                            subst.insert(tp.clone(), ra.clone());
                                        }
                                    }
                                    let inferred = self.infer_generic_subst(&tmpl, &[], &full_args, var_types);
                                    for (k, v) in inferred {
                                        subst.entry(k).or_insert(v);
                                    }
                                    self.ensure_monomorphized(&mname, &subst).unwrap_or(mname)
                                } else {
                                    mname
                                };
                                let call_expr = Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident(final_fn),
                                            span: sp,
                                        }),
                                        args: full_args,
                                    },
                                    span: sp,
                                };
                                return if *op == BinOp::Ne {
                                    Expr {
                                        kind: ExprKind::Unary {
                                            op: UnOp::Not,
                                            expr: Box::new(call_expr),
                                        },
                                        span: sp,
                                    }
                                } else {
                                    call_expr
                                };
                            }
                        }
                    }
                }
                ExprKind::Binary {
                    op: *op,
                    left: Box::new(ll),
                    right: Box::new(lr),
                }
            }
            ExprKind::Unary { op, expr: inner } => {
                let inner_exp = if matches!(op, UnOp::Neg | UnOp::BitNot) {
                    expected_ty
                } else {
                    None
                };
                let li = self.lower_expr(inner, var_types, ret_ty, inner_exp);
                if matches!(op, UnOp::Neg) {
                    if let Some(call_expr) = self.lower_user_op("neg", li.clone(), None, var_types, sp) {
                        return call_expr;
                    }
                }
                ExprKind::Unary {
                    op: *op,
                    expr: Box::new(li),
                }
            }
            ExprKind::Field { target, field } => {
                let lt = self.lower_expr(target, var_types, ret_ty, None);
                let tty = self.resolve_alias(&self.infer_expr_ty(&lt, var_types));
                if let TypeExpr::Named { name: bname, .. } = &tty {
                    if let Some(bl) = self.bitfields.get(bname).cloned() {
                        if let Some(fl) = bl.fields.iter().find(|f| f.name == *field) {
                            let bty = named_ty(bl.backing.canonical_name());
                            let shifted = if fl.bit_offset == 0 {
                                lt
                            } else {
                                Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Shr,
                                        left: Box::new(lt),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(fl.bit_offset as i64),
                                            span: sp,
                                        }),
                                    },
                                    span: sp,
                                }
                            };
                            return Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::BitAnd,
                                    left: Box::new(shifted),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Cast {
                                            expr: Box::new(Expr {
                                                kind: ExprKind::Int(fl.mask as i64),
                                                span: sp,
                                            }),
                                            ty: bty,
                                        },
                                        span: sp,
                                    }),
                                },
                                span: sp,
                            };
                        }
                    }
                }
                ExprKind::Field {
                    target: Box::new(lt),
                    field: field.clone(),
                }
            }
            ExprKind::Index { target, index } => {
                let lt = self.lower_expr(target, var_types, ret_ty, None);
                let li = self.lower_expr(index, var_types, ret_ty, None);
                if let Some(call_expr) = self.lower_user_op("index", lt.clone(), Some(li.clone()), var_types, sp) {
                    return call_expr;
                }
                ExprKind::Index {
                    target: Box::new(lt),
                    index: Box::new(li),
                }
            }
            ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
                target: Box::new(self.lower_expr(target, var_types, ret_ty, None)),
                index: *index,
            },
            ExprKind::Range { start, end } => ExprKind::Tuple(vec![
                self.lower_expr(start, var_types, ret_ty, None),
                self.lower_expr(end, var_types, ret_ty, None),
            ]),
            ExprKind::Try(inner) => {
                let li = self.lower_expr(inner, var_types, ret_ty, None);
                let ity = self.resolve_alias(&self.infer_expr_ty(&li, var_types));
                let is_opt = matches!(&ity, TypeExpr::Named { name, .. } if name == "Option")
                    || (!matches!(&ity, TypeExpr::Named { name, .. } if name == "Result")
                        && ret_ty
                            .map(|t| self.resolve_alias(t))
                            .is_some_and(|t| matches!(t, TypeExpr::Named { name, .. } if name == "Option")));
                let id = self.fresh_id();
                let vname = format!("__try_v_{}", id);
                if is_opt {
                    ExprKind::Match {
                        scrutinee: Box::new(li),
                        arms: vec![
                            MatchArm {
                                patterns: vec![Pattern::Variant {
                                    name: "Some".into(),
                                    binding: Some(vname.clone()),
                                    span: sp,
                                }],
                                guard: None,
                                body: Expr {
                                    kind: ExprKind::Ident(vname),
                                    span: sp,
                                },
                                span: sp,
                            },
                            MatchArm {
                                patterns: vec![Pattern::Variant {
                                    name: "None".into(),
                                    binding: None,
                                    span: sp,
                                }],
                                guard: None,
                                body: Expr {
                                    kind: ExprKind::Block(Block {
                                        stmts: vec![Stmt::Return {
                                            value: Some(Expr {
                                                kind: ExprKind::Ident("None".into()),
                                                span: sp,
                                            }),
                                            span: sp,
                                        }],
                                        tail: None,
                                        span: sp,
                                    }),
                                    span: sp,
                                },
                                span: sp,
                            },
                        ],
                    }
                } else {
                    let ename = format!("__try_e_{}", id);
                    ExprKind::Match {
                        scrutinee: Box::new(li),
                        arms: vec![
                            MatchArm {
                                patterns: vec![Pattern::Variant {
                                    name: "Ok".into(),
                                    binding: Some(vname.clone()),
                                    span: sp,
                                }],
                                guard: None,
                                body: Expr {
                                    kind: ExprKind::Ident(vname),
                                    span: sp,
                                },
                                span: sp,
                            },
                            MatchArm {
                                patterns: vec![Pattern::Variant {
                                    name: "Err".into(),
                                    binding: Some(ename.clone()),
                                    span: sp,
                                }],
                                guard: None,
                                body: Expr {
                                    kind: ExprKind::Block(Block {
                                        stmts: vec![Stmt::Return {
                                            value: Some(Expr {
                                                kind: ExprKind::Call {
                                                    callee: Box::new(Expr {
                                                        kind: ExprKind::Ident("Err".into()),
                                                        span: sp,
                                                    }),
                                                    args: vec![CallArg {
                                                        name: None,
                                                        value: Expr {
                                                            kind: ExprKind::Ident(ename),
                                                            span: sp,
                                                        },
                                                    }],
                                                },
                                                span: sp,
                                            }),
                                            span: sp,
                                        }],
                                        tail: None,
                                        span: sp,
                                    }),
                                    span: sp,
                                },
                                span: sp,
                            },
                        ],
                    }
                }
            }
            ExprKind::Lambda {
                params,
                ret_ty: lam_ret,
                body,
            } => {
                return self.lower_lambda(params, lam_ret.as_ref(), body, var_types, expected_ty, sp);
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                // Bitfield literal -> packed unboxed unsigned integer!
                if let Some(bl) = self.bitfields.get(name).cloned() {
                    let bty = named_ty(bl.backing.canonical_name());
                    let mut acc = Expr {
                        kind: ExprKind::Cast {
                            expr: Box::new(Expr {
                                kind: ExprKind::Int(0),
                                span: sp,
                            }),
                            ty: bty.clone(),
                        },
                        span: sp,
                    };
                    for (fname, fval) in fields {
                        if let Some(fl) = bl.fields.iter().find(|f| f.name == *fname) {
                            let lv = self.lower_expr(fval, var_types, ret_ty, Some(&bty));
                            let masked = Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::BitAnd,
                                    left: Box::new(Expr {
                                        kind: ExprKind::Cast {
                                            expr: Box::new(lv),
                                            ty: bty.clone(),
                                        },
                                        span: sp,
                                    }),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Cast {
                                            expr: Box::new(Expr {
                                                kind: ExprKind::Int(fl.mask as i64),
                                                span: sp,
                                            }),
                                            ty: bty.clone(),
                                        },
                                        span: sp,
                                    }),
                                },
                                span: sp,
                            };
                            let shifted = if fl.bit_offset == 0 {
                                masked
                            } else {
                                Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Shl,
                                        left: Box::new(masked),
                                        right: Box::new(Expr {
                                            kind: ExprKind::Int(fl.bit_offset as i64),
                                            span: sp,
                                        }),
                                    },
                                    span: sp,
                                }
                            };
                            acc = Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::BitOr,
                                    left: Box::new(acc),
                                    right: Box::new(shifted),
                                },
                                span: sp,
                            };
                        }
                    }
                    return acc;
                }
                let rec_opt = self
                    .records
                    .get(name)
                    .or_else(|| self.generic_records.get(name))
                    .cloned();
                let mut rec_subst = BTreeMap::new();
                if let (Some(rec), Some(TypeExpr::Named { name: en, args: ea, .. })) =
                    (&rec_opt, expected_ty)
                {
                    if en == name && !rec.type_params.is_empty() {
                        for (tp, ta) in rec.type_params.iter().zip(ea.iter()) {
                            rec_subst.insert(tp.clone(), ta.clone());
                        }
                    }
                }
                let union_opt = self.unions.get(name).cloned();
                let new_fields = fields
                    .iter()
                    .filter(|(k, _)| {
                        !rec_opt
                            .as_ref()
                            .is_some_and(|rec| rec.fields.iter().any(|f| f.name == *k && f.is_ghost))
                    })
                    .map(|(k, v)| {
                        let f_expected = rec_opt
                            .as_ref()
                            .and_then(|rec| {
                                rec.fields.iter().find(|f| f.name == *k).map(|fd| {
                                    if rec_subst.is_empty() {
                                        fd.ty.clone()
                                    } else {
                                        subst_type(&fd.ty, &rec_subst)
                                    }
                                })
                            })
                            .or_else(|| {
                                union_opt.as_ref().and_then(|u| {
                                    u.fields.iter().find(|f| f.name == *k).map(|fd| fd.ty.clone())
                                })
                            });
                        let mut lv = self.lower_expr(v, var_types, ret_ty, f_expected.as_ref());
                        if let Some(fty) = &f_expected {
                            let aty = self.infer_expr_ty(&lv, var_types);
                            lv = self.maybe_box_dyn(lv, fty, &aty);
                        }
                        (k.clone(), lv)
                    })
                    .collect();
                ExprKind::RecordLit {
                    name: name.clone(),
                    version: version.clone(),
                    fields: new_fields,
                }
            }
            ExprKind::Tuple(es) => ExprKind::Tuple(
                es.iter()
                    .map(|e| self.lower_expr(e, var_types, ret_ty, None))
                    .collect(),
            ),
            ExprKind::List(es) => ExprKind::List(
                es.iter()
                    .map(|e| self.lower_expr(e, var_types, ret_ty, None))
                    .collect(),
            ),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let lc = self.lower_expr(cond, var_types, ret_ty, None);
                let mut tv = var_types.clone();
                let lt = self.lower_block(then_block, &mut tv, expected_ty);
                let le = else_branch
                    .as_ref()
                    .map(|eb| Box::new(self.lower_expr(eb, var_types, ret_ty, expected_ty)));
                ExprKind::If {
                    cond: Box::new(lc),
                    then_block: lt,
                    else_branch: le,
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let ls = self.lower_expr(scrutinee, var_types, ret_ty, None);
                let st = self.infer_expr_ty(&ls, var_types);
                let mut new_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    let mut av = var_types.clone();
                    self.bind_arm_vars(&st, arm, &mut av);
                    let lg = arm
                        .guard
                        .as_ref()
                        .map(|g| self.lower_expr(g, &av, ret_ty, None));
                    let lb = self.lower_expr(&arm.body, &av, ret_ty, expected_ty);
                    new_arms.push(MatchArm {
                        patterns: arm.patterns.clone(),
                        guard: lg,
                        body: lb,
                        span: arm.span,
                    });
                }
                ExprKind::Match {
                    scrutinee: Box::new(ls),
                    arms: new_arms,
                }
            }
            ExprKind::Block(b) => {
                let mut lv = var_types.clone();
                ExprKind::Block(self.lower_block(b, &mut lv, expected_ty))
            }
            ExprKind::Await(inner) => {
                ExprKind::Await(Box::new(self.lower_expr(inner, var_types, ret_ty, None)))
            }
            ExprKind::Call { callee, args } => {
                return self.lower_expr_call(callee, args, var_types, ret_ty, expected_ty, sp);
            }
            other => other.clone(),
        };
        Expr { kind, span: sp }
    }

    #[inline(never)]
    #[allow(clippy::borrowed_box, clippy::ptr_arg)]
    pub(super) fn lower_expr_call(
        &mut self,
        callee: &Box<Expr>,
        args: &Vec<CallArg>,
        var_types: &BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
        expected_ty: Option<&TypeExpr>,
        sp: Span,
    ) -> Expr {
        let kind = match &callee.kind {
                    // 1. Explicit generic call `decode[Order](raw)` or layout/ptr/chan intrinsics
                    ExprKind::GenericInst { expr: inner, type_args } => {
                        if let ExprKind::Ident(fname) = &inner.kind {
                            if fname == "refine_cast" && type_args.len() == 1 && args.len() == 1 {
                                let dst_ty = &type_args[0];
                                let src_ty = self.infer_expr_ty(&args[0].value, var_types);
                                let lv = self.lower_expr(&args[0].value, var_types, ret_ty, None);
                                if self.is_refinement_cast_infallible(&src_ty, dst_ty, sp) {
                                    if self.resolve_alias(&src_ty).display_name()
                                        != self.resolve_alias(dst_ty).display_name()
                                    {
                                        return Expr {
                                            kind: ExprKind::Cast {
                                                expr: Box::new(lv),
                                                ty: dst_ty.clone(),
                                            },
                                            span: sp,
                                        };
                                    }
                                    return lv;
                                }
                                return self.lower_fallible_refinement_check(
                                    lv, &src_ty, dst_ty, var_types, ret_ty, sp,
                                );
                            }
                            if fname == "size_of" && args.is_empty() {
                                let sz = type_args
                                    .first()
                                    .map(|t| self.layout.size_and_align(t).0 as i64)
                                    .unwrap_or(8);
                                return Expr {
                                    kind: ExprKind::Cast {
                                        expr: Box::new(Expr {
                                            kind: ExprKind::Int(sz),
                                            span: sp,
                                        }),
                                        ty: named_ty("USize"),
                                    },
                                    span: sp,
                                };
                            }
                            if fname == "align_of" && args.is_empty() {
                                let al = type_args
                                    .first()
                                    .map(|t| self.layout.size_and_align(t).1 as i64)
                                    .unwrap_or(8);
                                return Expr {
                                    kind: ExprKind::Cast {
                                        expr: Box::new(Expr {
                                            kind: ExprKind::Int(al),
                                            span: sp,
                                        }),
                                        ty: named_ty("USize"),
                                    },
                                    span: sp,
                                };
                            }
                            if fname == "null_ptr" && args.is_empty() {
                                let target_ty = generic_ty(
                                    "MutPtr",
                                    vec![type_args.first().cloned().unwrap_or_else(|| named_ty("CVoid"))],
                                );
                                return Expr {
                                    kind: ExprKind::Cast {
                                        expr: Box::new(Expr {
                                            kind: ExprKind::Int(0),
                                            span: sp,
                                        }),
                                        ty: target_ty,
                                    },
                                    span: sp,
                                };
                            }
                            if fname == "chan_new" && args.is_empty() {
                                let is_rc = type_args
                                    .first()
                                    .is_some_and(|t| self.type_is_rc(t));
                                return Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident("chan_new".into()),
                                            span: callee.span,
                                        }),
                                        args: vec![CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Int(if is_rc { 1 } else { 0 }),
                                                span: sp,
                                            },
                                        }],
                                    },
                                    span: sp,
                                };
                            }
                            if fname == "chan_bounded" && args.len() == 1 {
                                let is_rc = type_args
                                    .first()
                                    .is_some_and(|t| self.type_is_rc(t));
                                let lcap = self.lower_expr(&args[0].value, var_types, ret_ty, None);
                                return Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident("chan_bounded".into()),
                                            span: callee.span,
                                        }),
                                        args: vec![
                                            CallArg { name: None, value: lcap },
                                            CallArg {
                                                name: None,
                                                value: Expr {
                                                    kind: ExprKind::Int(if is_rc { 1 } else { 0 }),
                                                    span: sp,
                                                },
                                            },
                                        ],
                                    },
                                    span: sp,
                                };
                            }
                            let resolved_gen_fn = self
                                .resolve_fn_overload(fname, type_args, args, var_types, inner.span)
                                .unwrap_or_else(|| fname.clone());
                            if let Some(tmpl) = self.generic_templates.get(&resolved_gen_fn).cloned() {
                                let mut subst = BTreeMap::new();
                                for (tp, ta) in tmpl.type_params.iter().zip(type_args.iter()) {
                                    if ta.display_name() != "Any" {
                                        subst.insert(tp.clone(), ta.clone());
                                    }
                                }
                                let mut lowered_args = self.lower_args_for_params(
                                    &tmpl.params,
                                    args,
                                    &tmpl.type_params,
                                    &mut subst,
                                    var_types,
                                    ret_ty,
                                    sp,
                                );
                                if let Some(mono) = self.ensure_monomorphized(&resolved_gen_fn, &subst) {
                                    self.box_call_args(&mono, &mut lowered_args, var_types);
                                    return Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident(mono),
                                                span: callee.span,
                                            }),
                                            args: lowered_args,
                                        },
                                        span: sp,
                                    };
                                }
                            } else if !var_types.contains_key(fname) && self.is_known_type(fname) {
                                if let Some(mname) = self.resolve_concrete_method(
                                    fname, "new", false, type_args, args, var_types,
                                ) {
                                    let (final_fn, mut lowered_args) =
                                        if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                            let mut subst = BTreeMap::new();
                                            for (tp, ta) in tmpl.type_params.iter().zip(type_args.iter()) {
                                                if ta.display_name() != "Any" {
                                                    subst.insert(tp.clone(), ta.clone());
                                                }
                                            }
                                            let largs = self.lower_args_for_params(
                                                &tmpl.params,
                                                args,
                                                &tmpl.type_params,
                                                &mut subst,
                                                var_types,
                                                ret_ty,
                                                sp,
                                            );
                                            if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                                self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                            }
                                            (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                        } else {
                                            let params: Vec<ParamDecl> = self
                                                .fn_sigs
                                                .get(&mname)
                                                .map(|s| s.params.clone())
                                                .unwrap_or_default();
                                            let mut es = BTreeMap::new();
                                            let largs = self.lower_args_for_params(&params, args, &[], &mut es, var_types, ret_ty, sp);
                                            (mname, largs)
                                        };
                                    self.box_call_args(&final_fn, &mut lowered_args, var_types);
                                    return Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident(final_fn),
                                                span: callee.span,
                                            }),
                                            args: lowered_args,
                                        },
                                        span: sp,
                                    };
                                }
                            }
                        } else if let ExprKind::Field { target, field } = &inner.kind {
                            // 1a. Associated generic method `Type.method[T](args)`
                            if let ExprKind::Ident(tname) = &target.kind {
                                if !var_types.contains_key(tname) && self.is_known_type(tname) {
                                    if let Some(mname) = self.resolve_concrete_method(
                                        tname, field, false, type_args, args, var_types,
                                    ) {
                                        let (final_fn, mut lowered_args) =
                                            if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                                let mut subst = BTreeMap::new();
                                                for (tp, ta) in tmpl.type_params.iter().zip(type_args.iter()) {
                                                    if ta.display_name() != "Any" {
                                                        subst.insert(tp.clone(), ta.clone());
                                                    }
                                                }
                                                let largs = self.lower_args_for_params(
                                                    &tmpl.params,
                                                    args,
                                                    &tmpl.type_params,
                                                    &mut subst,
                                                    var_types,
                                                    ret_ty,
                                                    sp,
                                                );
                                                if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                                    self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                                }
                                                (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                            } else {
                                                let params: Vec<ParamDecl> = self
                                                    .fn_sigs
                                                    .get(&mname)
                                                    .map(|s| s.params.clone())
                                                    .unwrap_or_default();
                                                let mut es = BTreeMap::new();
                                                let largs = self.lower_args_for_params(&params, args, &[], &mut es, var_types, ret_ty, sp);
                                                (mname, largs)
                                            };
                                        self.box_call_args(&final_fn, &mut lowered_args, var_types);
                                        return Expr {
                                            kind: ExprKind::Call {
                                                callee: Box::new(Expr {
                                                    kind: ExprKind::Ident(final_fn),
                                                    span: callee.span,
                                                }),
                                                args: lowered_args,
                                            },
                                            span: sp,
                                        };
                                    }
                                }
                            }
                            // 1b. Receiver generic method `ctx.json_body[T](args)`
                            let lowered_target = self.lower_expr(target, var_types, ret_ty, None);
                            let recv_ty = self.infer_expr_ty(target, var_types);
                            let recv_base = self.resolve_alias(&recv_ty);
                            if let TypeExpr::Named { name, args: rargs, .. } = &recv_base {
                                let lookup_name = if let TypeExpr::Named { name: orig, .. } = &recv_ty {
                                    if self.has_concrete_method(orig, field) {
                                        orig.clone()
                                    } else {
                                        name.clone()
                                    }
                                } else {
                                    name.clone()
                                };
                                if let Some(mname) = self.resolve_concrete_method(
                                    &lookup_name,
                                    field,
                                    true,
                                    type_args,
                                    args,
                                    var_types,
                                ) {
                                    let (final_fn, lowered_args) =
                                        if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                            let mut subst = BTreeMap::new();
                                            for (tp, ra) in tmpl.type_params.iter().zip(rargs.iter()) {
                                                if ra.display_name() != "Any" {
                                                    subst.insert(tp.clone(), ra.clone());
                                                }
                                            }
                                            if let Some(self_p) = tmpl.params.first() {
                                                self.unify_type_params(&self_p.ty, &recv_base, &tmpl.type_params, &mut subst);
                                            }
                                            let unbound_tps: Vec<String> = tmpl
                                                .type_params
                                                .iter()
                                                .filter(|tp| !subst.contains_key(*tp))
                                                .cloned()
                                                .collect();
                                            for (tp, ta) in unbound_tps.iter().zip(type_args.iter()) {
                                                if ta.display_name() != "Any" {
                                                    subst.insert(tp.clone(), ta.clone());
                                                }
                                            }
                                            let explicit_params: Vec<ParamDecl> =
                                                tmpl.params.iter().skip(1).cloned().collect();
                                            let largs = self.lower_args_for_params(
                                                &explicit_params,
                                                args,
                                                &tmpl.type_params,
                                                &mut subst,
                                                var_types,
                                                ret_ty,
                                                sp,
                                            );
                                            if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                                self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                            }
                                            (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                        } else {
                                            let explicit_params: Vec<ParamDecl> = self
                                                .fn_sigs
                                                .get(&mname)
                                                .map(|s| s.params.iter().skip(1).cloned().collect())
                                                .unwrap_or_default();
                                            let mut es = BTreeMap::new();
                                            let largs = self.lower_args_for_params(
                                                &explicit_params,
                                                args,
                                                &[],
                                                &mut es,
                                                var_types,
                                                ret_ty,
                                                sp,
                                            );
                                            (mname, largs)
                                        };
                                    let mut full_args = Vec::with_capacity(lowered_args.len() + 1);
                                    full_args.push(CallArg {
                                        name: None,
                                        value: lowered_target,
                                    });
                                    full_args.extend(lowered_args);
                                    self.box_call_args(&final_fn, &mut full_args, var_types);
                                    return Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident(final_fn),
                                                span: callee.span,
                                            }),
                                            args: full_args,
                                        },
                                        span: sp,
                                    };
                                }
                            }
                        }
                        let lowered_args: Vec<CallArg> = args
                            .iter()
                            .map(|a| CallArg {
                                name: a.name.clone(),
                                value: self.lower_expr(&a.value, var_types, ret_ty, None),
                            })
                            .collect();
                        ExprKind::Call {
                            callee: callee.clone(),
                            args: lowered_args,
                        }
                    }
                    // 2. Direct function call OR indirect closure variable call!
                    ExprKind::Ident(fname) => {
                        if fname == "c_fn_ptr" && args.len() == 1 {
                            if let ExprKind::Ident(target) = &args[0].value.kind {
                                self.c_callbacks.insert(target.clone());
                            }
                            return Expr {
                                kind: ExprKind::Call {
                                    callee: callee.clone(),
                                    args: args.clone(),
                                },
                                span: sp,
                            };
                        }
                        if fname == "offset_of" && args.len() == 2 {
                            let off = if let (ExprKind::Ident(tname), ExprKind::Str(field_name)) =
                                (&args[0].value.kind, &args[1].value.kind)
                            {
                                self.layout.offset_of(tname, field_name).unwrap_or(0) as i64
                            } else {
                                0
                            };
                            return Expr {
                                kind: ExprKind::Cast {
                                    expr: Box::new(Expr {
                                        kind: ExprKind::Int(off),
                                        span: sp,
                                    }),
                                    ty: named_ty("USize"),
                                },
                                span: sp,
                            };
                        }
                        if fname == "mutex_new" && args.len() == 1 {
                            let lv = self.lower_expr(&args[0].value, var_types, ret_ty, None);
                            let vty = self.infer_expr_ty(&lv, var_types);
                            let is_rc = if self.type_is_rc(&vty) { 1 } else { 0 };
                            return Expr {
                                kind: ExprKind::Call {
                                    callee: callee.clone(),
                                    args: vec![
                                        CallArg { name: None, value: lv },
                                        CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Int(is_rc),
                                                span: sp,
                                            },
                                        },
                                    ],
                                },
                                span: sp,
                            };
                        }
                        if fname == "chan_new" && args.is_empty() {
                            let is_rc = match expected_ty.map(|t| self.resolve_alias(t)) {
                                Some(TypeExpr::Named { name, args: ca, .. })
                                    if name == "Channel" && !ca.is_empty() =>
                                {
                                    if self.type_is_rc(&ca[0]) { 1 } else { 0 }
                                }
                                _ => 0,
                            };
                            return Expr {
                                kind: ExprKind::Call {
                                    callee: callee.clone(),
                                    args: vec![CallArg {
                                        name: None,
                                        value: Expr {
                                            kind: ExprKind::Int(is_rc),
                                            span: sp,
                                        },
                                    }],
                                },
                                span: sp,
                            };
                        }
                        if fname == "chan_bounded" && args.len() == 1 {
                            let is_rc = match expected_ty.map(|t| self.resolve_alias(t)) {
                                Some(TypeExpr::Named { name, args: ca, .. })
                                    if name == "Channel" && !ca.is_empty() =>
                                {
                                    if self.type_is_rc(&ca[0]) { 1 } else { 0 }
                                }
                                _ => 0,
                            };
                            let lcap = self.lower_expr(&args[0].value, var_types, ret_ty, None);
                            return Expr {
                                kind: ExprKind::Call {
                                    callee: callee.clone(),
                                    args: vec![
                                        CallArg { name: None, value: lcap },
                                        CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Int(is_rc),
                                                span: sp,
                                            },
                                        },
                                    ],
                                },
                                span: sp,
                            };
                        }
                        if fname == "ptr_add" && args.len() == 2 {
                            let lp = self.lower_expr(&args[0].value, var_types, ret_ty, None);
                            let ln = self.lower_expr(&args[1].value, var_types, ret_ty, None);
                            let elem_sz = match self.resolve_alias(&self.infer_expr_ty(&lp, var_types)) {
                                TypeExpr::Named { name, args: pa, .. }
                                    if (name == "Ptr" || name == "MutPtr") && !pa.is_empty() =>
                                {
                                    self.layout.size_and_align(&pa[0]).0.max(1) as i64
                                }
                                _ => 1,
                            };
                            return Expr {
                                kind: ExprKind::Call {
                                    callee: Box::new(Expr {
                                        kind: ExprKind::Ident("__ptr_add".into()),
                                        span: callee.span,
                                    }),
                                    args: vec![
                                        CallArg { name: None, value: lp },
                                        CallArg { name: None, value: ln },
                                        CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Int(elem_sz),
                                                span: sp,
                                            },
                                        },
                                    ],
                                },
                                span: sp,
                            };
                        }
                        // 2a. Local variable / parameter of type `fn(...)` -> `__call_closure(fname, args...)`
                        //     OR callable object defining `call(self, ...)` -> `Type__call(fname, args...)`
                        if let Some(vty) = var_types.get(fname).cloned() {
                            if let TypeExpr::Fn { params: fparams, .. } = self.resolve_alias(&vty) {
                                let mut empty_subst = BTreeMap::new();
                                let lowered_args = self.lower_args_two_pass(
                                    args,
                                    &fparams,
                                    &[],
                                    &mut empty_subst,
                                    var_types,
                                    ret_ty,
                                );
                                let mut call_args = Vec::with_capacity(1 + lowered_args.len());
                                call_args.push(CallArg {
                                    name: None,
                                    value: (**callee).clone(),
                                });
                                call_args.extend(lowered_args);
                                return Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident("__call_closure".into()),
                                            span: callee.span,
                                        }),
                                        args: call_args,
                                    },
                                    span: sp,
                                };
                            }
                            let lowered_recv = self.lower_expr(callee, var_types, ret_ty, None);
                            if let Some(call_expr) = self.lower_callable_object_call(
                                callee,
                                lowered_recv,
                                &vty,
                                args,
                                var_types,
                                ret_ty,
                                expected_ty,
                                callee.span,
                                sp,
                            ) {
                                return call_expr;
                            }
                        }
                        // 2a2. Built-in variadic polymorphic `print(x, ...)` (only when no visible user/imported `print` exists)
                        if fname == "print"
                            && !args.is_empty()
                            && !self.has_visible_fn_overload("print", callee.span)
                            && !self.extern_fns.contains_key("print")
                            && !var_types.contains_key("print")
                        {
                            let mut print_calls: Vec<Expr> = Vec::with_capacity(args.len());
                            for (ai, arg) in args.iter().enumerate() {
                                let is_last = ai + 1 == args.len();
                                let lowered_arg = self.lower_expr(&arg.value, var_types, ret_ty, None);
                                let mut raw_ty = self.infer_expr_ty(&lowered_arg, var_types);
                                if raw_ty.display_name() == "Any" {
                                    raw_ty = self.infer_expr_ty(&arg.value, var_types);
                                }
                                let base_ty = self.resolve_alias(&raw_ty);
                                let (helper_name, final_arg) = match &base_ty {
                                    TypeExpr::Named { name, .. } => match name.as_str() {
                                        "Bool" => (if is_last { "__print_bool" } else { "__print_bool_part" }, lowered_arg),
                                        "Text" => (if is_last { "__print_text" } else { "__print_text_part" }, lowered_arg),
                                        "Float" | "Float64" => (if is_last { "__print_float" } else { "__print_float_part" }, lowered_arg),
                                        "Float32" | "Float16" | "BFloat16" => (
                                            if is_last { "__print_float" } else { "__print_float_part" },
                                            Expr {
                                                kind: ExprKind::Cast {
                                                    expr: Box::new(lowered_arg),
                                                    ty: named_ty("Float"),
                                                },
                                                span: sp,
                                            },
                                        ),
                                        "Int" | "Int64" | "ISize" => (if is_last { "__print_int" } else { "__print_int_part" }, lowered_arg),
                                        s if ScalarKind::from_name(s).is_some_and(|k| k.is_int()) => (
                                            if is_last { "__print_int" } else { "__print_int_part" },
                                            Expr {
                                                kind: ExprKind::Cast {
                                                    expr: Box::new(lowered_arg),
                                                    ty: named_ty("Int"),
                                                },
                                                span: sp,
                                            },
                                        ),
                                        _ => (if is_last { "__print_int" } else { "__print_int_part" }, lowered_arg),
                                    },
                                    _ => (if is_last { "__print_int" } else { "__print_int_part" }, lowered_arg),
                                };
                                print_calls.push(Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident(helper_name.into()),
                                            span: callee.span,
                                        }),
                                        args: vec![CallArg {
                                            name: None,
                                            value: final_arg,
                                        }],
                                    },
                                    span: sp,
                                });
                            }
                            if print_calls.len() == 1 {
                                return print_calls.pop().unwrap();
                            }
                            let tail = print_calls.pop().unwrap();
                            let stmts = print_calls
                                .into_iter()
                                .map(|e| Stmt::Expr {
                                    expr: e,
                                    is_discard: false,
                                    span: sp,
                                })
                                .collect();
                            return Expr {
                                kind: ExprKind::Block(Block {
                                    stmts,
                                    tail: Some(Box::new(tail)),
                                    span: sp,
                                }),
                                span: sp,
                            };
                        }
                        let resolved_fn_name =
                            self.resolve_fn_overload(fname, &[], args, var_types, callee.span);
                        let target_fn_name = resolved_fn_name.as_deref().unwrap_or(fname.as_str());
                        // 2b. Generic function call `apply(x, |v| v + 1)`
                        if let Some(tmpl) = self.generic_templates.get(target_fn_name).cloned() {
                            let mut subst = BTreeMap::new();
                            let mut lowered_args = self.lower_args_for_params(
                                &tmpl.params,
                                args,
                                &tmpl.type_params,
                                &mut subst,
                                var_types,
                                ret_ty,
                                sp,
                            );
                            if let Some(mono) = self.ensure_monomorphized(target_fn_name, &subst) {
                                self.box_call_args(&mono, &mut lowered_args, var_types);
                                return Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident(mono),
                                            span: callee.span,
                                        }),
                                        args: lowered_args,
                                    },
                                    span: sp,
                                };
                            }
                        }
                        // 2b2. Record constructor call `Type(args...)` -> `Type.new(args...)`
                        if !var_types.contains_key(fname)
                            && !self.fn_overloads.contains_key(fname)
                            && !self.fn_sigs.contains_key(fname)
                            && !self.extern_fns.contains_key(fname)
                            && !self.enum_variants.contains_key(fname)
                            && self.is_known_type(fname)
                        {
                            if let Some(mname) =
                                self.resolve_concrete_method(fname, "new", false, &[], args, var_types)
                            {
                                let (final_fn, mut lowered_args) =
                                    if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                        let mut subst = BTreeMap::new();
                                        let largs = self.lower_args_for_params(
                                            &tmpl.params,
                                            args,
                                            &tmpl.type_params,
                                            &mut subst,
                                            var_types,
                                            ret_ty,
                                            sp,
                                        );
                                        if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                            self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                        }
                                        (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                    } else {
                                        let params: Vec<ParamDecl> = self
                                            .fn_sigs
                                            .get(&mname)
                                            .map(|s| s.params.clone())
                                            .unwrap_or_default();
                                        let mut es = BTreeMap::new();
                                        let largs = self.lower_args_for_params(&params, args, &[], &mut es, var_types, ret_ty, sp);
                                        (mname, largs)
                                    };
                                self.box_call_args(&final_fn, &mut lowered_args, var_types);
                                return Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident(final_fn),
                                            span: callee.span,
                                        }),
                                        args: lowered_args,
                                    },
                                    span: sp,
                                };
                            }
                        }
                        // 2c. Concrete function / extern fn / builtin / enum variant call
                        let mut lowered_args = if let Some(sig) = self.fn_sigs.get(target_fn_name).cloned() {
                            let mut empty_subst = BTreeMap::new();
                            self.lower_args_for_params(
                                &sig.params,
                                args,
                                &[],
                                &mut empty_subst,
                                var_types,
                                ret_ty,
                                sp,
                            )
                        } else {
                            let expected_ptys: Vec<TypeExpr> = if let Some(ef) = self.extern_fns.get(fname) {
                                ef.params.iter().map(|p| p.ty.clone()).collect()
                            } else if fname == "simd_f32x4_new" {
                                vec![named_ty("Float32"); 4]
                            } else if fname == "simd_f32x4_splat" || fname == "f32_to_text" {
                                vec![named_ty("Float32")]
                            } else {
                                Vec::new()
                            };
                            let mut empty_subst = BTreeMap::new();
                            self.lower_args_two_pass(
                                args,
                                &expected_ptys,
                                &[],
                                &mut empty_subst,
                                var_types,
                                ret_ty,
                            )
                        };
                        if fname == "push" && lowered_args.len() == 2 {
                            let lt = self.resolve_alias(&self.infer_expr_ty(&lowered_args[0].value, var_types));
                            if let TypeExpr::Named { name: ln, args: la, .. } = lt {
                                if ln == "List" && la.len() == 1 {
                                    let it = self.infer_expr_ty(&lowered_args[1].value, var_types);
                                    let val = lowered_args[1].value.clone();
                                    lowered_args[1].value = self.maybe_box_dyn(val, &la[0], &it);
                                }
                            }
                        }
                        self.box_call_args(target_fn_name, &mut lowered_args, var_types);
                        let final_callee = if target_fn_name != fname.as_str() {
                            Box::new(Expr {
                                kind: ExprKind::Ident(target_fn_name.to_string()),
                                span: callee.span,
                            })
                        } else {
                            callee.clone()
                        };
                        ExprKind::Call {
                            callee: final_callee,
                            args: lowered_args,
                        }
                    }
                    // 3. Associated call `Type.method(args)` OR receiver method call `x.method(args)` OR callable field `x.cb(args)`!
                    ExprKind::Field { target, field } => {
                        // Preserve auto-derived `Record.parse(...)` (unless explicit `impl Record::parse` exists)
                        if field == "parse" {
                            if let ExprKind::Ident(rname) = &target.kind {
                                if self.records.contains_key(rname)
                                    && !self.has_concrete_method(rname, "parse")
                                {
                                    let lowered_args: Vec<CallArg> = args
                                        .iter()
                                        .map(|a| CallArg {
                                            name: a.name.clone(),
                                            value: self.lower_expr(&a.value, var_types, ret_ty, None),
                                        })
                                        .collect();
                                    return Expr {
                                        kind: ExprKind::Call {
                                            callee: callee.clone(),
                                            args: lowered_args,
                                        },
                                        span: sp,
                                    };
                                }
                            }
                        }
                        if let ExprKind::GenericInst { expr: inner, type_args } = &target.kind {
                            if let ExprKind::Ident(tname) = &inner.kind {
                                if !var_types.contains_key(tname) && self.is_known_type(tname) {
                                    if let Some(mname) = self.resolve_concrete_method(
                                        tname, field, false, type_args, args, var_types,
                                    ) {
                                        let (final_fn, mut lowered_args) =
                                            if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                                let mut subst = BTreeMap::new();
                                                for (tp, ta) in tmpl.type_params.iter().zip(type_args.iter()) {
                                                    if ta.display_name() != "Any" {
                                                        subst.insert(tp.clone(), ta.clone());
                                                    }
                                                }
                                                let largs = self.lower_args_for_params(
                                                    &tmpl.params,
                                                    args,
                                                    &tmpl.type_params,
                                                    &mut subst,
                                                    var_types,
                                                    ret_ty,
                                                    sp,
                                                );
                                                if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                                    self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                                }
                                                (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                            } else {
                                                let params: Vec<ParamDecl> = self
                                                    .fn_sigs
                                                    .get(&mname)
                                                    .map(|s| s.params.clone())
                                                    .unwrap_or_default();
                                                let mut es = BTreeMap::new();
                                                let largs = self.lower_args_for_params(&params, args, &[], &mut es, var_types, ret_ty, sp);
                                                (mname, largs)
                                            };
                                        self.box_call_args(&final_fn, &mut lowered_args, var_types);
                                        return Expr {
                                            kind: ExprKind::Call {
                                                callee: Box::new(Expr {
                                                    kind: ExprKind::Ident(final_fn),
                                                    span: callee.span,
                                                }),
                                                args: lowered_args,
                                            },
                                            span: sp,
                                        };
                                    }
                                }
                            }
                        }
                        if let ExprKind::Ident(ename) = &target.kind {
                            if field == "from_raw" && args.len() == 1 {
                                if let Some(bl) = self.bitfields.get(ename).cloned() {
                                    let lv = self.lower_expr(&args[0].value, var_types, ret_ty, None);
                                    return Expr {
                                        kind: ExprKind::Cast {
                                            expr: Box::new(lv),
                                            ty: named_ty(bl.backing.canonical_name()),
                                        },
                                        span: sp,
                                    };
                                }
                            }
                            if self.enum_variants.contains_key(&format!("{}.{}", ename, field)) {
                                let lowered_args: Vec<CallArg> = args
                                    .iter()
                                    .map(|a| CallArg {
                                        name: a.name.clone(),
                                        value: self.lower_expr(&a.value, var_types, ret_ty, None),
                                    })
                                    .collect();
                                return Expr {
                                    kind: ExprKind::Call {
                                        callee: callee.clone(),
                                        args: lowered_args,
                                    },
                                    span: sp,
                                };
                            }
                            if !var_types.contains_key(ename) && self.is_known_type(ename) {
                                if let Some(mname) = self.resolve_concrete_method(
                                    ename, field, false, &[], args, var_types,
                                ) {
                                    let (final_fn, mut lowered_args) =
                                        if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                            let mut subst = BTreeMap::new();
                                            let largs = self.lower_args_for_params(
                                                &tmpl.params,
                                                args,
                                                &tmpl.type_params,
                                                &mut subst,
                                                var_types,
                                                ret_ty,
                                                sp,
                                            );
                                            if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                                self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                            }
                                            (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                        } else {
                                            let params: Vec<ParamDecl> = self
                                                .fn_sigs
                                                .get(&mname)
                                                .map(|s| s.params.clone())
                                                .unwrap_or_default();
                                            let mut es = BTreeMap::new();
                                            let largs = self.lower_args_for_params(&params, args, &[], &mut es, var_types, ret_ty, sp);
                                            (mname, largs)
                                        };
                                    self.box_call_args(&final_fn, &mut lowered_args, var_types);
                                    return Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident(final_fn),
                                                span: callee.span,
                                            }),
                                            args: lowered_args,
                                        },
                                        span: sp,
                                    };
                                }
                            }
                        }

                        let lowered_target = self.lower_expr(target, var_types, ret_ty, None);
                        let recv_ty = self.infer_expr_ty(&lowered_target, var_types);
                        let recv_base = self.resolve_alias(&recv_ty);

                        match &recv_base {
                            TypeExpr::Dyn { interface, .. } => {
                                let param_tys = self
                                    .dyn_interfaces
                                    .get(interface)
                                    .and_then(|l| l.methods.iter().find(|m| m.name == *field))
                                    .map(|dm| dm.param_tys.clone())
                                    .unwrap_or_default();
                                let mut es = BTreeMap::new();
                                let mut lowered_args = self.lower_args_two_pass(
                                    args,
                                    &param_tys,
                                    &[],
                                    &mut es,
                                    var_types,
                                    ret_ty,
                                );
                                for (pty, a) in param_tys.iter().zip(lowered_args.iter_mut()) {
                                    let aty = self.infer_expr_ty(&a.value, var_types);
                                    let v = a.value.clone();
                                    a.value = self.maybe_box_dyn(v, pty, &aty);
                                }
                                ExprKind::Call {
                                    callee: Box::new(Expr {
                                        kind: ExprKind::Field {
                                            target: Box::new(lowered_target),
                                            field: field.clone(),
                                        },
                                        span: callee.span,
                                    }),
                                    args: lowered_args,
                                }
                            }
                            TypeExpr::Named { name, args: rargs, .. } => {
                                if field == "raw" && args.is_empty() {
                                    if let Some(bl) = self.bitfields.get(name).cloned() {
                                        return Expr {
                                            kind: ExprKind::Cast {
                                                expr: Box::new(lowered_target),
                                                ty: named_ty(bl.backing.canonical_name()),
                                            },
                                            span: sp,
                                        };
                                    }
                                }
                                let lookup_name = if let TypeExpr::Named { name: orig, .. } = &recv_ty {
                                    if self.has_concrete_method(orig, field) {
                                        orig.clone()
                                    } else {
                                        name.clone()
                                    }
                                } else {
                                    name.clone()
                                };
                                if let Some(mname) = self.resolve_concrete_method(
                                    &lookup_name,
                                    field,
                                    true,
                                    &[],
                                    args,
                                    var_types,
                                ) {
                                    let (final_fn, lowered_args) =
                                        if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
                                            let mut subst = BTreeMap::new();
                                            for (tp, ra) in tmpl.type_params.iter().zip(rargs.iter()) {
                                                if ra.display_name() != "Any" {
                                                    subst.insert(tp.clone(), ra.clone());
                                                }
                                            }
                                            if let Some(self_p) = tmpl.params.first() {
                                                self.unify_type_params(&self_p.ty, &recv_base, &tmpl.type_params, &mut subst);
                                            }
                                            let explicit_params: Vec<ParamDecl> =
                                                tmpl.params.iter().skip(1).cloned().collect();
                                            let largs = self.lower_args_for_params(
                                                &explicit_params,
                                                args,
                                                &tmpl.type_params,
                                                &mut subst,
                                                var_types,
                                                ret_ty,
                                                sp,
                                            );
                                            if let (Some(rt), Some(exp)) = (&tmpl.ret_ty, expected_ty) {
                                                self.unify_type_params(rt, exp, &tmpl.type_params, &mut subst);
                                            }
                                            (self.ensure_monomorphized(&mname, &subst).unwrap_or(mname), largs)
                                        } else {
                                            let explicit_params: Vec<ParamDecl> = self
                                                .fn_sigs
                                                .get(&mname)
                                                .map(|s| s.params.iter().skip(1).cloned().collect())
                                                .unwrap_or_default();
                                            let mut es = BTreeMap::new();
                                            let largs = self.lower_args_for_params(
                                                &explicit_params,
                                                args,
                                                &[],
                                                &mut es,
                                                var_types,
                                                ret_ty,
                                                sp,
                                            );
                                            (mname, largs)
                                        };
                                    let cell_target_var = match &target.kind {
                                        ExprKind::Ident(s) if self.boxed_cells.contains_key(s) => {
                                            let is_inout_self = self
                                                .fn_sigs
                                                .get(&final_fn)
                                                .and_then(|s| s.params.first())
                                                .is_some_and(|p| p.is_inout);
                                            if is_inout_self {
                                                Some((s.clone(), self.boxed_cells[s].clone()))
                                            } else {
                                                None
                                            }
                                        }
                                        _ => None,
                                    };
                                    if let Some((cell_var, inner_ty)) = cell_target_var {
                                        let cid = self.fresh_id();
                                        let ctmp = format!("__ctmp_{}", cid);
                                        let mut call_args = Vec::with_capacity(lowered_args.len() + 1);
                                        call_args.push(CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Ident(ctmp.clone()),
                                                span: sp,
                                            },
                                        });
                                        call_args.extend(lowered_args);
                                        self.box_call_args(&final_fn, &mut call_args, var_types);
                                        let mcall = Expr {
                                            kind: ExprKind::Call {
                                                callee: Box::new(Expr {
                                                    kind: ExprKind::Ident(final_fn.clone()),
                                                    span: callee.span,
                                                }),
                                                args: call_args,
                                            },
                                            span: sp,
                                        };
                                        let m_ret = self.fn_sigs.get(&final_fn).and_then(|s| s.ret_ty.clone());
                                        let set_stmt = Stmt::Expr {
                                            expr: Expr {
                                                kind: ExprKind::Call {
                                                    callee: Box::new(Expr {
                                                        kind: ExprKind::Ident("__cell_set".into()),
                                                        span: sp,
                                                    }),
                                                    args: vec![
                                                        CallArg {
                                                            name: None,
                                                            value: Expr {
                                                                kind: ExprKind::Ident(cell_var),
                                                                span: sp,
                                                            },
                                                        },
                                                        CallArg {
                                                            name: None,
                                                            value: Expr {
                                                                kind: ExprKind::Ident(ctmp.clone()),
                                                                span: sp,
                                                            },
                                                        },
                                                    ],
                                                },
                                                span: sp,
                                            },
                                            is_discard: false,
                                            span: sp,
                                        };
                                        let mut bstmts = vec![Stmt::Let {
                                            name: ctmp,
                                            ty: Some(inner_ty),
                                            value: lowered_target,
                                            is_mut: true,
                                            span: sp,
                                        }];
                                        let btail = if let Some(rt) = m_ret {
                                            let cres = format!("__cres_{}", cid);
                                            bstmts.push(Stmt::Let {
                                                name: cres.clone(),
                                                ty: Some(rt),
                                                value: mcall,
                                                is_mut: false,
                                                span: sp,
                                            });
                                            bstmts.push(set_stmt);
                                            Some(Box::new(Expr {
                                                kind: ExprKind::Ident(cres),
                                                span: sp,
                                            }))
                                        } else {
                                            bstmts.push(Stmt::Expr {
                                                expr: mcall,
                                                is_discard: false,
                                                span: sp,
                                            });
                                            bstmts.push(set_stmt);
                                            None
                                        };
                                        ExprKind::Block(Block {
                                            stmts: bstmts,
                                            tail: btail,
                                            span: sp,
                                        })
                                    } else {
                                        let mut full_args = Vec::with_capacity(lowered_args.len() + 1);
                                        full_args.push(CallArg {
                                            name: None,
                                            value: lowered_target,
                                        });
                                        full_args.extend(lowered_args);
                                        self.box_call_args(&final_fn, &mut full_args, var_types);
                                        ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident(final_fn),
                                                span: callee.span,
                                            }),
                                            args: full_args,
                                        }
                                    }
                                } else {
                                    // Callable record field `obj.callback(args)` -> `__call_closure(obj.callback, args...)`
                                    // OR callable record-object field `self.head(args)` -> `LinearLayer__call(self.head, args...)`
                                    let field_expr = Expr {
                                        kind: ExprKind::Field {
                                            target: Box::new(lowered_target),
                                            field: field.clone(),
                                        },
                                        span: callee.span,
                                    };
                                    let field_ty = self.infer_expr_ty(&field_expr, var_types);
                                    if let TypeExpr::Fn { params: fparams, .. } =
                                        self.resolve_alias(&field_ty)
                                    {
                                        let mut es = BTreeMap::new();
                                        let lowered_args = self.lower_args_two_pass(
                                            args,
                                            &fparams,
                                            &[],
                                            &mut es,
                                            var_types,
                                            ret_ty,
                                        );
                                        let mut call_args = Vec::with_capacity(1 + lowered_args.len());
                                        call_args.push(CallArg { name: None, value: field_expr });
                                        call_args.extend(lowered_args);
                                        ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident("__call_closure".into()),
                                                span: callee.span,
                                            }),
                                            args: call_args,
                                        }
                                    } else if let Some(call_expr) = self.lower_callable_object_call(
                                        callee,
                                        field_expr.clone(),
                                        &field_ty,
                                        args,
                                        var_types,
                                        ret_ty,
                                        expected_ty,
                                        callee.span,
                                        sp,
                                    ) {
                                        return call_expr;
                                    } else {
                                        let lowered_args: Vec<CallArg> = args
                                            .iter()
                                            .map(|a| CallArg {
                                                name: a.name.clone(),
                                                value: self.lower_expr(&a.value, var_types, ret_ty, None),
                                            })
                                            .collect();
                                        ExprKind::Call {
                                            callee: Box::new(field_expr),
                                            args: lowered_args,
                                        }
                                    }
                                }
                            }
                            _ => {
                                let lowered_args: Vec<CallArg> = args
                                    .iter()
                                    .map(|a| CallArg {
                                        name: a.name.clone(),
                                        value: self.lower_expr(&a.value, var_types, ret_ty, None),
                                    })
                                    .collect();
                                ExprKind::Call {
                                    callee: Box::new(Expr {
                                        kind: ExprKind::Field {
                                            target: Box::new(lowered_target),
                                            field: field.clone(),
                                        },
                                        span: callee.span,
                                    }),
                                    args: lowered_args,
                                }
                            }
                        }
                    }
                    // 4. Arbitrary expression callee (e.g. `(make_adder(10))(5)` or `fns[0](5)` or `layers[0](x)`)
                    _ => {
                        let lc = self.lower_expr(callee, var_types, ret_ty, None);
                        let cty = self.infer_expr_ty(&lc, var_types);
                        if let TypeExpr::Fn { params: fparams, .. } = self.resolve_alias(&cty) {
                            let mut es = BTreeMap::new();
                            let lowered_args = self.lower_args_two_pass(
                                args,
                                &fparams,
                                &[],
                                &mut es,
                                var_types,
                                ret_ty,
                            );
                            let mut call_args = Vec::with_capacity(1 + lowered_args.len());
                            call_args.push(CallArg { name: None, value: lc });
                            call_args.extend(lowered_args);
                            ExprKind::Call {
                                callee: Box::new(Expr {
                                    kind: ExprKind::Ident("__call_closure".into()),
                                    span: callee.span,
                                }),
                                args: call_args,
                            }
                        } else if let Some(call_expr) = self.lower_callable_object_call(
                            callee,
                            lc.clone(),
                            &cty,
                            args,
                            var_types,
                            ret_ty,
                            expected_ty,
                            callee.span,
                            sp,
                        ) {
                            return call_expr;
                        } else {
                            let lowered_args: Vec<CallArg> = args
                                .iter()
                                .map(|a| CallArg {
                                    name: a.name.clone(),
                                    value: self.lower_expr(&a.value, var_types, ret_ty, None),
                                })
                                .collect();
                            ExprKind::Call {
                                callee: Box::new(lc),
                                args: lowered_args,
                            }
                        }
                    }
                };
        Expr { kind, span: sp }
    }

    pub(super) fn ensure_enum_monomorphized(&mut self, base_name: &str, type_args: &[TypeExpr]) -> String {
        let resolved_args: Vec<TypeExpr> = type_args
            .iter()
            .map(|a| self.rewrite_generic_record_ty(a))
            .collect();
        let mono_name = mangle_ty(&generic_ty(base_name, resolved_args.clone()));
        if !self.enums.contains_key(&mono_name) {
            if let Some(tmpl) = self.generic_enums.get(base_name).cloned() {
                let mut subst = BTreeMap::new();
                for (tp, ta) in tmpl.type_params.iter().zip(resolved_args.iter()) {
                    subst.insert(tp.clone(), ta.clone());
                }
                self.expand_assoc_projections(&mut subst);
                // Insert placeholder FIRST so recursive enums like `Tree[T]` don't infinite-loop!
                let placeholder = EnumDecl {
                    attrs: tmpl.attrs.clone(),
                    is_pub: tmpl.is_pub,
                    name: mono_name.clone(),
                    type_params: Vec::new(),
                    type_param_bounds: BTreeMap::new(),
                    type_param_defaults: BTreeMap::new(),
                    variants: Vec::new(),
                    span: tmpl.span,
                };
                self.enums.insert(mono_name.clone(), placeholder);
                self.enum_names.insert(mono_name.clone());

                let mut spec = tmpl;
                spec.name = mono_name.clone();
                spec.type_params.clear();
                spec.type_param_bounds.clear();
                for v in &mut spec.variants {
                    let mangled_vname = format!("{}__{}", mono_name, v.name);
                    v.name = mangled_vname.clone();
                    for f in &mut v.fields {
                        let st = subst_type(&f.ty, &subst);
                        f.ty = self.rewrite_generic_record_ty(&st);
                    }
                    let ptys: Vec<TypeExpr> = v.fields.iter().map(|f| f.ty.clone()).collect();
                    self.enum_variants.insert(mangled_vname.clone(), (mono_name.clone(), ptys.clone()));
                    self.enum_variants.insert(format!("{}.{}", mono_name, mangled_vname), (mono_name.clone(), ptys));
                }
                self.enums.insert(mono_name.clone(), spec.clone());
                self.mono_enums.push(spec);
                self.mono_type_origins.push((
                    base_name.to_string(),
                    resolved_args.clone(),
                    mono_name.clone(),
                ));
            }
        }
        mono_name
    }

    pub(super) fn ensure_record_monomorphized(&mut self, base_name: &str, type_args: &[TypeExpr]) -> String {
        let resolved_args: Vec<TypeExpr> = type_args
            .iter()
            .map(|a| self.rewrite_generic_record_ty(a))
            .collect();
        let mono_name = mangle_ty(&generic_ty(base_name, resolved_args.clone()));
        if !self.records.contains_key(&mono_name) {
            if let Some(tmpl) = self.generic_records.get(base_name).cloned() {
                let mut subst = BTreeMap::new();
                for (tp, ta) in tmpl.type_params.iter().zip(resolved_args.iter()) {
                    subst.insert(tp.clone(), ta.clone());
                }
                self.expand_assoc_projections(&mut subst);
                let placeholder = RecordDecl {
                    attrs: tmpl.attrs.clone(),
                    is_pub: tmpl.is_pub,
                    name: mono_name.clone(),
                    type_params: Vec::new(),
                    type_param_bounds: BTreeMap::new(),
                    type_param_defaults: BTreeMap::new(),
                    fields: Vec::new(),
                    where_clauses: Vec::new(),
                    span: tmpl.span,
                };
                self.records.insert(mono_name.clone(), placeholder);
                let mut spec = tmpl;
                spec.name = mono_name.clone();
                spec.type_params.clear();
                spec.type_param_bounds.clear();
                for f in &mut spec.fields {
                    let st = subst_type(&f.ty, &subst);
                    f.ty = self.rewrite_generic_record_ty(&st);
                }
                self.records.insert(mono_name.clone(), spec.clone());
                self.mono_records.push(spec);
                self.mono_type_origins.push((
                    base_name.to_string(),
                    resolved_args.clone(),
                    mono_name.clone(),
                ));
            }
        }
        mono_name
    }

    pub(super) fn rewrite_generic_record_ty(&mut self, ty: &TypeExpr) -> TypeExpr {
        match ty {
            TypeExpr::Named {
                name,
                version,
                args,
                span,
            } => {
                if let Some(ta) = self.type_aliases.get(name).cloned() {
                    if !ta.type_params.is_empty() {
                        let inst = instantiate_alias_base(&ta, args);
                        return self.rewrite_generic_record_ty(&inst);
                    }
                }
                if let Some(bl) = self.bitfields.get(name) {
                    return TypeExpr::Named {
                        name: bl.backing.canonical_name().to_string(),
                        version: None,
                        args: Vec::new(),
                        span: *span,
                    };
                }
                if let Some(rec) = self.generic_records.get(name).cloned() {
                    if !args.is_empty() || !rec.type_param_defaults.is_empty() {
                        let (bindings, _) = resolve_type_args(
                            &rec.type_params,
                            &rec.type_param_defaults,
                            None,
                            args,
                        );
                        let filled: Vec<TypeExpr> = rec
                            .type_params
                            .iter()
                            .map(|tp| bindings.get(tp).cloned().unwrap_or_else(|| named_ty("Any")))
                            .collect();
                        let mono_name = self.ensure_record_monomorphized(name, &filled);
                        return TypeExpr::Named {
                            name: mono_name,
                            version: version.clone(),
                            args: Vec::new(),
                            span: *span,
                        };
                    }
                }
                if let Some(en) = self.generic_enums.get(name).cloned() {
                    if !args.is_empty() || !en.type_param_defaults.is_empty() {
                        let (bindings, _) = resolve_type_args(
                            &en.type_params,
                            &en.type_param_defaults,
                            None,
                            args,
                        );
                        let filled: Vec<TypeExpr> = en
                            .type_params
                            .iter()
                            .map(|tp| bindings.get(tp).cloned().unwrap_or_else(|| named_ty("Any")))
                            .collect();
                        let mono_name = self.ensure_enum_monomorphized(name, &filled);
                        return TypeExpr::Named {
                            name: mono_name,
                            version: version.clone(),
                            args: Vec::new(),
                            span: *span,
                        };
                    }
                }
                TypeExpr::Named {
                    name: name.clone(),
                    version: version.clone(),
                    args: args.iter().map(|a| self.rewrite_generic_record_ty(a)).collect(),
                    span: *span,
                }
            }
            TypeExpr::Array { elem, len, span } => TypeExpr::Array {
                elem: Box::new(self.rewrite_generic_record_ty(elem)),
                len: *len,
                span: *span,
            },
            TypeExpr::Dyn {
                interface,
                args,
                span,
            } => TypeExpr::Dyn {
                interface: interface.clone(),
                args: args.iter().map(|a| self.rewrite_generic_record_ty(a)).collect(),
                span: *span,
            },
            TypeExpr::Tuple(es, span) => TypeExpr::Tuple(
                es.iter().map(|e| self.rewrite_generic_record_ty(e)).collect(),
                *span,
            ),
            TypeExpr::Fn { params, ret, span } => TypeExpr::Fn {
                params: params.iter().map(|p| self.rewrite_generic_record_ty(p)).collect(),
                ret: ret.as_ref().map(|r| Box::new(self.rewrite_generic_record_ty(r))),
                span: *span,
            },
        }
    }

    pub(super) fn rewrite_pattern_generic_enums(&mut self, pat: &mut Pattern, scrutinee_ty: &TypeExpr) {
        let base = self.resolve_alias(scrutinee_ty);
        match pat {
            Pattern::Tuple(pats, _) => {
                let elems = match &base {
                    TypeExpr::Tuple(es, _) => es.clone(),
                    _ => Vec::new(),
                };
                for (i, sp) in pats.iter_mut().enumerate() {
                    let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.rewrite_pattern_generic_enums(sp, &ety);
                }
            }
            Pattern::Variant { name, .. } => {
                let short = name.rsplit('.').next().unwrap_or(name).to_string();
                if let Some((ename, _)) = self.enum_variants.get(&short).cloned() {
                    if self.generic_enums.contains_key(&ename) {
                        if let TypeExpr::Named { name: sn, args: sa, .. } = &base {
                            let mono = if sn == &ename && !sa.is_empty() {
                                self.ensure_enum_monomorphized(&ename, sa)
                            } else if self.enums.contains_key(sn) && sn.starts_with(&format!("{}__", ename)) {
                                sn.clone()
                            } else {
                                return;
                            };
                            *name = format!("{}__{}", mono, short);
                        }
                    }
                }
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let short = name.rsplit('.').next().unwrap_or(name).to_string();
                let mut child_tys = self.resolve_variant_payload_tys(&base, name);
                if let Some((ename, _)) = self.enum_variants.get(&short).cloned() {
                    if self.generic_enums.contains_key(&ename) {
                        if let TypeExpr::Named { name: sn, args: sa, .. } = &base {
                            let mono_opt = if sn == &ename && !sa.is_empty() {
                                Some(self.ensure_enum_monomorphized(&ename, sa))
                            } else if self.enums.contains_key(sn) && sn.starts_with(&format!("{}__", ename)) {
                                Some(sn.clone())
                            } else {
                                None
                            };
                            if let Some(mono) = mono_opt {
                                let mangled_v = format!("{}__{}", mono, short);
                                *name = mangled_v.clone();
                                if let Some((_, ptys)) = self.enum_variants.get(&mangled_v) {
                                    child_tys = ptys.clone();
                                }
                            }
                        }
                    }
                }
                for (i, sp) in patterns.iter_mut().enumerate() {
                    let pty = child_tys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.rewrite_pattern_generic_enums(sp, &pty);
                }
            }
            _ => {}
        }
    }

    pub(super) fn rewrite_block_generic_records(
        &mut self,
        blk: &mut Block,
        var_types: &mut BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
    ) {
        let saved = var_types.clone();
        for stmt in &mut blk.stmts {
            match stmt {
                Stmt::Let { name, ty, value, .. } => {
                    self.rewrite_expr_generic_records(value, var_types, ty.as_ref());
                    let eff = ty
                        .clone()
                        .unwrap_or_else(|| self.infer_expr_ty(value, var_types));
                    var_types.insert(name.clone(), eff);
                    if let Some(t) = ty {
                        *t = self.rewrite_generic_record_ty(t);
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    self.rewrite_expr_generic_records(target, var_types, None);
                    let tty = self.infer_expr_ty(target, var_types);
                    let exp = if tty.display_name() != "Any" { Some(&tty) } else { None };
                    self.rewrite_expr_generic_records(value, var_types, exp);
                }
                Stmt::Return { value: Some(v), .. } => {
                    self.rewrite_expr_generic_records(v, var_types, ret_ty);
                }
                Stmt::Assert { cond, .. } => {
                    self.rewrite_expr_generic_records(cond, var_types, None);
                }
                Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    self.rewrite_block_generic_records(body, var_types, ret_ty);
                }
                Stmt::While { cond, body, .. } => {
                    self.rewrite_expr_generic_records(cond, var_types, None);
                    self.rewrite_block_generic_records(body, var_types, ret_ty);
                }
                Stmt::Expr { expr, .. } => {
                    self.rewrite_expr_generic_records(expr, var_types, None);
                }
                _ => {}
            }
        }
        if let Some(t) = &mut blk.tail {
            self.rewrite_expr_generic_records(t, var_types, ret_ty);
        }
        *var_types = saved;
    }

    pub(super) fn rewrite_expr_generic_records(
        &mut self,
        expr: &mut Expr,
        var_types: &BTreeMap<String, TypeExpr>,
        expected_ty: Option<&TypeExpr>,
    ) {
        match &mut expr.kind {
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(tmpl) = self.generic_records.get(name.as_str()).cloned() {
                    let mut subst = BTreeMap::new();
                    if let Some(exp) = expected_ty {
                        let resolved_exp = self.resolve_alias(exp);
                        if let TypeExpr::Named { name: en, args: ea, .. } = &resolved_exp {
                            if en == name {
                                let (eb, _) = resolve_type_args(
                                    &tmpl.type_params,
                                    &tmpl.type_param_defaults,
                                    None,
                                    ea,
                                );
                                for (k, v) in eb {
                                    if v.display_name() != "Any" {
                                        subst.insert(k, v);
                                    }
                                }
                            }
                        }
                    }
                    for (fname, fval) in fields.iter() {
                        if let Some(fd) = tmpl.fields.iter().find(|f| f.name == *fname) {
                            let aty = self.infer_expr_ty(fval, var_types);
                            self.unify_type_params(&fd.ty, &aty, &tmpl.type_params, &mut subst);
                        }
                    }
                    let concrete_args: Vec<TypeExpr> = tmpl
                        .type_params
                        .iter()
                        .map(|tp| {
                            subst
                                .get(tp)
                                .cloned()
                                .or_else(|| tmpl.type_param_defaults.get(tp).cloned())
                                .unwrap_or_else(|| named_ty("Int"))
                        })
                        .collect();
                    for (fname, fval) in fields.iter_mut() {
                        let f_exp = tmpl
                            .fields
                            .iter()
                            .find(|f| f.name == *fname)
                            .map(|fd| subst_type(&fd.ty, &subst));
                        self.rewrite_expr_generic_records(fval, var_types, f_exp.as_ref());
                    }
                    *name = self.ensure_record_monomorphized(name, &concrete_args);
                } else {
                    let rec_opt = self.records.get(name.as_str()).cloned();
                    for (fname, fval) in fields.iter_mut() {
                        let f_exp = rec_opt
                            .as_ref()
                            .and_then(|r| r.fields.iter().find(|f| f.name == *fname))
                            .map(|fd| fd.ty.clone());
                        self.rewrite_expr_generic_records(fval, var_types, f_exp.as_ref());
                    }
                }
            }
            ExprKind::Binary { left, right, .. } => {
                self.rewrite_expr_generic_records(left, var_types, None);
                self.rewrite_expr_generic_records(right, var_types, None);
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Await(inner)
            | ExprKind::Old(inner) => {
                self.rewrite_expr_generic_records(inner, var_types, None);
            }
            ExprKind::Ident(s) => {
                if let Some((ename, _)) = self.enum_variants.get(s.as_str()).cloned() {
                    if self.generic_enums.contains_key(&ename) {
                        if let Some(exp) = expected_ty {
                            let eb = self.resolve_alias(exp);
                            if let TypeExpr::Named { name: en, args: ea, .. } = &eb {
                                if en == &ename && !ea.is_empty() {
                                    let mono = self.ensure_enum_monomorphized(&ename, ea);
                                    *s = format!("{}__{}", mono, s);
                                } else if self.enums.contains_key(en) && en.starts_with(&format!("{}__", ename)) {
                                    *s = format!("{}__{}", en, s);
                                }
                            }
                        }
                    }
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if self.generic_enums.contains_key(ename)
                        && self.enum_variants.contains_key(&format!("{}.{}", ename, field))
                    {
                        if let Some(exp) = expected_ty {
                            let eb = self.resolve_alias(exp);
                            let mono_opt = match &eb {
                                TypeExpr::Named { name: en, args: ea, .. } if en == ename && !ea.is_empty() => {
                                    Some(self.ensure_enum_monomorphized(ename, ea))
                                }
                                TypeExpr::Named { name: en, .. }
                                    if self.enums.contains_key(en) && en.starts_with(&format!("{}__", ename)) =>
                                {
                                    Some(en.clone())
                                }
                                _ => None,
                            };
                            if let Some(mono) = mono_opt {
                                let vname = format!("{}__{}", mono, field);
                                expr.kind = ExprKind::Ident(vname);
                                return;
                            }
                        }
                    }
                }
                self.rewrite_expr_generic_records(target, var_types, None);
            }
            ExprKind::TupleIndex { target, .. } => {
                self.rewrite_expr_generic_records(target, var_types, None);
            }
            ExprKind::Index { target, index } => {
                self.rewrite_expr_generic_records(target, var_types, None);
                self.rewrite_expr_generic_records(index, var_types, None);
            }
            ExprKind::Call { callee, args } => {
                // Check if this is a generic enum constructor call (`Leaf(1)` or `Tree.Node(l, v, r)`)!
                let gen_enum_hit: Option<(String, String)> = match &callee.kind {
                    ExprKind::Ident(vname) => self
                        .enum_variants
                        .get(vname.as_str())
                        .and_then(|(en, _)| {
                            if self.generic_enums.contains_key(en) {
                                Some((en.clone(), vname.clone()))
                            } else {
                                None
                            }
                        }),
                    ExprKind::Field { target, field } => {
                        if let ExprKind::Ident(en) = &target.kind {
                            if self.generic_enums.contains_key(en)
                                && self.enum_variants.contains_key(&format!("{}.{}", en, field))
                            {
                                Some((en.clone(), field.clone()))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((ename, vname)) = gen_enum_hit {
                    if let Some(tmpl) = self.generic_enums.get(&ename).cloned() {
                        let vdecl = tmpl.variants.iter().find(|v| v.name == vname).cloned();
                        let mut subst = BTreeMap::new();
                        if let Some(exp) = expected_ty {
                            let eb = self.resolve_alias(exp);
                            if let TypeExpr::Named { name: en, args: ea, .. } = &eb {
                                if en == &ename {
                                    for (tp, ta) in tmpl.type_params.iter().zip(ea.iter()) {
                                        if ta.display_name() != "Any" {
                                            subst.insert(tp.clone(), ta.clone());
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(vd) = &vdecl {
                            for (fd, a) in vd.fields.iter().zip(args.iter()) {
                                let aty = self.infer_expr_ty(&a.value, var_types);
                                self.unify_type_params(&fd.ty, &aty, &tmpl.type_params, &mut subst);
                            }
                        }
                        let concrete_args: Vec<TypeExpr> = tmpl
                            .type_params
                            .iter()
                            .map(|tp| subst.get(tp).cloned().unwrap_or_else(|| named_ty("Int")))
                            .collect();
                        let mono_ename = self.ensure_enum_monomorphized(&ename, &concrete_args);
                        if let Some(vd) = &vdecl {
                            for (fd, a) in vd.fields.iter().zip(args.iter_mut()) {
                                let f_exp = subst_type(&fd.ty, &subst);
                                self.rewrite_expr_generic_records(&mut a.value, var_types, Some(&f_exp));
                            }
                        } else {
                            for a in args.iter_mut() {
                                self.rewrite_expr_generic_records(&mut a.value, var_types, None);
                            }
                        }
                        callee.kind = ExprKind::Ident(format!("{}__{}", mono_ename, vname));
                        return;
                    }
                }
                self.rewrite_expr_generic_records(callee, var_types, None);
                let callee_ptys: Vec<TypeExpr> = match &callee.kind {
                    ExprKind::Ident(fname) => self
                        .fn_sigs
                        .get(fname)
                        .map(|s| s.params.iter().map(|p| p.ty.clone()).collect())
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                for (i, a) in args.iter_mut().enumerate() {
                    let pexp = callee_ptys.get(i);
                    self.rewrite_expr_generic_records(&mut a.value, var_types, pexp);
                }
            }
            ExprKind::Tuple(es) | ExprKind::List(es) => {
                for e in es {
                    self.rewrite_expr_generic_records(e, var_types, None);
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.rewrite_expr_generic_records(cond, var_types, None);
                let mut tv = var_types.clone();
                self.rewrite_block_generic_records(then_block, &mut tv, expected_ty);
                if let Some(eb) = else_branch {
                    self.rewrite_expr_generic_records(eb, var_types, expected_ty);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.rewrite_expr_generic_records(scrutinee, var_types, None);
                let st = self.infer_expr_ty(scrutinee, var_types);
                for arm in arms {
                    for p in &mut arm.patterns {
                        self.rewrite_pattern_generic_enums(p, &st);
                    }
                    let mut av = var_types.clone();
                    self.bind_arm_vars(&st, arm, &mut av);
                    if let Some(g) = &mut arm.guard {
                        self.rewrite_expr_generic_records(g, &av, None);
                    }
                    self.rewrite_expr_generic_records(&mut arm.body, &av, expected_ty);
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                let mut bv = var_types.clone();
                self.rewrite_block_generic_records(b, &mut bv, expected_ty);
            }
            ExprKind::Cast { expr, ty } | ExprKind::TryCast { expr, ty } => {
                self.rewrite_expr_generic_records(expr, var_types, None);
                *ty = self.rewrite_generic_record_ty(ty);
            }
            ExprKind::ArrayRepeat { value, .. } => {
                self.rewrite_expr_generic_records(value, var_types, None);
            }
            _ => {}
        }
    }

    pub(super) fn box_call_args(
        &self,
        fname: &str,
        args: &mut [CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) {
        let Some(sig) = self.fn_sigs.get(fname) else {
            return;
        };
        for (p, a) in sig.params.iter().zip(args.iter_mut()) {
            let aty = self.infer_expr_ty(&a.value, var_types);
            let v = a.value.clone();
            a.value = self.maybe_box_dyn(v, &p.ty, &aty);
        }
    }

    pub(super) fn is_ghost_call_expr(&self, expr: &Expr) -> bool {
        if let ExprKind::Call { callee, .. } = &expr.kind {
            match &callee.kind {
                ExprKind::Ident(fname) => return self.ghost_fns.contains(fname),
                ExprKind::GenericInst { expr: inner, .. } => {
                    if let ExprKind::Ident(fname) = &inner.kind {
                        return self.ghost_fns.contains(fname);
                    }
                }
                _ => {}
            }
        }
        false
    }

    pub(super) fn collect_type_predicates(&self, ty: &TypeExpr) -> Vec<Expr> {
        let mut preds = Vec::new();
        let mut cur = ty.clone();
        let mut guard = 0usize;
        while guard < 16 {
            guard += 1;
            match cur {
                TypeExpr::Named { ref name, ref args, .. } => {
                    if let Some(ta) = self.type_aliases.get(name) {
                        if let Some(p) = instantiate_alias_predicate(ta, args) {
                            preds.push(p);
                        }
                    }
                    if let Some(base) = self.alias_bases.get(name) {
                        cur = base.clone();
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        preds
    }

    pub(super) fn is_refinement_cast_infallible(&self, src_ty: &TypeExpr, dst_ty: &TypeExpr, span: Span) -> bool {
        if self.infallible_casts.contains(&span.start) {
            return true;
        }
        matches!(
            taut_verify::check_type_subsumption(&self.orig_program, src_ty, dst_ty),
            taut_verify::CastVerdict::Infallible
        )
    }

    pub(super) fn lower_fallible_refinement_check(
        &mut self,
        lowered_val: Expr,
        src_ty: &TypeExpr,
        dst_ty: &TypeExpr,
        var_types: &BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
        sp: Span,
    ) -> Expr {
        let dst_base = self.resolve_alias(dst_ty);
        let cast_val = if self.resolve_alias(src_ty).display_name() != dst_base.display_name() {
            Expr {
                kind: ExprKind::Cast {
                    expr: Box::new(lowered_val),
                    ty: dst_base.clone(),
                },
                span: sp,
            }
        } else {
            lowered_val
        };
        let preds = self.collect_type_predicates(dst_ty);
        if preds.is_empty() {
            return Expr {
                kind: ExprKind::Call {
                    callee: Box::new(Expr {
                        kind: ExprKind::Ident("Ok".into()),
                        span: sp,
                    }),
                    args: vec![CallArg {
                        name: None,
                        value: cast_val,
                    }],
                },
                span: sp,
            };
        }
        let tmp_name = format!("__rc_v_{}", self.fresh_id());
        let mut combined: Option<Expr> = None;
        for p in &preds {
            let substituted = subst_self_in_expr(p, &tmp_name);
            combined = Some(match combined {
                None => substituted,
                Some(acc) => Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::And,
                        left: Box::new(acc),
                        right: Box::new(substituted),
                    },
                    span: sp,
                },
            });
        }
        let mut local_vt = var_types.clone();
        local_vt.insert(tmp_name.clone(), dst_base.clone());
        let lowered_cond = self.lower_expr(&combined.unwrap(), &local_vt, ret_ty, None);
        Expr {
            kind: ExprKind::Block(Block {
                stmts: vec![Stmt::Let {
                    name: tmp_name.clone(),
                    ty: Some(dst_base),
                    value: cast_val,
                    is_mut: false,
                    span: sp,
                }],
                tail: Some(Box::new(Expr {
                    kind: ExprKind::If {
                        cond: Box::new(lowered_cond),
                        then_block: Block {
                            stmts: vec![],
                            tail: Some(Box::new(Expr {
                                kind: ExprKind::Call {
                                    callee: Box::new(Expr {
                                        kind: ExprKind::Ident("Ok".into()),
                                        span: sp,
                                    }),
                                    args: vec![CallArg {
                                        name: None,
                                        value: Expr {
                                            kind: ExprKind::Ident(tmp_name),
                                            span: sp,
                                        },
                                    }],
                                },
                                span: sp,
                            })),
                            span: sp,
                        },
                        else_branch: Some(Box::new(Expr {
                            kind: ExprKind::Block(Block {
                                stmts: vec![],
                                tail: Some(Box::new(Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident("Err".into()),
                                            span: sp,
                                        }),
                                        args: vec![CallArg {
                                            name: None,
                                            value: Expr {
                                                kind: ExprKind::Str(format!(
                                                    "refinement check failed for `{}`",
                                                    dst_ty.display_name()
                                                )),
                                                span: sp,
                                            },
                                        }],
                                    },
                                    span: sp,
                                })),
                                span: sp,
                            }),
                            span: sp,
                        })),
                    },
                    span: sp,
                })),
                span: sp,
            }),
            span: sp,
        }
    }
}

fn subst_self_in_expr(expr: &Expr, var: &str) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Ident(s) if s == "self" => ExprKind::Ident(var.to_string()),
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(subst_self_in_expr(left, var)),
            right: Box::new(subst_self_in_expr(right, var)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(subst_self_in_expr(inner, var)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(subst_self_in_expr(callee, var)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: subst_self_in_expr(&a.value, var),
                })
                .collect(),
        },
        ExprKind::Field { target, field } => ExprKind::Field {
            target: Box::new(subst_self_in_expr(target, var)),
            field: field.clone(),
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(subst_self_in_expr(target, var)),
            index: Box::new(subst_self_in_expr(index, var)),
        },
        ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
            expr: Box::new(subst_self_in_expr(inner, var)),
            ty: ty.clone(),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

fn expr_uses_refinement_casts(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::TryCast { .. } => true,
        ExprKind::Call { callee, args } => {
            if let ExprKind::GenericInst { expr: inner, .. } = &callee.kind {
                if matches!(&inner.kind, ExprKind::Ident(n) if n == "refine_cast") {
                    return true;
                }
            }
            expr_uses_refinement_casts(callee)
                || args.iter().any(|a| expr_uses_refinement_casts(&a.value))
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            expr_uses_refinement_casts(left) || expr_uses_refinement_casts(right)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => expr_uses_refinement_casts(inner),
        ExprKind::Index { target, index } => {
            expr_uses_refinement_casts(target) || expr_uses_refinement_casts(index)
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().any(|(_, v)| expr_uses_refinement_casts(v))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => es.iter().any(expr_uses_refinement_casts),
        ExprKind::If { cond, then_block, else_branch } => {
            expr_uses_refinement_casts(cond)
                || block_uses_refinement_casts(then_block)
                || else_branch.as_deref().is_some_and(expr_uses_refinement_casts)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_uses_refinement_casts(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_uses_refinement_casts)
                        || expr_uses_refinement_casts(&a.body)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_uses_refinement_casts(b),
        ExprKind::Lambda { body, .. } => expr_uses_refinement_casts(body),
        _ => false,
    }
}

fn block_uses_refinement_casts(b: &Block) -> bool {
    b.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => expr_uses_refinement_casts(value),
        Stmt::Assign { target, value, .. } => {
            expr_uses_refinement_casts(target) || expr_uses_refinement_casts(value)
        }
        Stmt::Return { value: Some(e), .. } | Stmt::Expr { expr: e, .. } => {
            expr_uses_refinement_casts(e)
        }
        Stmt::Assert { cond, .. } => expr_uses_refinement_casts(cond),
        Stmt::Mutate { body, .. }
        | Stmt::Phase { body, .. }
        | Stmt::Defer { body, .. }
        | Stmt::Ghost { body, .. } => {
            block_uses_refinement_casts(body)
        }
        Stmt::While { cond, body, .. } => {
            expr_uses_refinement_casts(cond) || block_uses_refinement_casts(body)
        }
        Stmt::For { iter, body, .. } => {
            expr_uses_refinement_casts(iter) || block_uses_refinement_casts(body)
        }
        _ => false,
    }) || b.tail.as_deref().is_some_and(expr_uses_refinement_casts)
}

pub(super) fn program_uses_refinement_casts(p: &Program) -> bool {
    p.items.iter().any(|it| match it {
        Item::Fn(f) => block_uses_refinement_casts(&f.body),
        Item::Impl(im) => im.methods.iter().any(|m| block_uses_refinement_casts(&m.body)),
        _ => false,
    })
}

fn collect_pattern_names(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) if s != "_" => {
            out.insert(s.clone());
        }
        Pattern::Variant { binding: Some(b), .. } if b != "_" => {
            out.insert(b.clone());
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_pattern_names(p, out);
            }
        }
        _ => {}
    }
}

pub(super) fn find_mutably_captured_vars_in_block(blk: &Block) -> BTreeSet<String> {
    let mut local_muts = BTreeSet::new();
    for s in &blk.stmts {
        if let Stmt::Let { name, is_mut: true, .. } = s {
            local_muts.insert(name.clone());
        }
    }
    if local_muts.is_empty() {
        return BTreeSet::new();
    }
    let mut lambda_captured = BTreeSet::new();
    collect_lambda_free_vars_block(blk, &mut lambda_captured);
    let mut out = BTreeSet::new();
    for v in local_muts {
        if lambda_captured.contains(&v) {
            out.insert(v);
        }
    }
    out
}

fn collect_lambda_free_vars_block(blk: &Block, out: &mut BTreeSet<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_lambda_free_vars_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_lambda_free_vars_expr(target, out);
                collect_lambda_free_vars_expr(value, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_lambda_free_vars_expr(cond, out);
                collect_lambda_free_vars_block(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_lambda_free_vars_expr(iter, out);
                collect_lambda_free_vars_block(body, out);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_lambda_free_vars_block(body, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_lambda_free_vars_expr(e, out),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_lambda_free_vars_expr(t, out);
    }
}

fn collect_lambda_free_vars_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Lambda { params, body, .. } => {
            let bound: BTreeSet<String> = params
                .iter()
                .filter(|p| p.name != "_")
                .map(|p| p.name.clone())
                .collect();
            collect_free_vars_expr(body, &bound, out);
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_lambda_free_vars_block(b, out);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_lambda_free_vars_expr(cond, out);
            collect_lambda_free_vars_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_lambda_free_vars_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_lambda_free_vars_expr(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_lambda_free_vars_expr(g, out);
                }
                collect_lambda_free_vars_expr(&a.body, out);
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_lambda_free_vars_expr(left, out);
            collect_lambda_free_vars_expr(right, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::Old(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. } => collect_lambda_free_vars_expr(e, out),
        ExprKind::Index { target, index } => {
            collect_lambda_free_vars_expr(target, out);
            collect_lambda_free_vars_expr(index, out);
        }
        ExprKind::Call { callee, args } => {
            collect_lambda_free_vars_expr(callee, out);
            for a in args {
                collect_lambda_free_vars_expr(&a.value, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_lambda_free_vars_expr(v, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_lambda_free_vars_expr(e, out);
            }
        }
        _ => {}
    }
}

fn collect_free_vars_block(blk: &Block, bound: &BTreeSet<String>, free: &mut BTreeSet<String>) {
    let mut local_bound = bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_free_vars_expr(value, &local_bound, free);
                if name != "_" {
                    local_bound.insert(name.clone());
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_free_vars_expr(value, &local_bound, free);
                for n in names {
                    if n != "_" {
                        local_bound.insert(n.clone());
                    }
                }
            }
            Stmt::Assign { target, value, .. } => {
                collect_free_vars_expr(target, &local_bound, free);
                collect_free_vars_expr(value, &local_bound, free);
            }
            Stmt::Return { value: Some(e), .. } | Stmt::Expr { expr: e, .. } => {
                collect_free_vars_expr(e, &local_bound, free);
            }
            Stmt::Assert { cond, .. } => {
                collect_free_vars_expr(cond, &local_bound, free);
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                if !local_bound.contains(target) {
                    free.insert(target.clone());
                }
                collect_free_vars_block(body, &local_bound, free);
            }
            Stmt::While { cond, body, .. } => {
                collect_free_vars_expr(cond, &local_bound, free);
                collect_free_vars_block(body, &local_bound, free);
            }
            Stmt::Defer { body, .. } => {
                collect_free_vars_block(body, &local_bound, free);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_free_vars_expr(iter, &local_bound, free);
                let mut fbound = local_bound.clone();
                match binding {
                    ForBinding::Ident(v) if v != "_" => {
                        fbound.insert(v.clone());
                    }
                    ForBinding::Tuple(ns) => {
                        for n in ns {
                            if n != "_" {
                                fbound.insert(n.clone());
                            }
                        }
                    }
                    _ => {}
                }
                collect_free_vars_block(body, &fbound, free);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_free_vars_expr(t, &local_bound, free);
    }
}

pub(super) fn collect_free_vars_expr(expr: &Expr, bound: &BTreeSet<String>, free: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if !bound.contains(s) {
                free.insert(s.clone());
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_free_vars_expr(left, bound, free);
            collect_free_vars_expr(right, bound, free);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            collect_free_vars_expr(inner, bound, free);
        }
        ExprKind::Index { target, index } => {
            collect_free_vars_expr(target, bound, free);
            collect_free_vars_expr(index, bound, free);
        }
        ExprKind::Call { callee, args } => {
            collect_free_vars_expr(callee, bound, free);
            for a in args {
                collect_free_vars_expr(&a.value, bound, free);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_free_vars_expr(v, bound, free);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_free_vars_expr(e, bound, free);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_free_vars_expr(cond, bound, free);
            collect_free_vars_block(then_block, bound, free);
            if let Some(eb) = else_branch {
                collect_free_vars_expr(eb, bound, free);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_free_vars_expr(scrutinee, bound, free);
            for arm in arms {
                let mut abound = bound.clone();
                for p in &arm.patterns {
                    collect_pattern_names(p, &mut abound);
                }
                if let Some(g) = &arm.guard {
                    collect_free_vars_expr(g, &abound, free);
                }
                collect_free_vars_expr(&arm.body, &abound, free);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_free_vars_block(b, bound, free),
        ExprKind::Lambda { params, body, .. } => {
            let mut lbound = bound.clone();
            for p in params {
                if p.name != "_" {
                    lbound.insert(p.name.clone());
                }
            }
            collect_free_vars_expr(body, &lbound, free);
        }
        _ => {}
    }
}
