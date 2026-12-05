use super::*;

impl LowerCtx {
    pub(super) fn lower_block(
        &mut self,
        blk: &Block,
        var_types: &mut BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
    ) -> Block {
        let saved = var_types.clone();
        let saved_cells = self.boxed_cells.clone();
        let saved_ghost_locals = self.erased_ghost_locals.clone();
        let mut_cap_here = find_mutably_captured_vars_in_block(blk);
        self.defer_stack.push(Vec::new());
        let mut stmts = Vec::with_capacity(blk.stmts.len());
        for s in &blk.stmts {
            match s {
                Stmt::Defer { body, .. } => {
                    let mut dv = var_types.clone();
                    let lowered_defer = self.lower_block(body, &mut dv, None);
                    if let Some(top) = self.defer_stack.last_mut() {
                        top.push(lowered_defer);
                    }
                }
                Stmt::Ghost { .. } => {
                    // Ghost proof blocks are statically verified and erased at codegen (zero runtime overhead).
                }
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    if self.expr_uses_ghost_data(value, var_types) {
                        self.erased_ghost_locals.insert(name.clone());
                        continue;
                    }
                    self.erased_ghost_locals.remove(name);
                    let pre_ty = match &value.kind {
                        ExprKind::Range { .. } => {
                            Some(generic_ty("Range", vec![named_ty("Int")]))
                        }
                        ExprKind::RecordLit { name: rname, .. }
                            if self.bitfields.contains_key(rname) =>
                        {
                            Some(named_ty(rname))
                        }
                        ExprKind::Call { callee, .. } => match &callee.kind {
                            ExprKind::GenericInst { expr: inner, type_args }
                                if type_args.len() == 1
                                    && matches!(
                                        &inner.kind,
                                        ExprKind::Ident(n) if n == "chan_new" || n == "chan_bounded"
                                    ) =>
                            {
                                Some(generic_ty("Channel", vec![type_args[0].clone()]))
                            }
                            ExprKind::Field { target, field }
                                if field == "from_raw" =>
                            {
                                match &target.kind {
                                    ExprKind::Ident(bname)
                                        if self.bitfields.contains_key(bname) =>
                                    {
                                        Some(named_ty(bname))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    let is_bf_pre = matches!(
                        &pre_ty,
                        Some(TypeExpr::Named { name: bn, .. }) if self.bitfields.contains_key(bn)
                    );
                    let mut lv = self.lower_expr(value, var_types, ret_ty, ty.as_ref());
                    let inferred = pre_ty.unwrap_or_else(|| self.infer_expr_ty(&lv, var_types));
                    let eff_ty = if let Some(t) = ty {
                        lv = self.maybe_box_dyn(lv, t, &inferred);
                        t.clone()
                    } else {
                        inferred
                    };
                    if *is_mut && mut_cap_here.contains(name) {
                        let is_rc = if self.type_is_rc(&eff_ty) { 1i64 } else { 0i64 };
                        let cell_ty = generic_ty("Cell", vec![eff_ty.clone()]);
                        let cell_val = Expr {
                            kind: ExprKind::Call {
                                callee: Box::new(Expr {
                                    kind: ExprKind::Ident("__cell_new".into()),
                                    span: *span,
                                }),
                                args: vec![
                                    CallArg { name: None, value: lv },
                                    CallArg {
                                        name: None,
                                        value: Expr { kind: ExprKind::Int(is_rc), span: *span },
                                    },
                                ],
                            },
                            span: *span,
                        };
                        var_types.insert(name.clone(), cell_ty.clone());
                        self.boxed_cells.insert(name.clone(), eff_ty);
                        stmts.push(Stmt::Let {
                            name: name.clone(),
                            ty: Some(cell_ty),
                            value: cell_val,
                            is_mut: false,
                            span: *span,
                        });
                    } else {
                        self.boxed_cells.remove(name);
                        let emitted_ty = if ty.is_none() && is_bf_pre {
                            Some(eff_ty.clone())
                        } else {
                            ty.clone()
                        };
                        var_types.insert(name.clone(), eff_ty);
                        stmts.push(Stmt::Let {
                            name: name.clone(),
                            ty: emitted_ty,
                            value: lv,
                            is_mut: *is_mut,
                            span: *span,
                        });
                    }
                }
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => {
                    // Erase runtime writes to `ghost` record fields or ghost-only locals.
                    if let ExprKind::Field { target: obj, field } = &target.kind {
                        if self.is_ghost_field_target(obj, field, var_types) {
                            continue;
                        }
                    }
                    if let ExprKind::Ident(vname) = &target.kind {
                        if self.erased_ghost_locals.contains(vname) {
                            continue;
                        }
                    }
                    // Shared mutable cell assignment for mutably captured closure `var`s!
                    if let ExprKind::Ident(vname) = &target.kind {
                        if let Some(inner_ty) = self.boxed_cells.get(vname).cloned() {
                            let lv = self.lower_expr(value, var_types, ret_ty, Some(&inner_ty));
                            let cell_read = Expr {
                                kind: ExprKind::Call {
                                    callee: Box::new(Expr {
                                        kind: ExprKind::Ident("__cell_get".into()),
                                        span: *span,
                                    }),
                                    args: vec![CallArg {
                                        name: None,
                                        value: Expr {
                                            kind: ExprKind::Ident(vname.clone()),
                                            span: *span,
                                        },
                                    }],
                                },
                                span: *span,
                            };
                            let rhs = match op {
                                AssignOp::Set => lv,
                                AssignOp::AddSet => self
                                    .lower_user_op("add", cell_read.clone(), Some(lv.clone()), var_types, *span)
                                    .unwrap_or_else(|| Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Add,
                                            left: Box::new(cell_read),
                                            right: Box::new(lv),
                                        },
                                        span: *span,
                                    }),
                                AssignOp::SubSet => self
                                    .lower_user_op("sub", cell_read.clone(), Some(lv.clone()), var_types, *span)
                                    .unwrap_or_else(|| Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Sub,
                                            left: Box::new(cell_read),
                                            right: Box::new(lv),
                                        },
                                        span: *span,
                                    }),
                                AssignOp::MulSet => self
                                    .lower_user_op("mul", cell_read.clone(), Some(lv.clone()), var_types, *span)
                                    .unwrap_or_else(|| Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Mul,
                                            left: Box::new(cell_read),
                                            right: Box::new(lv),
                                        },
                                        span: *span,
                                    }),
                                AssignOp::DivSet => self
                                    .lower_user_op("div", cell_read.clone(), Some(lv.clone()), var_types, *span)
                                    .unwrap_or_else(|| Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Div,
                                            left: Box::new(cell_read),
                                            right: Box::new(lv),
                                        },
                                        span: *span,
                                    }),
                                AssignOp::BitAndSet => Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::BitAnd,
                                        left: Box::new(cell_read),
                                        right: Box::new(lv),
                                    },
                                    span: *span,
                                },
                                AssignOp::BitOrSet => Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::BitOr,
                                        left: Box::new(cell_read),
                                        right: Box::new(lv),
                                    },
                                    span: *span,
                                },
                                AssignOp::BitXorSet => Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::BitXor,
                                        left: Box::new(cell_read),
                                        right: Box::new(lv),
                                    },
                                    span: *span,
                                },
                                AssignOp::ShlSet => Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Shl,
                                        left: Box::new(cell_read),
                                        right: Box::new(lv),
                                    },
                                    span: *span,
                                },
                                AssignOp::ShrSet => Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Shr,
                                        left: Box::new(cell_read),
                                        right: Box::new(lv),
                                    },
                                    span: *span,
                                },
                            };
                            let rhs_ty = self.infer_expr_ty(&rhs, var_types);
                            let rhs_boxed = self.maybe_box_dyn(rhs, &inner_ty, &rhs_ty);
                            stmts.push(Stmt::Expr {
                                expr: Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Ident("__cell_set".into()),
                                            span: *span,
                                        }),
                                        args: vec![
                                            CallArg {
                                                name: None,
                                                value: Expr {
                                                    kind: ExprKind::Ident(vname.clone()),
                                                    span: *span,
                                                },
                                            },
                                            CallArg {
                                                name: None,
                                                value: rhs_boxed,
                                            },
                                        ],
                                    },
                                    span: *span,
                                },
                                is_discard: false,
                                span: *span,
                            });
                            continue;
                        }
                    }
                    // Bitfield field assignment: `bf.flag = v` -> `bf = (bf & ~(mask << off)) | (((v as U) & mask) << off)`
                    if *op == AssignOp::Set {
                        if let ExprKind::Field { target: bf_tgt, field } = &target.kind {
                            let bty = self.resolve_alias(&self.infer_expr_ty(bf_tgt, var_types));
                            if let TypeExpr::Named { name: bname, .. } = &bty {
                                if let Some(bl) = self.bitfields.get(bname).cloned() {
                                    if let Some(fl) = bl.fields.iter().find(|f| f.name == *field) {
                                        let lbf = self.lower_expr(bf_tgt, var_types, ret_ty, None);
                                        let bty_expr = named_ty(bl.backing.canonical_name());
                                        let lv = self.lower_expr(value, var_types, ret_ty, Some(&bty_expr));
                                        let clear_mask = !(fl.mask << fl.bit_offset) as i64;
                                        let cleared = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::BitAnd,
                                                left: Box::new(lbf.clone()),
                                                right: Box::new(Expr {
                                                    kind: ExprKind::Cast {
                                                        expr: Box::new(Expr {
                                                            kind: ExprKind::Int(clear_mask),
                                                            span: *span,
                                                        }),
                                                        ty: bty_expr.clone(),
                                                    },
                                                    span: *span,
                                                }),
                                            },
                                            span: *span,
                                        };
                                        let masked_v = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::BitAnd,
                                                left: Box::new(Expr {
                                                    kind: ExprKind::Cast {
                                                        expr: Box::new(lv),
                                                        ty: bty_expr.clone(),
                                                    },
                                                    span: *span,
                                                }),
                                                right: Box::new(Expr {
                                                    kind: ExprKind::Cast {
                                                        expr: Box::new(Expr {
                                                            kind: ExprKind::Int(fl.mask as i64),
                                                            span: *span,
                                                        }),
                                                        ty: bty_expr.clone(),
                                                    },
                                                    span: *span,
                                                }),
                                            },
                                            span: *span,
                                        };
                                        let shifted_v = if fl.bit_offset == 0 {
                                            masked_v
                                        } else {
                                            Expr {
                                                kind: ExprKind::Binary {
                                                    op: BinOp::Shl,
                                                    left: Box::new(masked_v),
                                                    right: Box::new(Expr {
                                                        kind: ExprKind::Int(fl.bit_offset as i64),
                                                        span: *span,
                                                    }),
                                                },
                                                span: *span,
                                            }
                                        };
                                        let updated = Expr {
                                            kind: ExprKind::Binary {
                                                op: BinOp::BitOr,
                                                left: Box::new(cleared),
                                                right: Box::new(shifted_v),
                                            },
                                            span: *span,
                                        };
                                        stmts.push(Stmt::Assign {
                                            target: lbf,
                                            op: AssignOp::Set,
                                            value: updated,
                                            span: *span,
                                        });
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    let lt = self.lower_expr(target, var_types, ret_ty, None);
                    let target_exp = self.infer_expr_ty(&lt, var_types);
                    let exp_opt = if target_exp.display_name() != "Any" {
                        Some(&target_exp)
                    } else {
                        None
                    };
                    let mut lv = self.lower_expr(value, var_types, ret_ty, exp_opt);
                    match &lt.kind {
                        ExprKind::Ident(vname) => {
                            if let Some(tty) = var_types.get(vname).cloned() {
                                let aty = self.infer_expr_ty(&lv, var_types);
                                lv = self.maybe_box_dyn(lv, &tty, &aty);
                            }
                        }
                        ExprKind::Index { target: list_expr, .. } => {
                            let lty = self.resolve_alias(&self.infer_expr_ty(list_expr, var_types));
                            if let TypeExpr::Named { name: ln, args: la, .. } = lty {
                                if ln == "List" && la.len() == 1 {
                                    let aty = self.infer_expr_ty(&lv, var_types);
                                    lv = self.maybe_box_dyn(lv, &la[0], &aty);
                                }
                            }
                        }
                        _ => {}
                    }
                    stmts.push(Stmt::Assign {
                        target: lt,
                        op: *op,
                        value: lv,
                        span: *span,
                    });
                }
                Stmt::Return { value, span } => {
                    let lv = value.as_ref().map(|e| {
                        let le = self.lower_expr(e, var_types, ret_ty, ret_ty);
                        if let Some(rt) = ret_ty {
                            let aty = self.infer_expr_ty(&le, var_types);
                            self.maybe_box_dyn(le, rt, &aty)
                        } else {
                            le
                        }
                    });
                    let has_defers = self.defer_stack.iter().any(|scope| !scope.is_empty());
                    if has_defers {
                        let final_val = if let Some(val_expr) = lv {
                            let tid = self.fresh_id();
                            let tname = format!("__defer_ret_{}", tid);
                            let vty = ret_ty
                                .cloned()
                                .unwrap_or_else(|| self.infer_expr_ty(&val_expr, var_types));
                            stmts.push(Stmt::Let {
                                name: tname.clone(),
                                ty: Some(vty),
                                value: val_expr,
                                is_mut: false,
                                span: *span,
                            });
                            Some(Expr {
                                kind: ExprKind::Ident(tname),
                                span: *span,
                            })
                        } else {
                            None
                        };
                        for scope in self.defer_stack.iter().rev() {
                            for db in scope.iter().rev() {
                                stmts.push(Stmt::Expr {
                                    expr: Expr {
                                        kind: ExprKind::Block(db.clone()),
                                        span: db.span,
                                    },
                                    is_discard: false,
                                    span: db.span,
                                });
                            }
                        }
                        stmts.push(Stmt::Return {
                            value: final_val,
                            span: *span,
                        });
                    } else {
                        stmts.push(Stmt::Return {
                            value: lv,
                            span: *span,
                        });
                    }
                }
                Stmt::Assert { cond, span } => stmts.push(Stmt::Assert {
                    cond: self.lower_expr(cond, var_types, ret_ty, None),
                    span: *span,
                }),
                Stmt::Mutate { target, body, span } => {
                    let lb = self.lower_block(body, var_types, ret_ty);
                    if !lb.stmts.is_empty() || lb.tail.is_some() {
                        stmts.push(Stmt::Mutate {
                            target: target.clone(),
                            body: lb,
                            span: *span,
                        });
                    }
                }
                Stmt::Phase { target, body, span } => {
                    let lb = self.lower_block(body, var_types, ret_ty);
                    if !lb.stmts.is_empty() || lb.tail.is_some() {
                        stmts.push(Stmt::Phase {
                            target: target.clone(),
                            body: lb,
                            span: *span,
                        });
                    }
                }
                Stmt::While {
                    cond,
                    invariants,
                    decreases,
                    body,
                    span,
                } => stmts.push(Stmt::While {
                    cond: self.lower_expr(cond, var_types, ret_ty, None),
                    invariants: invariants.clone(),
                    decreases: decreases.clone(),
                    body: self.lower_block(body, var_types, ret_ty),
                    span: *span,
                }),
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    let lv = self.lower_expr(value, var_types, ret_ty, ty.as_ref());
                    let inferred = self.infer_expr_ty(&lv, var_types);
                    let eff_ty = ty.clone().unwrap_or(inferred);
                    let tmp_id = self.fresh_id();
                    let tmp_name = format!("__tup_{}", tmp_id);
                    var_types.insert(tmp_name.clone(), eff_ty.clone());
                    stmts.push(Stmt::Let {
                        name: tmp_name.clone(),
                        ty: Some(eff_ty.clone()),
                        value: lv,
                        is_mut: false,
                        span: *span,
                    });
                    let elems = match self.resolve_alias(&eff_ty) {
                        TypeExpr::Tuple(es, _) => es,
                        _ => Vec::new(),
                    };
                    for (idx, n) in names.iter().enumerate() {
                        if n == "_" {
                            continue;
                        }
                        let ety = elems.get(idx).cloned().unwrap_or_else(|| named_ty("Any"));
                        var_types.insert(n.clone(), ety.clone());
                        stmts.push(Stmt::Let {
                            name: n.clone(),
                            ty: Some(ety),
                            value: Expr {
                                kind: ExprKind::TupleIndex {
                                    target: Box::new(Expr {
                                        kind: ExprKind::Ident(tmp_name.clone()),
                                        span: *span,
                                    }),
                                    index: idx,
                                },
                                span: *span,
                            },
                            is_mut: *is_mut,
                            span: *span,
                        });
                    }
                }
                Stmt::For {
                    binding,
                    iter,
                    body,
                    span,
                } => {
                    let id = self.fresh_id();
                    let sp = *span;
                    let idx_name = format!("__for_i_{}", id);
                    let end_name = format!("__for_end_{}", id);
                    let mut body_vars = var_types.clone();

                    // Case 1: Range literal `for i in start..end { body }`
                    if let ExprKind::Range { start, end } = &iter.kind {
                        let ls = self.lower_expr(start, var_types, ret_ty, None);
                        let le = self.lower_expr(end, var_types, ret_ty, None);
                        stmts.push(Stmt::Let {
                            name: idx_name.clone(),
                            ty: Some(named_ty("Int")),
                            value: ls,
                            is_mut: true,
                            span: sp,
                        });
                        stmts.push(Stmt::Let {
                            name: end_name.clone(),
                            ty: Some(named_ty("Int")),
                            value: le,
                            is_mut: false,
                            span: sp,
                        });
                        let mut loop_stmts = Vec::new();
                        if let ForBinding::Ident(v) = binding {
                            if v != "_" {
                                body_vars.insert(v.clone(), named_ty("Int"));
                                loop_stmts.push(Stmt::Let {
                                    name: v.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: Expr {
                                        kind: ExprKind::Ident(idx_name.clone()),
                                        span: sp,
                                    },
                                    is_mut: false,
                                    span: sp,
                                });
                            }
                        }
                        loop_stmts.push(Stmt::Assign {
                            target: Expr {
                                kind: ExprKind::Ident(idx_name.clone()),
                                span: sp,
                            },
                            op: AssignOp::AddSet,
                            value: Expr {
                                kind: ExprKind::Int(1),
                                span: sp,
                            },
                            span: sp,
                        });
                        let lb = self.lower_block(body, &mut body_vars, ret_ty);
                        loop_stmts.extend(lb.stmts);
                        if let Some(t) = lb.tail {
                            loop_stmts.push(Stmt::Expr {
                                expr: *t,
                                is_discard: false,
                                span: sp,
                            });
                        }
                        stmts.push(Stmt::While {
                            cond: Expr {
                                kind: ExprKind::Binary {
                                    op: BinOp::Lt,
                                    left: Box::new(Expr {
                                        kind: ExprKind::Ident(idx_name),
                                        span: sp,
                                    }),
                                    right: Box::new(Expr {
                                        kind: ExprKind::Ident(end_name),
                                        span: sp,
                                    }),
                                },
                                span: sp,
                            },
                            invariants: vec![],
                            decreases: None,
                            body: Block {
                                stmts: loop_stmts,
                                tail: None,
                                span: body.span,
                            },
                            span: sp,
                        });
                    } else {
                        let li = self.lower_expr(iter, var_types, ret_ty, None);
                        let iter_ty = self.resolve_alias(&self.infer_expr_ty(&li, var_types));
                        match &iter_ty {
                            // Case 2: Runtime `Range[Int]` value (represented as 2-tuple `(start, end)`)
                            TypeExpr::Named { name, .. } if name == "Range" => {
                                let src_name = format!("__for_rng_{}", id);
                                stmts.push(Stmt::Let {
                                    name: src_name.clone(),
                                    ty: Some(TypeExpr::Tuple(vec![named_ty("Int"), named_ty("Int")], sp)),
                                    value: li,
                                    is_mut: false,
                                    span: sp,
                                });
                                stmts.push(Stmt::Let {
                                    name: end_name.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: Expr {
                                        kind: ExprKind::TupleIndex {
                                            target: Box::new(Expr {
                                                kind: ExprKind::Ident(src_name.clone()),
                                                span: sp,
                                            }),
                                            index: 1,
                                        },
                                        span: sp,
                                    },
                                    is_mut: false,
                                    span: sp,
                                });
                                stmts.push(Stmt::Let {
                                    name: idx_name.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: Expr {
                                        kind: ExprKind::TupleIndex {
                                            target: Box::new(Expr {
                                                kind: ExprKind::Ident(src_name),
                                                span: sp,
                                            }),
                                            index: 0,
                                        },
                                        span: sp,
                                    },
                                    is_mut: true,
                                    span: sp,
                                });
                                let mut loop_stmts = Vec::new();
                                if let ForBinding::Ident(v) = binding {
                                    if v != "_" {
                                        body_vars.insert(v.clone(), named_ty("Int"));
                                        loop_stmts.push(Stmt::Let {
                                            name: v.clone(),
                                            ty: Some(named_ty("Int")),
                                            value: Expr {
                                                kind: ExprKind::Ident(idx_name.clone()),
                                                span: sp,
                                            },
                                            is_mut: false,
                                            span: sp,
                                        });
                                    }
                                }
                                loop_stmts.push(Stmt::Assign {
                                    target: Expr {
                                        kind: ExprKind::Ident(idx_name.clone()),
                                        span: sp,
                                    },
                                    op: AssignOp::AddSet,
                                    value: Expr {
                                        kind: ExprKind::Int(1),
                                        span: sp,
                                    },
                                    span: sp,
                                });
                                let lb = self.lower_block(body, &mut body_vars, ret_ty);
                                loop_stmts.extend(lb.stmts);
                                if let Some(t) = lb.tail {
                                    loop_stmts.push(Stmt::Expr {
                                        expr: *t,
                                        is_discard: false,
                                        span: sp,
                                    });
                                }
                                stmts.push(Stmt::While {
                                    cond: Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Lt,
                                            left: Box::new(Expr {
                                                kind: ExprKind::Ident(idx_name),
                                                span: sp,
                                            }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Ident(end_name),
                                                span: sp,
                                            }),
                                        },
                                        span: sp,
                                    },
                                    invariants: vec![],
                                    decreases: None,
                                    body: Block {
                                        stmts: loop_stmts,
                                        tail: None,
                                        span: body.span,
                                    },
                                    span: sp,
                                });
                            }
                            // Case 3: `Map[K, V]` (dense SoA `keys` & `vals` lists!)
                            TypeExpr::Named { name, args, .. } if name == "Map" => {
                                let k_ty = args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                                let v_ty = args.get(1).cloned().unwrap_or_else(|| named_ty("Any"));
                                let map_name = format!("__for_map_{}", id);
                                let keys_name = format!("__for_keys_{}", id);
                                let vals_name = format!("__for_vals_{}", id);
                                stmts.push(Stmt::Let {
                                    name: map_name.clone(),
                                    ty: Some(iter_ty.clone()),
                                    value: li,
                                    is_mut: false,
                                    span: sp,
                                });
                                stmts.push(Stmt::Let {
                                    name: keys_name.clone(),
                                    ty: Some(generic_ty("List", vec![k_ty.clone()])),
                                    value: Expr {
                                        kind: ExprKind::Field {
                                            target: Box::new(Expr {
                                                kind: ExprKind::Ident(map_name.clone()),
                                                span: sp,
                                            }),
                                            field: "keys".into(),
                                        },
                                        span: sp,
                                    },
                                    is_mut: false,
                                    span: sp,
                                });
                                let need_vals = matches!(binding, ForBinding::Tuple(ns) if ns.get(1).is_some_and(|v| v != "_"));
                                if need_vals {
                                    stmts.push(Stmt::Let {
                                        name: vals_name.clone(),
                                        ty: Some(generic_ty("List", vec![v_ty.clone()])),
                                        value: Expr {
                                            kind: ExprKind::Field {
                                                target: Box::new(Expr {
                                                    kind: ExprKind::Ident(map_name),
                                                    span: sp,
                                                }),
                                                field: "vals".into(),
                                            },
                                            span: sp,
                                        },
                                        is_mut: false,
                                        span: sp,
                                    });
                                }
                                stmts.push(Stmt::Let {
                                    name: end_name.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident("len".into()),
                                                span: sp,
                                            }),
                                            args: vec![CallArg {
                                                name: None,
                                                value: Expr {
                                                    kind: ExprKind::Ident(keys_name.clone()),
                                                    span: sp,
                                                },
                                            }],
                                        },
                                        span: sp,
                                    },
                                    is_mut: false,
                                    span: sp,
                                });
                                stmts.push(Stmt::Let {
                                    name: idx_name.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: Expr {
                                        kind: ExprKind::Int(0),
                                        span: sp,
                                    },
                                    is_mut: true,
                                    span: sp,
                                });
                                let mut loop_stmts = Vec::new();
                                match binding {
                                    ForBinding::Ident(k) => {
                                        if k != "_" {
                                            body_vars.insert(k.clone(), k_ty.clone());
                                            loop_stmts.push(Stmt::Let {
                                                name: k.clone(),
                                                ty: Some(k_ty),
                                                value: Expr {
                                                    kind: ExprKind::Index {
                                                        target: Box::new(Expr {
                                                            kind: ExprKind::Ident(keys_name),
                                                            span: sp,
                                                        }),
                                                        index: Box::new(Expr {
                                                            kind: ExprKind::Ident(idx_name.clone()),
                                                            span: sp,
                                                        }),
                                                    },
                                                    span: sp,
                                                },
                                                is_mut: false,
                                                span: sp,
                                            });
                                        }
                                    }
                                    ForBinding::Tuple(ns) => {
                                        if let Some(k) = ns.first() {
                                            if k != "_" {
                                                body_vars.insert(k.clone(), k_ty.clone());
                                                loop_stmts.push(Stmt::Let {
                                                    name: k.clone(),
                                                    ty: Some(k_ty),
                                                    value: Expr {
                                                        kind: ExprKind::Index {
                                                            target: Box::new(Expr {
                                                                kind: ExprKind::Ident(keys_name),
                                                                span: sp,
                                                            }),
                                                            index: Box::new(Expr {
                                                                kind: ExprKind::Ident(idx_name.clone()),
                                                                span: sp,
                                                            }),
                                                        },
                                                        span: sp,
                                                    },
                                                    is_mut: false,
                                                    span: sp,
                                                });
                                            }
                                        }
                                        if let Some(v) = ns.get(1) {
                                            if v != "_" {
                                                body_vars.insert(v.clone(), v_ty.clone());
                                                loop_stmts.push(Stmt::Let {
                                                    name: v.clone(),
                                                    ty: Some(v_ty),
                                                    value: Expr {
                                                        kind: ExprKind::Index {
                                                            target: Box::new(Expr {
                                                                kind: ExprKind::Ident(vals_name),
                                                                span: sp,
                                                            }),
                                                            index: Box::new(Expr {
                                                                kind: ExprKind::Ident(idx_name.clone()),
                                                                span: sp,
                                                            }),
                                                        },
                                                        span: sp,
                                                    },
                                                    is_mut: false,
                                                    span: sp,
                                                });
                                            }
                                        }
                                    }
                                }
                                loop_stmts.push(Stmt::Assign {
                                    target: Expr {
                                        kind: ExprKind::Ident(idx_name.clone()),
                                        span: sp,
                                    },
                                    op: AssignOp::AddSet,
                                    value: Expr {
                                        kind: ExprKind::Int(1),
                                        span: sp,
                                    },
                                    span: sp,
                                });
                                let lb = self.lower_block(body, &mut body_vars, ret_ty);
                                loop_stmts.extend(lb.stmts);
                                if let Some(t) = lb.tail {
                                    loop_stmts.push(Stmt::Expr {
                                        expr: *t,
                                        is_discard: false,
                                        span: sp,
                                    });
                                }
                                stmts.push(Stmt::While {
                                    cond: Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Lt,
                                            left: Box::new(Expr {
                                                kind: ExprKind::Ident(idx_name),
                                                span: sp,
                                            }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Ident(end_name),
                                                span: sp,
                                            }),
                                        },
                                        span: sp,
                                    },
                                    invariants: vec![],
                                    decreases: None,
                                    body: Block {
                                        stmts: loop_stmts,
                                        tail: None,
                                        span: body.span,
                                    },
                                    span: sp,
                                });
                            }
                            // Case 3.5: General `Iterator` protocol (`.next(inout self) -> Option[Item]`)
                            other if self.resolve_for_iterator_elem_ty(other).is_some() => {
                                let elem_ty = self
                                    .resolve_for_iterator_elem_ty(other)
                                    .unwrap_or_else(|| named_ty("Any"));
                                let it_name = format!("__for_it_{}", id);
                                let opt_name = format!("__for_opt_{}", id);
                                let item_name = format!("__for_item_{}", id);
                                stmts.push(Stmt::Let {
                                    name: it_name.clone(),
                                    ty: Some(iter_ty.clone()),
                                    value: li,
                                    is_mut: true,
                                    span: sp,
                                });
                                let mut loop_vars = var_types.clone();
                                loop_vars.insert(it_name.clone(), iter_ty.clone());
                                let next_call_ast = Expr {
                                    kind: ExprKind::Call {
                                        callee: Box::new(Expr {
                                            kind: ExprKind::Field {
                                                target: Box::new(Expr {
                                                    kind: ExprKind::Ident(it_name),
                                                    span: sp,
                                                }),
                                                field: "next".into(),
                                            },
                                            span: sp,
                                        }),
                                        args: Vec::new(),
                                    },
                                    span: sp,
                                };
                                let lowered_next =
                                    self.lower_expr(&next_call_ast, &loop_vars, ret_ty, None);
                                let opt_ty = generic_ty("Option", vec![elem_ty.clone()]);
                                let mut some_stmts = Vec::new();
                                match binding {
                                    ForBinding::Ident(v) => {
                                        if v != "_" {
                                            body_vars.insert(v.clone(), elem_ty.clone());
                                            some_stmts.push(Stmt::Let {
                                                name: v.clone(),
                                                ty: Some(elem_ty.clone()),
                                                value: Expr {
                                                    kind: ExprKind::Ident(item_name.clone()),
                                                    span: sp,
                                                },
                                                is_mut: false,
                                                span: sp,
                                            });
                                        }
                                    }
                                    ForBinding::Tuple(names) => {
                                        let elems = match self.resolve_alias(&elem_ty) {
                                            TypeExpr::Tuple(es, _) => es,
                                            _ => vec![named_ty("Any"); names.len()],
                                        };
                                        for (k, n) in names.iter().enumerate() {
                                            if n != "_" {
                                                let et = elems
                                                    .get(k)
                                                    .cloned()
                                                    .unwrap_or_else(|| named_ty("Any"));
                                                body_vars.insert(n.clone(), et.clone());
                                                some_stmts.push(Stmt::Let {
                                                    name: n.clone(),
                                                    ty: Some(et),
                                                    value: Expr {
                                                        kind: ExprKind::TupleIndex {
                                                            target: Box::new(Expr {
                                                                kind: ExprKind::Ident(item_name.clone()),
                                                                span: sp,
                                                            }),
                                                            index: k,
                                                        },
                                                        span: sp,
                                                    },
                                                    is_mut: false,
                                                    span: sp,
                                                });
                                            }
                                        }
                                    }
                                }
                                let lb = self.lower_block(body, &mut body_vars, ret_ty);
                                some_stmts.extend(lb.stmts);
                                if let Some(t) = lb.tail {
                                    some_stmts.push(Stmt::Expr {
                                        expr: *t,
                                        is_discard: false,
                                        span: sp,
                                    });
                                }
                                let loop_stmts = vec![
                                    Stmt::Let {
                                        name: opt_name.clone(),
                                        ty: Some(opt_ty),
                                        value: lowered_next,
                                        is_mut: false,
                                        span: sp,
                                    },
                                    Stmt::Expr {
                                        expr: Expr {
                                            kind: ExprKind::Match {
                                                scrutinee: Box::new(Expr {
                                                    kind: ExprKind::Ident(opt_name),
                                                    span: sp,
                                                }),
                                                arms: vec![
                                                    MatchArm {
                                                        patterns: vec![Pattern::Variant {
                                                            name: "Some".into(),
                                                            binding: Some(item_name),
                                                            span: sp,
                                                        }],
                                                        guard: None,
                                                        body: Expr {
                                                            kind: ExprKind::Block(Block {
                                                                stmts: some_stmts,
                                                                tail: None,
                                                                span: body.span,
                                                            }),
                                                            span: body.span,
                                                        },
                                                        span: body.span,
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
                                                                stmts: vec![Stmt::Break { span: sp }],
                                                                tail: None,
                                                                span: sp,
                                                            }),
                                                            span: sp,
                                                        },
                                                        span: sp,
                                                    },
                                                ],
                                            },
                                            span: sp,
                                        },
                                        is_discard: false,
                                        span: sp,
                                    },
                                ];
                                stmts.push(Stmt::While {
                                    cond: Expr {
                                        kind: ExprKind::Bool(true),
                                        span: sp,
                                    },
                                    invariants: vec![],
                                    decreases: None,
                                    body: Block {
                                        stmts: loop_stmts,
                                        tail: None,
                                        span: body.span,
                                    },
                                    span: sp,
                                });
                            }
                            // Case 4: `Array[T, N]` or `List[T]` (default iterable)
                            _ => {
                                let (elem_ty, fixed_len) = match &iter_ty {
                                    TypeExpr::Array { elem, len, .. } => ((**elem).clone(), Some(*len)),
                                    TypeExpr::Named { name, args, .. } if name == "List" => (
                                        args.first().cloned().unwrap_or_else(|| named_ty("Any")),
                                        None,
                                    ),
                                    _ => (named_ty("Any"), None),
                                };
                                let src_name = format!("__for_src_{}", id);
                                stmts.push(Stmt::Let {
                                    name: src_name.clone(),
                                    ty: Some(iter_ty.clone()),
                                    value: li,
                                    is_mut: false,
                                    span: sp,
                                });
                                let end_expr = if let Some(n) = fixed_len {
                                    Expr {
                                        kind: ExprKind::Int(n as i64),
                                        span: sp,
                                    }
                                } else {
                                    Expr {
                                        kind: ExprKind::Call {
                                            callee: Box::new(Expr {
                                                kind: ExprKind::Ident("len".into()),
                                                span: sp,
                                            }),
                                            args: vec![CallArg {
                                                name: None,
                                                value: Expr {
                                                    kind: ExprKind::Ident(src_name.clone()),
                                                    span: sp,
                                                },
                                            }],
                                        },
                                        span: sp,
                                    }
                                };
                                stmts.push(Stmt::Let {
                                    name: end_name.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: end_expr,
                                    is_mut: false,
                                    span: sp,
                                });
                                stmts.push(Stmt::Let {
                                    name: idx_name.clone(),
                                    ty: Some(named_ty("Int")),
                                    value: Expr {
                                        kind: ExprKind::Int(0),
                                        span: sp,
                                    },
                                    is_mut: true,
                                    span: sp,
                                });
                                let mut loop_stmts = Vec::new();
                                let idx_expr = Expr {
                                    kind: ExprKind::Index {
                                        target: Box::new(Expr {
                                            kind: ExprKind::Ident(src_name),
                                            span: sp,
                                        }),
                                        index: Box::new(Expr {
                                            kind: ExprKind::Ident(idx_name.clone()),
                                            span: sp,
                                        }),
                                    },
                                    span: sp,
                                };
                                match binding {
                                    ForBinding::Ident(v) => {
                                        if v != "_" {
                                            body_vars.insert(v.clone(), elem_ty.clone());
                                            loop_stmts.push(Stmt::Let {
                                                name: v.clone(),
                                                ty: Some(elem_ty),
                                                value: idx_expr,
                                                is_mut: false,
                                                span: sp,
                                            });
                                        }
                                    }
                                    ForBinding::Tuple(ns) => {
                                        let tup_name = format!("__for_tup_{}", id);
                                        loop_stmts.push(Stmt::Let {
                                            name: tup_name.clone(),
                                            ty: Some(elem_ty.clone()),
                                            value: idx_expr,
                                            is_mut: false,
                                            span: sp,
                                        });
                                        let tup_elems = match self.resolve_alias(&elem_ty) {
                                            TypeExpr::Tuple(es, _) => es,
                                            _ => Vec::new(),
                                        };
                                        for (ti, tn) in ns.iter().enumerate() {
                                            if tn != "_" {
                                                let tty = tup_elems
                                                    .get(ti)
                                                    .cloned()
                                                    .unwrap_or_else(|| named_ty("Any"));
                                                body_vars.insert(tn.clone(), tty.clone());
                                                loop_stmts.push(Stmt::Let {
                                                    name: tn.clone(),
                                                    ty: Some(tty),
                                                    value: Expr {
                                                        kind: ExprKind::TupleIndex {
                                                            target: Box::new(Expr {
                                                                kind: ExprKind::Ident(tup_name.clone()),
                                                                span: sp,
                                                            }),
                                                            index: ti,
                                                        },
                                                        span: sp,
                                                    },
                                                    is_mut: false,
                                                    span: sp,
                                                });
                                            }
                                        }
                                    }
                                }
                                loop_stmts.push(Stmt::Assign {
                                    target: Expr {
                                        kind: ExprKind::Ident(idx_name.clone()),
                                        span: sp,
                                    },
                                    op: AssignOp::AddSet,
                                    value: Expr {
                                        kind: ExprKind::Int(1),
                                        span: sp,
                                    },
                                    span: sp,
                                });
                                let lb = self.lower_block(body, &mut body_vars, ret_ty);
                                loop_stmts.extend(lb.stmts);
                                if let Some(t) = lb.tail {
                                    loop_stmts.push(Stmt::Expr {
                                        expr: *t,
                                        is_discard: false,
                                        span: sp,
                                    });
                                }
                                stmts.push(Stmt::While {
                                    cond: Expr {
                                        kind: ExprKind::Binary {
                                            op: BinOp::Lt,
                                            left: Box::new(Expr {
                                                kind: ExprKind::Ident(idx_name),
                                                span: sp,
                                            }),
                                            right: Box::new(Expr {
                                                kind: ExprKind::Ident(end_name),
                                                span: sp,
                                            }),
                                        },
                                        span: sp,
                                    },
                                    invariants: vec![],
                                    decreases: None,
                                    body: Block {
                                        stmts: loop_stmts,
                                        tail: None,
                                        span: body.span,
                                    },
                                    span: sp,
                                });
                            }
                        }
                    }
                }
                Stmt::Break { span } => {
                    if let Some(top) = self.defer_stack.last() {
                        for db in top.iter().rev() {
                            stmts.push(Stmt::Expr {
                                expr: Expr {
                                    kind: ExprKind::Block(db.clone()),
                                    span: db.span,
                                },
                                is_discard: false,
                                span: db.span,
                            });
                        }
                    }
                    stmts.push(Stmt::Break { span: *span });
                }
                Stmt::Continue { span } => {
                    if let Some(top) = self.defer_stack.last() {
                        for db in top.iter().rev() {
                            stmts.push(Stmt::Expr {
                                expr: Expr {
                                    kind: ExprKind::Block(db.clone()),
                                    span: db.span,
                                },
                                is_discard: false,
                                span: db.span,
                            });
                        }
                    }
                    stmts.push(Stmt::Continue { span: *span });
                }
                Stmt::Expr {
                    expr,
                    is_discard,
                    span,
                } => {
                    if self.is_ghost_call_expr(expr) {
                        continue;
                    }
                    stmts.push(Stmt::Expr {
                        expr: self.lower_expr(expr, var_types, ret_ty, None),
                        is_discard: *is_discard,
                        span: *span,
                    });
                }
            }
        }
        let scope_defers = self.defer_stack.pop().unwrap_or_default();
        let tail = if scope_defers.is_empty() {
            blk.tail.as_ref().map(|t| {
                let lt = self.lower_expr(t, var_types, ret_ty, ret_ty);
                let boxed = if let Some(rt) = ret_ty {
                    let aty = self.infer_expr_ty(&lt, var_types);
                    self.maybe_box_dyn(lt, rt, &aty)
                } else {
                    lt
                };
                Box::new(boxed)
            })
        } else if let Some(t) = blk.tail.as_ref() {
            let lt = self.lower_expr(t, var_types, ret_ty, ret_ty);
            let boxed = if let Some(rt) = ret_ty {
                let aty = self.infer_expr_ty(&lt, var_types);
                self.maybe_box_dyn(lt, rt, &aty)
            } else {
                lt
            };
            let tid = self.fresh_id();
            let tname = format!("__defer_tail_{}", tid);
            let tty = ret_ty
                .cloned()
                .unwrap_or_else(|| self.infer_expr_ty(&boxed, var_types));
            stmts.push(Stmt::Let {
                name: tname.clone(),
                ty: Some(tty),
                value: boxed,
                is_mut: false,
                span: t.span,
            });
            for db in scope_defers.iter().rev() {
                stmts.push(Stmt::Expr {
                    expr: Expr {
                        kind: ExprKind::Block(db.clone()),
                        span: db.span,
                    },
                    is_discard: false,
                    span: db.span,
                });
            }
            Some(Box::new(Expr {
                kind: ExprKind::Ident(tname),
                span: t.span,
            }))
        } else {
            for db in scope_defers.iter().rev() {
                stmts.push(Stmt::Expr {
                    expr: Expr {
                        kind: ExprKind::Block(db.clone()),
                        span: db.span,
                    },
                    is_discard: false,
                    span: db.span,
                });
            }
            None
        };
        *var_types = saved;
        self.boxed_cells = saved_cells;
        self.erased_ghost_locals = saved_ghost_locals;
        Block {
            stmts,
            tail,
            span: blk.span,
        }
    }

    pub(super) fn lower_lambda(
        &mut self,
        params: &[LambdaParam],
        ret_ty_ann: Option<&TypeExpr>,
        body: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
        expected_ty: Option<&TypeExpr>,
        sp: Span,
    ) -> Expr {
        let (exp_params, exp_ret): (Vec<TypeExpr>, Option<TypeExpr>) =
            match expected_ty.map(|t| self.resolve_alias(t)) {
                Some(TypeExpr::Fn { params: ep, ret: er, .. }) => (ep, er.map(|r| *r)),
                _ => (Vec::new(), None),
            };

        // 1. Resolve concrete parameter types for the lambda
        let mut resolved_params: Vec<ParamDecl> = Vec::with_capacity(params.len());
        let mut bound = BTreeSet::new();
        for (i, p) in params.iter().enumerate() {
            let pty = p
                .ty
                .clone()
                .or_else(|| exp_params.get(i).cloned())
                .unwrap_or_else(|| named_ty("Int"));
            if p.name != "_" {
                bound.insert(p.name.clone());
            }
            resolved_params.push(ParamDecl {
                name: p.name.clone(),
                ty: pty,
                is_inout: false,
                is_comptime: false,
                is_variadic: false,
                predicate: None,
                default: None,
                span: p.span,
            });
        }

        // 2. Collect free variables from body that exist in enclosing `var_types`
        let mut free_names = BTreeSet::new();
        collect_free_vars_expr(body, &bound, &mut free_names);
        let captures: Vec<(String, TypeExpr)> = free_names
            .into_iter()
            .filter_map(|n| var_types.get(&n).map(|t| (n, t.clone())))
            .collect();

        // 3. Build lambda's inner `var_types` = captures + resolved params
        let mut lam_vars: BTreeMap<String, TypeExpr> = BTreeMap::new();
        for (cn, ct) in &captures {
            lam_vars.insert(cn.clone(), ct.clone());
        }
        for rp in &resolved_params {
            if rp.name != "_" {
                lam_vars.insert(rp.name.clone(), rp.ty.clone());
            }
        }

        let target_ret = ret_ty_ann.cloned().or(exp_ret);

        let saved_cells = self.boxed_cells.clone();
        for rp in &resolved_params {
            self.boxed_cells.remove(&rp.name);
        }

        // 4. Lower lambda body in its own environment
        let mut fn_stmts: Vec<Stmt> = Vec::new();
        let mut rc_mask: i64 = 0;
        for (k, (cn, ct)) in captures.iter().enumerate() {
            if self.type_is_rc(ct) && k < 63 {
                rc_mask |= 1i64 << (k + 1);
            }
            fn_stmts.push(Stmt::Let {
                name: cn.clone(),
                ty: Some(ct.clone()),
                value: Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(Expr {
                            kind: ExprKind::Ident("__closure_get".into()),
                            span: sp,
                        }),
                        args: vec![
                            CallArg {
                                name: None,
                                value: Expr {
                                    kind: ExprKind::Ident("__env".into()),
                                    span: sp,
                                },
                            },
                            CallArg {
                                name: None,
                                value: Expr {
                                    kind: ExprKind::Int((k + 1) as i64),
                                    span: sp,
                                },
                            },
                        ],
                    },
                    span: sp,
                },
                is_mut: false,
                span: sp,
            });
        }

        let (lowered_body_tail, inferred_ret) = if let ExprKind::Block(blk) = &body.kind {
            let mut bvars = lam_vars.clone();
            let lb = self.lower_block(blk, &mut bvars, target_ret.as_ref());
            let mut ivars = lam_vars.clone();
            let ret_t = if let Some(rt) = ret_ty_ann {
                Some(rt.clone())
            } else if lb.tail.is_none() {
                None
            } else {
                let it = self.infer_block_ty(&lb, &mut ivars);
                if it.display_name() == "Any" {
                    target_ret.clone()
                } else {
                    Some(it)
                }
            };
            fn_stmts.extend(lb.stmts);
            (lb.tail, ret_t)
        } else {
            let lb = self.lower_expr(body, &lam_vars, target_ret.as_ref(), target_ret.as_ref());
            let ret_t = if let Some(rt) = ret_ty_ann {
                Some(rt.clone())
            } else {
                let it = self.infer_expr_ty(&lb, &lam_vars);
                if it.display_name() == "Any" {
                    target_ret.clone()
                } else {
                    Some(it)
                }
            };
            (Some(Box::new(lb)), ret_t)
        };

        self.boxed_cells = saved_cells;

        // 5. Synthesize top-level `__closure__N(__env Int, params...) -> ret_ty`
        let cid = self.fresh_id();
        let cname = format!("__closure__{}", cid);
        let mut full_params = Vec::with_capacity(resolved_params.len() + 1);
        full_params.push(ParamDecl {
            name: "__env".into(),
            ty: named_ty("Int"),
            is_inout: false,
            is_comptime: false,
            is_variadic: false,
            predicate: None,
            default: None,
            span: sp,
        });
        full_params.extend(resolved_params);

        let closure_fn = FnDecl {
            attrs: vec![],
            is_pub: false,
            is_pure: false,
            is_async: false,
            is_test: false,
            is_unsafe: false,
            is_comptime: false,
            is_ghost: false,
            name: cname.clone(),
            type_params: vec![],
            type_param_bounds: BTreeMap::new(),
            params: full_params,
            ret_ty: inferred_ret,
            requires: vec![],
            ensures: vec![],
            body: Block {
                stmts: fn_stmts,
                tail: lowered_body_tail,
                span: sp,
            },
            span: sp,
        };
        self.fn_sigs.insert(cname.clone(), closure_fn.clone());
        self.lifted_closures.push(closure_fn);

        // 6. Emit `__make_closure("__closure__N", rc_mask, cap_0, cap_1, ...)`
        let mut make_args = Vec::with_capacity(2 + captures.len());
        make_args.push(CallArg {
            name: None,
            value: Expr {
                kind: ExprKind::Str(cname),
                span: sp,
            },
        });
        make_args.push(CallArg {
            name: None,
            value: Expr {
                kind: ExprKind::Int(rc_mask),
                span: sp,
            },
        });
        for (cn, _) in captures {
            make_args.push(CallArg {
                name: None,
                value: Expr {
                    kind: ExprKind::Ident(cn),
                    span: sp,
                },
            });
        }
        Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident("__make_closure".into()),
                    span: sp,
                }),
                args: make_args,
            },
            span: sp,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_args_for_params(
        &mut self,
        params: &[ParamDecl],
        args: &[CallArg],
        type_params: &[String],
        subst: &mut BTreeMap<String, TypeExpr>,
        var_types: &BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
        sp: Span,
    ) -> Vec<CallArg> {
        let canonical: Vec<(CallArg, bool)> = match resolve_call_args(params, args, sp) {
            Ok(res) => res.into_iter().map(|r| (r.arg, r.is_default)).collect(),
            Err(_) => args
                .iter()
                .map(|a| (CallArg { name: None, value: a.value.clone() }, false))
                .collect(),
        };
        let empty_vars: BTreeMap<String, TypeExpr> = BTreeMap::new();
        let mut out: Vec<Option<CallArg>> = vec![None; canonical.len()];
        // Pass 1: lower non-lambda arguments and unify generic type parameters
        for (i, (a, is_default)) in canonical.iter().enumerate() {
            if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let exp = params.get(i).map(|p| subst_type(&p.effective_type(), subst));
                let scope_vars = if *is_default { &empty_vars } else { var_types };
                let lv = self.lower_expr(&a.value, scope_vars, ret_ty, exp.as_ref());
                if !type_params.is_empty() {
                    if let Some(p) = params.get(i) {
                        let aty = self.infer_expr_ty(&lv, scope_vars);
                        let p_eff = p.effective_type();
                        self.unify_type_params(&p_eff, &aty, type_params, subst);
                    }
                }
                out[i] = Some(CallArg {
                    name: None,
                    value: lv,
                });
            }
        }
        // Pass 2: lower lambda arguments with substituted expected `TypeExpr::Fn`
        for (i, (a, is_default)) in canonical.iter().enumerate() {
            if matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let exp = params.get(i).map(|p| subst_type(&p.effective_type(), subst));
                let scope_vars = if *is_default { &empty_vars } else { var_types };
                let lv = self.lower_expr(&a.value, scope_vars, ret_ty, exp.as_ref());
                if !type_params.is_empty() {
                    if let Some(p) = params.get(i) {
                        let aty = self.infer_expr_ty(&lv, scope_vars);
                        let p_eff = p.effective_type();
                        self.unify_type_params(&p_eff, &aty, type_params, subst);
                    }
                }
                out[i] = Some(CallArg {
                    name: None,
                    value: lv,
                });
            }
        }
        out.into_iter().map(|x| x.unwrap()).collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_callable_object_call(
        &mut self,
        orig_target: &Expr,
        lowered_target: Expr,
        recv_ty: &TypeExpr,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
        expected_ty: Option<&TypeExpr>,
        callee_span: Span,
        sp: Span,
    ) -> Option<Expr> {
        let recv_base = self.resolve_alias(recv_ty);
        let TypeExpr::Named { name, args: rargs, .. } = &recv_base else {
            return None;
        };
        let lookup_name = if let TypeExpr::Named { name: orig, .. } = recv_ty {
            if self.has_concrete_method(orig, "call") {
                orig.clone()
            } else {
                name.clone()
            }
        } else {
            name.clone()
        };
        let mname =
            self.resolve_concrete_method(&lookup_name, "call", true, &[], args, var_types)?;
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
                let explicit_params: Vec<ParamDecl> = tmpl.params.iter().skip(1).cloned().collect();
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
        let cell_target_var = match &orig_target.kind {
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
                        span: callee_span,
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
            return Some(Expr {
                kind: ExprKind::Block(Block {
                    stmts: bstmts,
                    tail: btail,
                    span: sp,
                }),
                span: sp,
            });
        }
        let mut full_args = Vec::with_capacity(lowered_args.len() + 1);
        full_args.push(CallArg {
            name: None,
            value: lowered_target,
        });
        full_args.extend(lowered_args);
        self.box_call_args(&final_fn, &mut full_args, var_types);
        Some(Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident(final_fn),
                    span: callee_span,
                }),
                args: full_args,
            },
            span: sp,
        })
    }

    pub(super) fn lower_args_two_pass(
        &mut self,
        args: &[CallArg],
        param_tys: &[TypeExpr],
        type_params: &[String],
        subst: &mut BTreeMap<String, TypeExpr>,
        var_types: &BTreeMap<String, TypeExpr>,
        ret_ty: Option<&TypeExpr>,
    ) -> Vec<CallArg> {
        let mut out: Vec<Option<CallArg>> = vec![None; args.len()];
        // Pass 1: lower non-lambda arguments and unify generic type parameters
        for (i, a) in args.iter().enumerate() {
            if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let exp = param_tys.get(i).map(|pt| subst_type(pt, subst));
                let lv = self.lower_expr(&a.value, var_types, ret_ty, exp.as_ref());
                if !type_params.is_empty() {
                    if let Some(pt) = param_tys.get(i) {
                        let aty = self.infer_expr_ty(&lv, var_types);
                        self.unify_type_params(pt, &aty, type_params, subst);
                    }
                }
                out[i] = Some(CallArg {
                    name: a.name.clone(),
                    value: lv,
                });
            }
        }
        // Pass 2: lower lambda arguments with substituted expected `TypeExpr::Fn` and unify return type params (e.g. `U` in `map[U]`)!
        for (i, a) in args.iter().enumerate() {
            if matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let exp = param_tys.get(i).map(|pt| subst_type(pt, subst));
                let lv = self.lower_expr(&a.value, var_types, ret_ty, exp.as_ref());
                if !type_params.is_empty() {
                    if let Some(pt) = param_tys.get(i) {
                        let aty = self.infer_expr_ty(&lv, var_types);
                        self.unify_type_params(pt, &aty, type_params, subst);
                    }
                }
                out[i] = Some(CallArg {
                    name: a.name.clone(),
                    value: lv,
                });
            }
        }
        out.into_iter().map(|x| x.unwrap()).collect()
    }

}
