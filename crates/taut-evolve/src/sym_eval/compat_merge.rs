use super::*;

impl<'a> LensEval<'a> {
    /// Static `TypeExpr` inference matching `lower_interfaces.rs::infer_expr_ty` so dead/untaken
    /// `match` arms (including nested `match` on generic `Option[T]` / `Result[T, E]`, bitwise
    /// operations, and versioned records) preserve exact types. Returns `Ok(Any)` ONLY when
    /// `lower_interfaces.rs` itself infers `Any`; unrecognized/unsupported expressions return `Err`
    /// so `eval_match` fails closed instead of silently falling through to a later arm.
    pub(crate) fn infer_expr_static_ty(
        &self,
        expr: &Expr,
        ty_env: &BTreeMap<String, TypeExpr>,
        defs: TypeDefs<'_>,
    ) -> Result<TypeExpr, String> {
        let mk_named = |name: &str| TypeExpr::Named {
            name: name.to_string(),
            version: None,
            args: Vec::new(),
            span: expr.span,
        };
        let is_any = |ty: &TypeExpr| matches!(ty, TypeExpr::Named { name, .. } if name == "Any");
        let is_scalar = |ty: &TypeExpr| {
            resolve_alias_base(ty, defs.aliases)
                .ok()
                .is_some_and(|b| matches!(b, TypeExpr::Named { name, args, .. } if args.is_empty() && ScalarKind::from_name(name).is_some()))
        };
        match &expr.kind {
            ExprKind::Int(_) => Ok(mk_named("Int")),
            ExprKind::Float(_) => Ok(mk_named("Float")),
            ExprKind::Bool(_) => Ok(mk_named("Bool")),
            ExprKind::Str(_) => Ok(mk_named("Text")),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return Ok(TypeExpr::Named {
                        name: "Option".into(),
                        version: None,
                        args: vec![mk_named("Any")],
                        span: expr.span,
                    });
                }
                if let Some(t) = ty_env.get(s) {
                    return Ok(t.clone());
                }
                if let Some(en) = self.resolve_unqualified_variant(s)? {
                    return Ok(mk_named(&en));
                }
                Err(format!(
                    "cannot statically determine type of identifier `{s}` in match arm"
                ))
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                let resolved_ver = if let Some(ver) = version {
                    Some(ver.clone())
                } else if defs.archives.contains_key(name) {
                    None
                } else if let Some(rec) = defs.records.get(name) {
                    let is_evolve = rec.attrs.iter().any(|a| a.name == "evolve.schema");
                    if rec.fields.len() == fields.len()
                        && rec
                            .fields
                            .iter()
                            .all(|f| fields.iter().any(|(fnm, _)| fnm == &f.name))
                    {
                        if is_evolve {
                            self.v2_ver.map(str::to_string)
                        } else {
                            None
                        }
                    } else if self.allow_v1_unversioned_records {
                        if let Some(v1_rec) = self.v1_defs.records.get(name) {
                            if v1_rec.attrs.iter().any(|a| a.name == "evolve.schema") {
                                self.v1_ver.map(str::to_string)
                            } else {
                                None
                            }
                        } else if is_evolve {
                            self.v2_ver.map(str::to_string)
                        } else {
                            None
                        }
                    } else if is_evolve {
                        self.v2_ver.map(str::to_string)
                    } else {
                        None
                    }
                } else if self.allow_v1_unversioned_records {
                    self.v1_defs
                        .records
                        .get(name)
                        .filter(|r| r.attrs.iter().any(|a| a.name == "evolve.schema"))
                        .and_then(|_| self.v1_ver.map(str::to_string))
                } else {
                    None
                };
                for (_, fexpr) in fields {
                    self.infer_expr_static_ty(fexpr, ty_env, defs)?;
                }
                Ok(TypeExpr::Named {
                    name: name.clone(),
                    version: resolved_ver,
                    args: Vec::new(),
                    span: expr.span,
                })
            }
            ExprKind::Tuple(es) => {
                let mut elem_tys = Vec::with_capacity(es.len());
                for e in es {
                    elem_tys.push(self.infer_expr_static_ty(e, ty_env, defs)?);
                }
                Ok(TypeExpr::Tuple(elem_tys, expr.span))
            }
            ExprKind::TupleIndex { target, index } => {
                let tt = self.infer_expr_static_ty(target, ty_env, defs)?;
                if is_any(&tt) {
                    return Ok(mk_named("Any"));
                }
                if let Ok(TypeExpr::Tuple(elems, _)) = resolve_alias_base(&tt, defs.aliases) {
                    if let Some(et) = elems.get(*index) {
                        return Ok(et.clone());
                    }
                }
                Err(format!(
                    "cannot statically determine tuple index `.{index}` type on `{}` in match arm",
                    tt.display_name()
                ))
            }
            ExprKind::Cast { expr: inner, ty } => {
                self.infer_expr_static_ty(inner, ty_env, defs)?;
                Ok(ty.clone())
            }
            ExprKind::Unary {
                op: UnOp::Not,
                expr: inner,
            } => {
                self.infer_expr_static_ty(inner, ty_env, defs)?;
                Ok(mk_named("Bool"))
            }
            ExprKind::Unary {
                op: UnOp::Neg | UnOp::BitNot,
                expr: inner,
            } => {
                let it = self.infer_expr_static_ty(inner, ty_env, defs)?;
                if is_scalar(&it) {
                    Ok(it)
                } else {
                    Ok(mk_named("Int"))
                }
            }
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Concat => {
                    self.infer_expr_static_ty(left, ty_env, defs)?;
                    self.infer_expr_static_ty(right, ty_env, defs)?;
                    Ok(mk_named("Text"))
                }
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => {
                    self.infer_expr_static_ty(left, ty_env, defs)?;
                    self.infer_expr_static_ty(right, ty_env, defs)?;
                    Ok(mk_named("Bool"))
                }
                BinOp::MatMul => Err("matrix multiplication operator `@` is not supported in evolution lenses".into()),
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr => {
                    // Matches `lower_interfaces.rs:706-723`!
                    let lt = self.infer_expr_static_ty(left, ty_env, defs)?;
                    let rt = self.infer_expr_static_ty(right, ty_env, defs)?;
                    if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_)) && is_scalar(&rt)
                    {
                        Ok(rt)
                    } else if is_scalar(&lt) {
                        Ok(lt)
                    } else {
                        Ok(mk_named("Int"))
                    }
                }
            },
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if !ty_env.contains_key(ename) {
                        if let Some(variants) = self.known_enum_variants.get(ename) {
                            if !variants.contains(field) {
                                return Err(format!("enum `{ename}` has no variant `{field}`"));
                            }
                            return Ok(mk_named(ename));
                        }
                    }
                }
                let tty = self.infer_expr_static_ty(target, ty_env, defs)?;
                if is_any(&tty) {
                    return Ok(mk_named("Any"));
                }
                if let Ok(TypeExpr::Named {
                    name: base,
                    version: rec_ver,
                    args,
                    ..
                }) = resolve_alias_base(&tty, defs.aliases)
                {
                    if args.is_empty() {
                        let rec_decl = if rec_ver.as_deref() == self.v1_ver && self.v1_ver.is_some()
                        {
                            self.v1_defs.records.get(base)
                        } else {
                            defs.records
                                .get(base)
                                .or_else(|| defs.archives.get(base))
                                .or_else(|| self.v1_defs.records.get(base))
                        };
                        if let Some(r) = rec_decl {
                            if let Some(f) = r.fields.iter().find(|f| f.name == *field) {
                                return Ok(f.ty.clone());
                            }
                        }
                    }
                }
                Err(format!(
                    "cannot statically determine field `.{field}` type on `{}` in match arm",
                    tty.display_name()
                ))
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(cname) => {
                    // User-defined pure functions take precedence over unqualified builtin/enum
                    // variants in BOTH static type inference and runtime execution (unified with
                    // `checker.rs`, `lower_interfaces.rs`, Cranelift `lib.rs`, and `llvm_aot.rs`).
                    if let Some(f) = defs.pure_fns.get(cname) {
                        if f.params.len() != args.len() {
                            return Err(format!(
                                "function `{cname}` expects {} argument(s), found {} (matches E0202)",
                                f.params.len(),
                                args.len()
                            ));
                        }
                        for a in args {
                            self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                        }
                        return Ok(f.ret_ty.clone().unwrap_or_else(|| mk_named("Any")));
                    }
                    if args.len() == 1 {
                        if cname == "Some" {
                            let inner = self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                            return Ok(TypeExpr::Named {
                                name: "Option".into(),
                                version: None,
                                args: vec![inner],
                                span: expr.span,
                            });
                        }
                        if cname == "Ok" {
                            let inner = self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                            return Ok(TypeExpr::Named {
                                name: "Result".into(),
                                version: None,
                                args: vec![inner, mk_named("Any")],
                                span: expr.span,
                            });
                        }
                        if cname == "Err" {
                            let inner = self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                            return Ok(TypeExpr::Named {
                                name: "Result".into(),
                                version: None,
                                args: vec![mk_named("Any"), inner],
                                span: expr.span,
                            });
                        }
                    }
                    if cname == "None" {
                        return Err(
                            "`None` is a unit value, not a callable constructor (matches E0201); write `None` instead of `None()`"
                                .into(),
                        );
                    }
                    if cname == "Some" {
                        return Err(format!(
                            "builtin constructor `Option.Some` expects 1 argument(s), found {} (matches E0202)",
                            args.len()
                        ));
                    }
                    if cname == "Ok" || cname == "Err" {
                        return Err(format!(
                            "builtin constructor `Result.{cname}` expects 1 argument(s), found {} (matches E0202)",
                            args.len()
                        ));
                    }
                    if let Some(en) = self.resolve_unqualified_variant(cname)? {
                        for a in args {
                            self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                        }
                        return Ok(mk_named(&en));
                    }
                    Err(format!(
                        "cannot statically determine return type of call `{cname}` in match arm"
                    ))
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        if !ty_env.contains_key(ename) {
                            if ename == "Option" {
                                if field == "None" {
                                    return Err(
                                        "unknown associated method `None` on type `Option` (matches E0207); write `None` instead of `Option.None()`"
                                            .into(),
                                    );
                                }
                                if field == "Some" {
                                    if args.len() != 1 {
                                        return Err(format!(
                                            "builtin constructor `Option.Some` expects 1 argument(s), found {} (matches E0202)",
                                            args.len()
                                        ));
                                    }
                                    let inner =
                                        self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                                    return Ok(TypeExpr::Named {
                                        name: "Option".into(),
                                        version: None,
                                        args: vec![inner],
                                        span: expr.span,
                                    });
                                }
                            }
                            if ename == "Result" && (field == "Ok" || field == "Err") {
                                if args.len() != 1 {
                                    return Err(format!(
                                        "builtin constructor `Result.{field}` expects 1 argument(s), found {} (matches E0202)",
                                        args.len()
                                    ));
                                }
                                let inner =
                                    self.infer_expr_static_ty(&args[0].value, ty_env, defs)?;
                                return Ok(TypeExpr::Named {
                                    name: "Result".into(),
                                    version: None,
                                    args: if field == "Ok" {
                                        vec![inner, mk_named("Any")]
                                    } else {
                                        vec![mk_named("Any"), inner]
                                    },
                                    span: expr.span,
                                });
                            }
                            if let Some(variants) = self.known_enum_variants.get(ename) {
                                if !variants.contains(field) {
                                    return Err(format!(
                                        "enum `{ename}` has no variant `{field}`"
                                    ));
                                }
                                for a in args {
                                    self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                                }
                                return Ok(mk_named(ename));
                            }
                        }
                    }
                    if field == "eq" {
                        self.infer_expr_static_ty(target, ty_env, defs)?;
                        for a in args {
                            self.infer_expr_static_ty(&a.value, ty_env, defs)?;
                        }
                        return Ok(mk_named("Bool"));
                    }
                    Err(format!(
                        "cannot statically determine return type of method call `.{field}` in match arm"
                    ))
                }
                _ => Err("cannot statically determine return type of indirect call in match arm".into()),
            },
            ExprKind::Block(b) => {
                let mut local = ty_env.clone();
                for stmt in &b.stmts {
                    match stmt {
                        Stmt::Let {
                            name,
                            value,
                            ty,
                            is_mut: false,
                            ..
                        } => {
                            let val_ty = self.infer_expr_static_ty(value, &local, defs)?;
                            let inferred = ty.clone().unwrap_or(val_ty);
                            local.insert(name.clone(), inferred);
                        }
                        Stmt::LetTuple {
                            names,
                            value,
                            ty,
                            is_mut: false,
                            ..
                        } => {
                            let val_ty = self.infer_expr_static_ty(value, &local, defs)?;
                            let vt = ty.clone().unwrap_or(val_ty);
                            if let Ok(TypeExpr::Tuple(elems, _)) =
                                resolve_alias_base(&vt, defs.aliases)
                            {
                                for (nm, et) in names.iter().zip(elems.iter()) {
                                    if nm != "_" {
                                        local.insert(nm.clone(), et.clone());
                                    }
                                }
                            }
                        }
                        _ => {
                            return Err(
                                "unsupported statement inside migration lens (only immutable `let` bindings and pure expressions are supported)"
                                    .into(),
                            );
                        }
                    }
                }
                match b.tail.as_deref() {
                    Some(t) => self.infer_expr_static_ty(t, &local, defs),
                    None => Ok(mk_named("Any")),
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.infer_expr_static_ty(cond, ty_env, defs)?;
                let then_expr = Expr {
                    kind: ExprKind::Block(then_block.clone()),
                    span: expr.span,
                };
                let tt = self.infer_expr_static_ty(&then_expr, ty_env, defs)?;
                let et = match else_branch.as_deref() {
                    Some(eb) => Some(self.infer_expr_static_ty(eb, ty_env, defs)?),
                    None => None,
                };
                if let Some(et_ref) = et.as_ref() {
                    self.check_branch_static_types_compat(&tt, et_ref, defs)?;
                }
                if !is_any(&tt) {
                    Ok(tt)
                } else {
                    Ok(et.unwrap_or_else(|| mk_named("Any")))
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let scrut_ty = self.infer_expr_static_ty(scrutinee, ty_env, defs)?;
                let mut chosen: Option<TypeExpr> = None;
                let mut seen_arm_tys: Vec<TypeExpr> = Vec::with_capacity(arms.len());
                for arm in arms {
                    let mut arm_env = ty_env.clone();
                    for pat in &arm.patterns {
                        self.bind_pattern_static_tys(
                            None,
                            Some(&scrut_ty),
                            pat,
                            &mut arm_env,
                            defs,
                        );
                    }
                    if let Some(g) = &arm.guard {
                        self.infer_expr_static_ty(g, &arm_env, defs)?;
                    }
                    let t = self.infer_expr_static_ty(&arm.body, &arm_env, defs)?;
                    for prev in &seen_arm_tys {
                        self.check_branch_static_types_compat(prev, &t, defs)?;
                    }
                    if chosen.is_none() && !is_any(&t) {
                        chosen = Some(t.clone());
                    }
                    seen_arm_tys.push(t);
                }
                Ok(chosen.unwrap_or_else(|| mk_named("Any")))
            }
            _ => Err(format!(
                "cannot statically determine type of expression at line {} in match arm (fail-closed)",
                expr.span.line
            )),
        }
    }

    /// Validates that two branch/arm static `TypeExpr`s agree on record type, record version,
    /// enum type, tuple arity, and scalar family, regardless of whether either branch is dead
    /// or its position among `match` arms.
    pub(crate) fn check_branch_static_types_compat(
        &self,
        ty_a: &TypeExpr,
        ty_b: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<(), String> {
        let ba = resolve_alias_base(ty_a, defs.aliases).unwrap_or(ty_a);
        let bb = resolve_alias_base(ty_b, defs.aliases).unwrap_or(ty_b);
        if matches!(ba, TypeExpr::Named { name, .. } if name == "Any")
            || matches!(bb, TypeExpr::Named { name, .. } if name == "Any")
        {
            return Ok(());
        }
        match (
            field_scalar_sort(ba, defs.aliases),
            field_scalar_sort(bb, defs.aliases),
        ) {
            (Ok(ScalarSort::Int(_)), Ok(ScalarSort::Int(_))) => return Ok(()),
            (Ok(sa), Ok(sb)) if sa == sb => return Ok(()),
            (Ok(_), Ok(_)) | (Ok(_), Err(_)) | (Err(_), Ok(_)) => {
                return Err(format!(
                    "type mismatch across branches: `{}` vs `{}`",
                    ty_a.display_name(),
                    ty_b.display_name()
                ));
            }
            (Err(_), Err(_)) => {}
        }
        match (ba, bb) {
            (TypeExpr::Tuple(ea, _), TypeExpr::Tuple(eb, _)) => {
                if ea.len() != eb.len() {
                    return Err(format!(
                        "tuple arity mismatch across branches: `{}` vs `{}`",
                        ty_a.display_name(),
                        ty_b.display_name()
                    ));
                }
                for (a, b) in ea.iter().zip(eb.iter()) {
                    self.check_branch_static_types_compat(a, b, defs)?;
                }
                Ok(())
            }
            (
                TypeExpr::Named {
                    name: na,
                    version: va,
                    args: aa,
                    ..
                },
                TypeExpr::Named {
                    name: nb,
                    version: vb,
                    args: ab,
                    ..
                },
            ) => {
                if na != nb {
                    return Err(format!(
                        "type mismatch across branches: `{}` vs `{}`",
                        ty_a.display_name(),
                        ty_b.display_name()
                    ));
                }
                match (va.as_deref(), vb.as_deref()) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(format!(
                            "record version mismatch across branches: `{na}@{a}` vs `{nb}@{b}`"
                        ));
                    }
                    (Some(a), None) | (None, Some(a))
                        if self.v1_ver == Some(a) && defs.records.contains_key(na) =>
                    {
                        return Err(format!(
                            "record version mismatch across branches: `{na}@{a}` vs unversioned `{nb}`"
                        ));
                    }
                    _ => {}
                }
                if aa.len() == ab.len() {
                    for (a, b) in aa.iter().zip(ab.iter()) {
                        self.check_branch_static_types_compat(a, b, defs)?;
                    }
                }
                Ok(())
            }
            _ => Err(format!(
                "type mismatch across branches: `{}` vs `{}`",
                ty_a.display_name(),
                ty_b.display_name()
            )),
        }
    }

    pub(crate) fn merge_sym(
        &self,
        cond: &str,
        t: SymVal,
        e: SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        // Match `lower_interfaces.rs:1208-1217` and `llvm_aot.rs:4678`:
        // At top level of `if`/`match`, when the `then`/first branch has static type `Any`
        // and `else` has a concrete static type, the merged expression adopts `else`'s
        // static type and scalar sort (including when `cond == "true"`!).
        if Self::is_sym_static_any(&t) && !Self::is_sym_static_any(&e) {
            let t_adopted = self.adopt_source_ty(t, &e, defs)?;
            if cond == "true" {
                return Ok(t_adopted);
            }
            if cond == "false" {
                return Ok(e);
            }
            return self.merge_sym_inner(cond, t_adopted, e, defs);
        }
        if cond == "true" {
            // Validate branch shape/type compatibility even when `else` is statically untaken
            // (so `if true { A } else { B }` fails closed consistently with symbolic conditions).
            self.adopt_source_ty(e, &t, defs)?;
            return Ok(t);
        }
        if cond == "false" {
            // Preserve `then`-branch static type & 64-bit scalar sort matching
            // `lower_interfaces.rs:1208-1217` and `llvm_aot.rs:4678, 9147`.
            return self.adopt_source_ty(e, &t, defs);
        }
        self.merge_sym_inner(cond, t, e, defs)
    }

    /// Recursive value merge for nested fields, enum payloads, and tuple elements.
    /// Unlike top-level `merge_sym`, inner `Any` slots on `t` are preserved rather than
    /// filled from `e` (matching `lower_interfaces.rs`, where `(Any, Int)` stays `(Any, Int)`).
    pub(crate) fn merge_sym_inner(
        &self,
        cond: &str,
        t: SymVal,
        e: SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let dummy_any = TypeExpr::Named {
            name: "Any".into(),
            version: None,
            args: Vec::new(),
            span: Span {
                file_id: 0,
                start: 0,
                end: 0,
                line: 0,
                col: 0,
            },
        };
        match (t, e) {
            (
                SymVal::Scalar {
                    sort: st,
                    source_ty: st_ty,
                    frontend_kind: st_fk,
                    term: tt,
                },
                SymVal::Scalar {
                    sort: se,
                    source_ty: se_ty,
                    frontend_kind: se_fk,
                    term: et,
                },
            ) => {
                let et_eff = match (st, se) {
                    (ScalarSort::Int(tk), ScalarSort::Int(ek)) if tk != ek => {
                        Self::reinterpret_branch_int(&et, ek, tk)?
                    }
                    (a, b) if a == b => et,
                    _ => return Err("branch scalar sort mismatch".into()),
                };
                let term = if tt == et_eff {
                    tt
                } else {
                    format!("(ite {} {} {})", cond, tt, et_eff)
                };
                let source_ty = st_ty.or(se_ty);
                let frontend_kind = st_fk.or(se_fk);
                Ok(SymVal::Scalar {
                    sort: st,
                    source_ty,
                    frontend_kind,
                    term,
                })
            }
            (
                SymVal::Enum {
                    enum_name: te,
                    source_ty: ts,
                    decl_ty: td,
                    tag: tt,
                    possible_tags: pt,
                    payloads: mut plt,
                },
                SymVal::Enum {
                    enum_name: ee,
                    source_ty: es,
                    decl_ty: ed,
                    tag: et,
                    possible_tags: pe,
                    payloads: mut ple,
                },
            ) => {
                if te != ee {
                    return Err(format!(
                        "enum type mismatch across branches: `{te}` vs `{ee}`"
                    ));
                }
                let tag = if tt == et {
                    tt
                } else {
                    format!("(ite {} {} {})", cond, tt, et)
                };
                let mut possible_tags = pt;
                possible_tags.extend(pe);
                let t_is_any = ts.as_deref() == Some("Any");
                let source_ty = ts.or(es);
                let decl_ty = if t_is_any {
                    Some(dummy_any.clone())
                } else {
                    Self::merge_decl_ty(td, ed)
                };
                let mut merged_payloads = BTreeMap::new();
                let mut keys: BTreeSet<String> = plt.keys().cloned().collect();
                keys.extend(ple.keys().cloned());
                for k in keys {
                    let ptys = decl_ty
                        .as_ref()
                        .map(|dt| Self::enum_variant_payload_tys(dt, &k, defs))
                        .unwrap_or_default();
                    let align_with_decl = |pvals: Vec<SymVal>| -> Result<Vec<SymVal>, String> {
                        if t_is_any {
                            pvals
                                .into_iter()
                                .map(|v| self.adopt_static_ty(v, &dummy_any, defs))
                                .collect()
                        } else if ptys.len() == pvals.len() {
                            pvals
                                .into_iter()
                                .zip(ptys.iter())
                                .map(|(v, pt)| self.adopt_static_ty(v, pt, defs))
                                .collect()
                        } else {
                            Ok(pvals)
                        }
                    };
                    match (plt.remove(&k), ple.remove(&k)) {
                        (Some(tv), Some(ev)) => {
                            if tv.len() != ev.len() {
                                return Err(format!("variant `{}` arity mismatch across branches", k));
                            }
                            let mut mv = Vec::with_capacity(tv.len());
                            for (a, b) in tv.into_iter().zip(ev.into_iter()) {
                                mv.push(self.merge_sym_inner(cond, a, b, defs)?);
                            }
                            merged_payloads.insert(k, align_with_decl(mv)?);
                        }
                        (Some(tv), None) => {
                            merged_payloads.insert(k, align_with_decl(tv)?);
                        }
                        (None, Some(ev)) => {
                            merged_payloads.insert(k, align_with_decl(ev)?);
                        }
                        (None, None) => {}
                    }
                }
                Ok(SymVal::Enum {
                    enum_name: te,
                    source_ty,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads: merged_payloads,
                })
            }
            (
                SymVal::Record {
                    name: tn,
                    version: tv,
                    source_ty: ts,
                    fields: mut tf,
                },
                SymVal::Record {
                    name: en,
                    version: ev,
                    source_ty: es,
                    fields: mut ef,
                },
            ) => {
                if tn != en {
                    return Err(format!(
                        "record type mismatch across branches: `{tn}` vs `{en}`"
                    ));
                }
                let merged_ver = match (tv, ev) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(format!(
                            "record version mismatch across branches: `{tn}@{a}` vs `{en}@{b}`"
                        ));
                    }
                    (Some(a), None) | (None, Some(a))
                        if self.v1_ver == Some(a.as_str()) && defs.records.contains_key(&tn) =>
                    {
                        return Err(format!(
                            "record version mismatch across branches: `{tn}@{a}` vs unversioned `{tn}`"
                        ));
                    }
                    (a, b) => a.or(b),
                };
                if tf.len() != ef.len() {
                    return Err(format!("record `{}` field count mismatch across branches", tn));
                }
                let mut merged = BTreeMap::new();
                for (k, tv) in tf.drain_filter_compat() {
                    let ev = ef
                        .remove(&k)
                        .ok_or_else(|| format!("record `{}` missing field `{}` in else branch", tn, k))?;
                    merged.insert(k, self.merge_sym_inner(cond, tv, ev, defs)?);
                }
                let t_is_any = ts.as_deref() == Some("Any");
                let out = SymVal::Record {
                    name: tn,
                    version: merged_ver,
                    source_ty: ts.or(es),
                    fields: merged,
                };
                if t_is_any {
                    self.adopt_static_ty(out, &dummy_any, defs)
                } else {
                    Ok(out)
                }
            }
            (
                SymVal::Tuple {
                    source_ty: ts,
                    elems: tv,
                },
                SymVal::Tuple { elems: ev, .. },
            ) => {
                if tv.len() != ev.len() {
                    return Err("tuple arity mismatch across branches".into());
                }
                let mut out = Vec::with_capacity(tv.len());
                for (a, b) in tv.into_iter().zip(ev.into_iter()) {
                    out.push(self.merge_sym_inner(cond, a, b, defs)?);
                }
                let t_is_any = ts.as_deref() == Some("Any");
                let merged = SymVal::Tuple {
                    source_ty: ts,
                    elems: out,
                };
                if t_is_any {
                    self.adopt_static_ty(merged, &dummy_any, defs)
                } else {
                    Ok(merged)
                }
            }
            _ => Err("incompatible value shapes across branches".into()),
        }
    }

    pub(crate) fn eval_source_eq(
        &mut self,
        a: &SymVal,
        b: &SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<String, String> {
        let empty_archives = BTreeMap::new();
        let top_defs = TypeDefs {
            archives: &empty_archives,
            ..defs
        };
        match (a, b) {
            // `lower_interfaces.rs` lowers primitive `==`/`!=` directly to machine comparison,
            // never invoking `impl Eq for Int/Bool/Text`.
            (SymVal::Scalar { .. }, SymVal::Scalar { .. }) => self.sym_eq(a, b),
            (
                SymVal::Record {
                    name: na,
                    version: va,
                    source_ty: sa,
                    fields: fa,
                },
                SymVal::Record {
                    name: nb,
                    version: vb,
                    fields: fb,
                    ..
                },
            ) => {
                if na != nb {
                    return Err(format!(
                        "cannot compare values of different record types `{na}` and `{nb}`"
                    ));
                }
                if let (Some(a_ver), Some(b_ver)) = (va, vb) {
                    if a_ver != b_ver {
                        return Err(format!(
                            "cannot compare values of different record versions `{na}@{a_ver}` and `{nb}@{b_ver}`"
                        ));
                    }
                }
                // Match `checker.rs:7527` (E0505): `==`/`!=` on records requires `Eq` implementation
                // (via `impl Eq for T` or `@derive(Eq)`), while actual dispatch matches
                // `lower_interfaces.rs:2956-2965`: inherent `eq` > first interface `impl` providing `eq`.
                let has_derive_eq = defs
                    .records
                    .get(na)
                    .or_else(|| {
                        self.allow_v1_unversioned_records
                            .then(|| self.v1_defs.records.get(na))
                            .flatten()
                    })
                    .is_some_and(record_derives_eq);
                let implements_eq = has_derive_eq
                    || sa.as_deref().is_some_and(|o| defs.eq_trait_types.contains(o))
                    || defs.eq_trait_types.contains(na);
                if !implements_eq {
                    return Err(format!(
                        "cannot compare record `{na}` with `==`/`!=`: type does not implement `Eq` (matches E0505)"
                    ));
                }
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, None, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(na) {
                    return self.eval_custom_eq_entry(na, entry, a, b, None, top_defs);
                }
                if !has_derive_eq {
                    return Err(format!(
                        "cannot compare record `{na}` with `==`/`!=`: type does not implement `Eq`"
                    ));
                }
                if fa.len() != fb.len() {
                    return Err("record field count mismatch in equality".into());
                }
                let mut clauses = Vec::new();
                for (k, fv_a) in fa {
                    let fv_b = fb
                        .get(k)
                        .ok_or_else(|| format!("missing field `{k}` in record equality"))?;
                    // `@derive(Eq)` lowers to `self.<f>.eq(other.<f>)`, so dispatch via method `.eq()`.
                    let eq = self.eval_method_eq(fv_a, fv_b, None, top_defs)?;
                    if eq != "true" {
                        clauses.push(eq);
                    }
                }
                Ok(conjoin(&clauses))
            }
            (
                SymVal::Enum {
                    enum_name: ea,
                    source_ty: sa,
                    ..
                },
                SymVal::Enum { enum_name: eb, .. },
            ) => {
                if ea != eb {
                    return Err(format!(
                        "cannot compare values of different enums `{ea}` and `{eb}`"
                    ));
                }
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, None, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(ea) {
                    return self.eval_custom_eq_entry(ea, entry, a, b, None, top_defs);
                }
                // Without an explicit `impl Eq`, JIT/LLVM AOT compare heap enum pointers (and even
                // diverge on unit enums), never structural value equality — fail closed!
                Err(format!(
                    "enum `{ea}` equality (`==`/`!=`) without explicit `impl Eq` is unsupported in migration verifier (runtime compares heap pointers / differs across JIT and LLVM AOT); use `match` or `impl Eq`"
                ))
            }
            (SymVal::Tuple { .. }, SymVal::Tuple { .. }) => {
                // Tuples are heap-allocated RC objects; JIT & LLVM AOT emit pointer equality `icmp eq`
                // for `==`/`!=` rather than structural element comparison — fail closed!
                Err(
                    "tuple equality (`==`/`!=`) is unsupported in migration verifier (runtime compares heap pointers, not element values); compare elements explicitly"
                        .into(),
                )
            }
            _ => Err("cannot compare incompatible symbolic values".into()),
        }
    }

    /// Evaluates explicit `.eq(other)` method calls (matching `lower_interfaces.rs`, where
    /// explicit `.eq()` dispatches by the receiver's exact source type name — e.g. `"Int"` vs
    /// `"Int64"` — checks `other` against the resolved method's declared parameter type, and
    /// fails compilation with E0207 when no `eq` method is defined).
    pub(crate) fn eval_method_eq(
        &mut self,
        a: &SymVal,
        b: &SymVal,
        arg_expr: Option<&Expr>,
        defs: TypeDefs<'_>,
    ) -> Result<String, String> {
        let empty_archives = BTreeMap::new();
        let top_defs = TypeDefs {
            archives: &empty_archives,
            ..defs
        };
        match a {
            SymVal::Scalar {
                sort, source_ty, ..
            } => {
                let Some(orig) = source_ty.as_deref() else {
                    return Err(format!(
                        "ambiguous scalar receiver type for `.eq()` ({:?}); annotate receiver type explicitly",
                        sort
                    ));
                };
                if let Some(entry) = defs.eq_impls.get(orig) {
                    return self.eval_custom_eq_entry(orig, entry, a, b, arg_expr, top_defs);
                }
                // If `orig` is a type alias, fall back to its resolved base type name (matching `lower_interfaces.rs`).
                if defs.aliases.contains_key(orig) {
                    let alias_ty = TypeExpr::Named {
                        name: orig.to_string(),
                        version: None,
                        args: Vec::new(),
                        span: Span {
                            file_id: 0,
                            start: 0,
                            end: 0,
                            line: 0,
                            col: 0,
                        },
                    };
                    if let Ok(TypeExpr::Named {
                        name: base_name,
                        args,
                        ..
                    }) = resolve_alias_base(&alias_ty, defs.aliases)
                    {
                        if args.is_empty() {
                            if let Some(entry) = defs.eq_impls.get(base_name) {
                                return self.eval_custom_eq_entry(
                                    base_name, entry, a, b, arg_expr, top_defs,
                                );
                            }
                        }
                    }
                }
                return Err(format!(
                    "unknown method `eq` on scalar type `{orig}` (no `impl Eq for {orig}` found; matches E0207)"
                ));
            }
            SymVal::Record {
                name: na,
                source_ty: sa,
                ..
            } => {
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, arg_expr, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(na) {
                    return self.eval_custom_eq_entry(na, entry, a, b, arg_expr, top_defs);
                }
            }
            SymVal::Enum {
                enum_name: ea,
                source_ty: sa,
                ..
            } => {
                if let Some(orig) = sa.as_deref() {
                    if let Some(entry) = defs.eq_impls.get(orig) {
                        return self.eval_custom_eq_entry(orig, entry, a, b, arg_expr, top_defs);
                    }
                }
                if let Some(entry) = defs.eq_impls.get(ea) {
                    return self.eval_custom_eq_entry(ea, entry, a, b, arg_expr, top_defs);
                }
            }
            SymVal::Tuple { .. } => {}
        }
        self.eval_source_eq(a, b, defs)
    }

    pub(crate) fn eval_custom_eq_entry(
        &mut self,
        ty_name: &str,
        entry: &EqImplEntry,
        a: &SymVal,
        b: &SymVal,
        arg_expr: Option<&Expr>,
        top_defs: TypeDefs<'_>,
    ) -> Result<String, String> {
        let eq_fn = match entry {
            EqImplEntry::Method(f) => f,
            EqImplEntry::Unsupported(reason) => {
                return Err(format!(
                    "unsupported `impl Eq for {ty_name}` in migration lens: {reason}"
                ));
            }
        };
        if eq_fn.params.len() != 2
            || !eq_fn.type_params.is_empty()
            || eq_fn.is_async
            || eq_fn.params.iter().any(|p| p.is_inout)
        {
            return Err(format!(
                "unsupported signature for `{ty_name}::eq` in migration lens"
            ));
        }
        // Validate explicit argument type & integer width against the resolved `eq` method's
        // declared `other` parameter type (matching compiler E0205, e.g. `Int64.eq(self, other Int8)`).
        Self::check_param_type_compat(&eq_fn.params[1].ty, arg_expr, b, top_defs, true)?;
        let guard_key = format!("__eq_impl::{ty_name}");
        if !self.active_helpers.insert(guard_key.clone()) {
            return Err(format!("recursive `Eq::eq` implementation for `{ty_name}`"));
        }
        let mut bindings = BTreeMap::new();
        bindings.insert(eq_fn.params[0].name.clone(), a.clone());
        bindings.insert(eq_fn.params[1].name.clone(), b.clone());
        let saved_v1_fallback = self.allow_v1_unversioned_records;
        self.allow_v1_unversioned_records = false;
        let res = self.eval_helper(eq_fn, bindings, top_defs);
        self.allow_v1_unversioned_records = saved_v1_fallback;
        self.active_helpers.remove(&guard_key);
        let val = res?;
        Self::expect_bool(&val)
    }

    /// Evaluates a purely constant untyped integer expression (e.g. `1 + 2`, `5 - 2`, `-1`)
    /// so unsigned integer checks can accept provably non-negative constant expressions like
    /// `a + (1 + 2)` while still rejecting negative literals/constants like `-1` or `1 - 2`.
    pub(crate) fn eval_const_untyped_int(expr: &Expr) -> Option<i128> {
        match &expr.kind {
            ExprKind::Int(n) => Some(*n as i128),
            ExprKind::Unary {
                op: UnOp::Neg,
                expr: inner,
            } => Self::eval_const_untyped_int(inner)?.checked_neg(),
            ExprKind::Binary { op, left, right } => {
                let l = Self::eval_const_untyped_int(left)?;
                let r = Self::eval_const_untyped_int(right)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div => (r != 0).then(|| l.checked_div(r)).flatten(),
                    BinOp::Mod => (r != 0).then(|| l.checked_rem(r)).flatten(),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(crate) fn is_nonneg_untyped_int_expr(expr: &Expr) -> bool {
        Self::eval_const_untyped_int(expr).is_some_and(|v| v >= 0)
    }

    /// Matches `checker.rs::is_untyped_int_expr` so untyped integer literals/expressions adopt the
    /// peer operand's integer width while explicitly typed mixed-width operands fail with E0205 parity.
    pub(crate) fn is_untyped_int_expr(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Int(_) => true,
            ExprKind::Unary {
                op: UnOp::Neg | UnOp::BitNot,
                expr: inner,
            } => Self::is_untyped_int_expr(inner),
            ExprKind::Binary { op, left, right }
                if matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
                ) =>
            {
                Self::is_untyped_int_expr(left) && Self::is_untyped_int_expr(right)
            }
            _ => false,
        }
    }

    pub(crate) fn sym_frontend_int_kind(v: &SymVal) -> Option<ScalarKind> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Int(k),
                frontend_kind,
                ..
            } => Some(frontend_kind.unwrap_or(*k)),
            _ => None,
        }
    }

    /// Reinterprets a 64-bit integer SMT term from `from_kind` to `to_kind` matching the
    /// raw 64-bit register representation in Cranelift JIT and LLVM AOT (`llvm_aot.rs:9149`).
    pub(crate) fn reinterpret_int_term(term: &str, from_kind: ScalarKind, to_kind: ScalarKind) -> String {
        if from_kind == to_kind {
            return term.to_string();
        }
        match (from_kind, to_kind) {
            (ScalarKind::U64, ScalarKind::I64) => {
                format!("(ite (< {term} 9223372036854775808) {term} (- {term} 18446744073709551616))")
            }
            (ScalarKind::I64, ScalarKind::U64) => {
                format!("(ite (< {term} 0) (+ {term} 18446744073709551616) {term})")
            }
            _ => term.to_string(),
        }
    }

    /// Checks full recursive static compatibility between two `TypeExpr`s (scalars, records,
    /// enums, tuples, `Option[T]`, `Result[T, E]`, arrays, etc.), matching
    /// `checker.rs::types_compatible` (lines 2331-2419) across all type arguments including
    /// inactive enum variants.
    pub(crate) fn types_static_compat(
        expected: &TypeExpr,
        actual: &TypeExpr,
        defs: TypeDefs<'_>,
    ) -> Result<(), String> {
        let eb = resolve_alias_base(expected, defs.aliases)?;
        let ab = resolve_alias_base(actual, defs.aliases)?;
        if matches!(eb, TypeExpr::Named { name, .. } if name == "Any")
            || matches!(ab, TypeExpr::Named { name, .. } if name == "Any")
        {
            return Ok(());
        }
        if matches!(eb, TypeExpr::Named { name, .. } if name == "AnyInt") {
            return match field_scalar_sort(ab, defs.aliases) {
                Ok(ScalarSort::Int(_)) => Ok(()),
                _ => Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    actual.display_name(),
                    expected.display_name()
                )),
            };
        }
        if let (Ok(es), Ok(as_)) = (
            field_scalar_sort(eb, defs.aliases),
            field_scalar_sort(ab, defs.aliases),
        ) {
            if es != as_ {
                return Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    actual.display_name(),
                    expected.display_name()
                ));
            }
            return Ok(());
        }
        match (eb, ab) {
            (
                TypeExpr::Named {
                    name: en, args: ea, ..
                },
                TypeExpr::Named {
                    name: an, args: aa, ..
                },
            ) => {
                if en != an {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                if ea.is_empty() || aa.is_empty() {
                    return Ok(());
                }
                if ea.len() != aa.len() {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                for (e, a) in ea.iter().zip(aa.iter()) {
                    Self::types_static_compat(e, a, defs)?;
                }
                Ok(())
            }
            (TypeExpr::Tuple(es, _), TypeExpr::Tuple(as_, _)) => {
                if es.len() != as_.len() {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                for (e, a) in es.iter().zip(as_.iter()) {
                    Self::types_static_compat(e, a, defs)?;
                }
                Ok(())
            }
            (
                TypeExpr::Array {
                    elem: ee, len: el, ..
                },
                TypeExpr::Array {
                    elem: ae, len: al, ..
                },
            ) => {
                if el != al {
                    return Err(format!(
                        "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                        actual.display_name(),
                        expected.display_name()
                    ));
                }
                Self::types_static_compat(ee, ae, defs)
            }
            _ => Err(format!(
                "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                actual.display_name(),
                expected.display_name()
            )),
        }
    }

    /// Matches `checker.rs::infer_expr_type_expected(expr, Some(pk), var_types)` returning `pk`
    /// when an outer expected integer type flows into untyped integer literal(s) (e.g. `1`,
    /// `1 + 1`, `(1 + 1) + a`, `-(1)`).
    pub(crate) fn expr_adopts_expected_int_kind(expr: &Expr, pk: ScalarKind) -> bool {
        match &expr.kind {
            ExprKind::Int(_) => {
                if pk.is_unsigned() {
                    Self::is_nonneg_untyped_int_expr(expr)
                } else {
                    true
                }
            }
            ExprKind::Unary {
                op: UnOp::Neg | UnOp::BitNot,
                expr: inner,
            } => {
                if pk.is_unsigned() {
                    Self::is_nonneg_untyped_int_expr(expr)
                } else {
                    Self::expr_adopts_expected_int_kind(inner, pk)
                }
            }
            ExprKind::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr,
                left,
                right,
            } => {
                if Self::is_untyped_int_expr(expr) {
                    if pk.is_unsigned() {
                        Self::is_nonneg_untyped_int_expr(expr)
                    } else {
                        true
                    }
                } else if matches!(left.kind, ExprKind::Int(_)) {
                    // Matches `checker.rs:2665-2670`: `lt = infer_expr_type_expected(left, Some(pk))`,
                    // then `rt = infer_expr_type_expected(right, Some(&lt))`, and returns `rt`.
                    Self::expr_adopts_expected_int_kind(left, pk)
                        && Self::expr_adopts_expected_int_kind(right, pk)
                } else {
                    // Matches `checker.rs:2665-2672`: `lt = infer_expr_type_expected(left, Some(pk))`,
                    // and because `left` is NOT a bare `ExprKind::Int(_)`, the binary result adopts `lt = pk`.
                    Self::expr_adopts_expected_int_kind(left, pk)
                }
            }
            ExprKind::Block(b) => b
                .tail
                .as_deref()
                .is_some_and(|t| Self::expr_adopts_expected_int_kind(t, pk)),
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                if let Some(t) = then_block.tail.as_deref() {
                    Self::expr_adopts_expected_int_kind(t, pk)
                } else {
                    else_branch
                        .as_deref()
                        .is_some_and(|e| Self::expr_adopts_expected_int_kind(e, pk))
                }
            }
            ExprKind::Match { arms, .. } => arms
                .first()
                .is_some_and(|arm| Self::expr_adopts_expected_int_kind(&arm.body, pk)),
            _ => false,
        }
    }

    /// Recursively checks argument/initializer compatibility against a declared `param_ty`
    /// (covering scalars, tuples, `Option[T]`, `Result[T, E]`, records, and enums), matching
    /// `checker.rs` E0205. Untyped integer literal coercion applies ONLY at top-level scalar
    /// expected sites — NOT inside `Some(1)`, `Ok(1)`, `Err(1)`, or `(1, 2)` (matching
    /// `checker.rs:2578-2581, 2929-2946`).
    pub(crate) fn check_param_type_compat(
        param_ty: &TypeExpr,
        arg_expr: Option<&Expr>,
        arg_val: &SymVal,
        defs: TypeDefs<'_>,
        allow_source_ty_fallback: bool,
    ) -> Result<(), String> {
        let base = resolve_alias_base(param_ty, defs.aliases)?;
        if matches!(base, TypeExpr::Named { name, .. } if name == "Any") {
            return Ok(());
        }
        if let Ok(expected_sort) = field_scalar_sort(base, defs.aliases) {
            match (expected_sort, arg_val) {
                (
                    ScalarSort::Int(pk),
                    SymVal::Scalar {
                        sort: ScalarSort::Int(ak),
                        source_ty,
                        frontend_kind,
                        ..
                    },
                ) => {
                    let fe_ak = frontend_kind.unwrap_or(*ak);
                    if pk == fe_ak {
                        return Ok(());
                    }
                    if allow_source_ty_fallback {
                        let src_ak = source_ty.as_deref().and_then(|s| {
                            let dummy = TypeExpr::Named {
                                name: s.to_string(),
                                version: None,
                                args: Vec::new(),
                                span: Span {
                                    file_id: 0,
                                    start: 0,
                                    end: 0,
                                    line: 0,
                                    col: 0,
                                },
                            };
                            match field_scalar_sort(&dummy, defs.aliases) {
                                Ok(ScalarSort::Int(k)) => Some(k),
                                _ => None,
                            }
                        });
                        if src_ak == Some(pk) {
                            return Ok(());
                        }
                    }
                    if let Some(expr) = arg_expr {
                        if Self::expr_adopts_expected_int_kind(expr, pk) {
                            return Ok(());
                        }
                    }
                    return Err(format!(
                        "cannot pass `{}` argument to `{}` parameter in migration lens (matches E0205); cast explicitly with `as`",
                        fe_ak.canonical_name(),
                        pk.canonical_name()
                    ));
                }
                (
                    ScalarSort::Bool,
                    SymVal::Scalar {
                        sort: ScalarSort::Bool,
                        ..
                    },
                )
                | (
                    ScalarSort::Text,
                    SymVal::Scalar {
                        sort: ScalarSort::Text,
                        ..
                    },
                ) => return Ok(()),
                _ => {
                    return Err(format!(
                        "cannot pass incompatible value where `{}` is expected in migration lens (matches E0205)",
                        param_ty.display_name()
                    ));
                }
            }
        }

        if let TypeExpr::Tuple(p_elems, _) = base {
            let SymVal::Tuple { elems: a_elems, .. } = arg_val else {
                return Err(format!(
                    "cannot pass non-tuple value where `{}` is expected in migration lens (matches E0205)",
                    param_ty.display_name()
                ));
            };
            if p_elems.len() != a_elems.len() {
                return Err(format!(
                    "tuple arity mismatch: expected `{}`, found {}-tuple in migration lens (matches E0205)",
                    param_ty.display_name(),
                    a_elems.len()
                ));
            }
            // Note: pass `None` for `arg_expr` because `checker.rs:2578-2581` infers tuple
            // elements without propagating outer `expected` types (`(1, 2)` is `(Int, Int)`).
            for i in 0..p_elems.len() {
                Self::check_param_type_compat(
                    &p_elems[i],
                    None,
                    &a_elems[i],
                    defs,
                    allow_source_ty_fallback,
                )?;
            }
            return Ok(());
        }

        if let Some(p_inner) = option_inner_type(base) {
            let SymVal::Enum {
                enum_name,
                decl_ty,
                payloads,
                ..
            } = arg_val
            else {
                return Err(format!(
                    "cannot pass non-Option value where `{}` is expected in migration lens (matches E0205)",
                    param_ty.display_name()
                ));
            };
            if enum_name != "Option" {
                return Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    enum_name,
                    param_ty.display_name()
                ));
            }
            if let Some(adt) = decl_ty {
                Self::types_static_compat(param_ty, adt, defs)?;
            } else if let Some(pvals) = payloads.get("Some") {
                if pvals.len() == 1 {
                    // Note: pass `None` for `arg_expr` because `checker.rs:2941-2946` infers
                    // `Some(1)` as `Option[Int]` without propagating outer `expected` types.
                    Self::check_param_type_compat(
                        p_inner,
                        None,
                        &pvals[0],
                        defs,
                        allow_source_ty_fallback,
                    )?;
                }
            }
            return Ok(());
        }

        if let Some((p_ok, p_err)) = result_inner_types(base) {
            let SymVal::Enum {
                enum_name,
                decl_ty,
                payloads,
                ..
            } = arg_val
            else {
                return Err(format!(
                    "cannot pass non-Result value where `{}` is expected in migration lens (matches E0205)",
                    param_ty.display_name()
                ));
            };
            if enum_name != "Result" {
                return Err(format!(
                    "cannot pass `{}` where `{}` is expected in migration lens (matches E0205)",
                    enum_name,
                    param_ty.display_name()
                ));
            }
            if let Some(adt) = decl_ty {
                Self::types_static_compat(param_ty, adt, defs)?;
            } else {
                // Note: pass `None` for `arg_expr` because `checker.rs:2929-2940` infers
                // `Ok(1)`/`Err(1)` without propagating outer `expected` types.
                if let Some(pvals) = payloads.get("Ok") {
                    if pvals.len() == 1 {
                        Self::check_param_type_compat(
                            p_ok,
                            None,
                            &pvals[0],
                            defs,
                            allow_source_ty_fallback,
                        )?;
                    }
                }
                if let Some(pvals) = payloads.get("Err") {
                    if pvals.len() == 1 {
                        Self::check_param_type_compat(
                            p_err,
                            None,
                            &pvals[0],
                            defs,
                            allow_source_ty_fallback,
                        )?;
                    }
                }
            }
            return Ok(());
        }

        if let TypeExpr::Named { name: bn, .. } = base {
            match arg_val {
                SymVal::Record { name, .. } if name == bn => return Ok(()),
                SymVal::Enum {
                    enum_name, decl_ty, ..
                } if enum_name == bn => {
                    if let Some(adt) = decl_ty {
                        Self::types_static_compat(param_ty, adt, defs)?;
                    }
                    return Ok(());
                }
                _ => {
                    return Err(format!(
                        "cannot pass incompatible value where `{}` is expected in migration lens (matches E0205)",
                        param_ty.display_name()
                    ));
                }
            }
        }

        Ok(())
    }

    pub(crate) fn check_int_operand_compat(
        left: &Expr,
        lv: &SymVal,
        right: &Expr,
        rv: &SymVal,
    ) -> Result<(), String> {
        let (Some(lk), Some(rk)) = (
            Self::sym_frontend_int_kind(lv),
            Self::sym_frontend_int_kind(rv),
        ) else {
            return Ok(());
        };
        if lk == rk {
            return Ok(());
        }
        // An untyped integer literal expression adopts the peer's width (matching `checker.rs:7424-7427`),
        // except negative constants cannot mix with unsigned integers (matching JIT/AOT signedness).
        let right_untyped_ok = if lk.is_unsigned() {
            Self::is_nonneg_untyped_int_expr(right)
        } else {
            Self::is_untyped_int_expr(right)
        };
        if right_untyped_ok {
            return Ok(());
        }
        let left_untyped_ok = if rk.is_unsigned() {
            Self::is_nonneg_untyped_int_expr(left)
        } else {
            Self::is_untyped_int_expr(left)
        };
        if left_untyped_ok {
            return Ok(());
        }
        Err(format!(
            "cannot mix integer operands `{}` and `{}` in migration lens (matches E0205); cast explicitly with `as`",
            lk.canonical_name(),
            rk.canonical_name()
        ))
    }

}
