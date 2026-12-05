use super::*;

impl<'a> LensEval<'a> {
    pub(crate) fn eval_block(
        &mut self,
        blk: &Block,
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let mut local_env = env.clone();
        for stmt in &blk.stmts {
            match stmt {
                Stmt::Let {
                    name,
                    value,
                    ty,
                    is_mut: false,
                    ..
                } => {
                    let mut v = self.eval_expr(value, &local_env, defs)?;
                    if let Some(ty) = ty {
                        Self::check_param_type_compat(ty, Some(value), &v, defs, false)?;
                        self.check_value_against_type(ty, &v, defs, &local_env)?;
                        v = Self::coerce_sym_to_type(ty, v, defs)?;
                    }
                    local_env.insert(name.clone(), v);
                }
                Stmt::LetTuple {
                    names,
                    value,
                    ty,
                    is_mut: false,
                    ..
                } => {
                    let mut v = self.eval_expr(value, &local_env, defs)?;
                    if let Some(ty) = ty {
                        Self::check_param_type_compat(ty, Some(value), &v, defs, false)?;
                        self.check_value_against_type(ty, &v, defs, &local_env)?;
                        v = Self::coerce_sym_to_type(ty, v, defs)?;
                    }
                    let SymVal::Tuple { elems, .. } = v else {
                        return Err("let-tuple destructuring requires tuple value".into());
                    };
                    if elems.len() != names.len() {
                        return Err("let-tuple arity mismatch".into());
                    }
                    for (n, e) in names.iter().zip(elems.into_iter()) {
                        if n != "_" {
                            local_env.insert(n.clone(), e);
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
        let tail = blk
            .tail
            .as_deref()
            .ok_or_else(|| "migration lens block must end with a value expression".to_string())?;
        self.eval_expr(tail, &local_env, defs)
    }

    pub(crate) fn expect_bool(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Bool,
                term,
                ..
            } => Ok(term.clone()),
            _ => Err("expected Bool expression in migration lens".into()),
        }
    }

    pub(crate) fn expect_int(v: &SymVal) -> Result<String, String> {
        match v {
            SymVal::Scalar {
                sort: ScalarSort::Int(_),
                term,
                ..
            } => Ok(term.clone()),
            _ => Err("expected Int expression in migration lens".into()),
        }
    }

    pub(crate) fn checked_integer(&mut self, operand: &SymVal, term: String) -> Result<SymVal, String> {
        let SymVal::Scalar {
            sort: ScalarSort::Int(kind),
            source_ty,
            frontend_kind,
            ..
        } = operand
        else {
            return Err("expected integer operand".into());
        };
        self.require(int_domain(*kind, &term));
        Ok(SymVal::Scalar {
            sort: ScalarSort::Int(*kind),
            source_ty: source_ty.clone(),
            frontend_kind: *frontend_kind,
            term,
        })
    }

    pub(crate) fn require(&mut self, condition: String) {
        self.safety_obligations
            .push(format!("(=> {} {condition})", self.path_cond));
    }

    pub(crate) fn eval_entry(
        &mut self,
        f: &FnDecl,
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        if env.len() != f.params.len() {
            return Err(format!(
                "unexpected arity for migration function `{}`",
                f.name
            ));
        }
        for p in &f.params {
            if p.is_inout {
                return Err("inout migration parameters are unsupported".into());
            }
            if let Some(pred) = &p.predicate {
                let mut scope = env.clone();
                scope.insert("self".into(), env[&p.name].clone());
                let ok = Self::expect_bool(&self.eval_expr(pred, &scope, defs)?)?;
                self.require(ok);
            }
        }
        for pred in &f.requires {
            let ok = Self::expect_bool(&self.eval_expr(pred, env, defs)?)?;
            self.require(ok);
        }
        let value = self.eval_block(&f.body, env, defs)?;
        if !f.ensures.is_empty() {
            let mut scope = env.clone();
            scope.insert("result".into(), value.clone());
            for post in &f.ensures {
                let ok = Self::expect_bool(&self.eval_expr(post, &scope, defs)?)?;
                self.require(ok);
            }
        }
        Ok(value)
    }

    pub(crate) fn eval_helper(
        &mut self,
        f: &FnDecl,
        env: BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let saved_v1_fallback = self.allow_v1_unversioned_records;
        self.allow_v1_unversioned_records = false;
        let res = (|| -> Result<SymVal, String> {
            let mut coerced_env = BTreeMap::new();
            for p in &f.params {
                let value = env.get(&p.name).ok_or("missing helper argument")?;
                self.check_value_against_type(&p.ty, value, defs, &env)?;
                coerced_env.insert(
                    p.name.clone(),
                    Self::coerce_sym_to_type(&p.ty, value.clone(), defs)?,
                );
            }
            let value = self.eval_entry(f, &coerced_env, defs)?;
            let ret_ty = f.ret_ty.as_ref().ok_or("expected helper return type")?;
            Self::check_param_type_compat(ret_ty, f.body.tail.as_deref(), &value, defs, false)?;
            self.check_value_against_type(ret_ty, &value, defs, &coerced_env)?;
            Self::coerce_sym_to_type(ret_ty, value, defs)
        })();
        self.allow_v1_unversioned_records = saved_v1_fallback;
        res
    }

    pub(crate) fn eval_expr(
        &mut self,
        expr: &Expr,
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        match &expr.kind {
            ExprKind::Int(n) => {
                let term = if *n < 0 {
                    format!("(- {})", -(*n as i128))
                } else {
                    n.to_string()
                };
                Ok(SymVal::Scalar {
                    sort: ScalarSort::Int(ScalarKind::I64),
                    source_ty: Some("Int".into()),
                    frontend_kind: None,
                    term,
                })
            }
            ExprKind::Bool(b) => Ok(SymVal::Scalar {
                sort: ScalarSort::Bool,
                source_ty: Some("Bool".into()),
                frontend_kind: None,
                term: if *b { "true".into() } else { "false".into() },
            }),
            ExprKind::Str(s) => Ok(SymVal::Scalar {
                sort: ScalarSort::Text,
                source_ty: Some("Text".into()),
                frontend_kind: None,
                term: text_term(s),
            }),
            ExprKind::Ident(s) => {
                if let Some(v) = env.get(s) {
                    return Ok(v.clone());
                }
                if let Some(ename) = self.resolve_unqualified_variant(s)? {
                    let t = self.tag_of(&ename, s);
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(t);
                    let decl_ty = if ename == "Option" && s == "None" {
                        Some(TypeExpr::Named {
                            name: "Option".into(),
                            version: None,
                            args: vec![TypeExpr::Named {
                                name: "Any".into(),
                                version: None,
                                args: Vec::new(),
                                span: expr.span,
                            }],
                            span: expr.span,
                        })
                    } else {
                        None
                    };
                    return Ok(SymVal::Enum {
                        enum_name: ename.clone(),
                        source_ty: Some(ename),
                        decl_ty,
                        tag: t.to_string(),
                        possible_tags,
                        payloads: BTreeMap::new(),
                    });
                }
                Err(format!("unresolved identifier `{}` in migration lens", s))
            }
            ExprKind::Field { target, field } => {
                // Qualified zero-arg enum constructor like `Mode.Legacy` or `Archive.WasZero`
                if let ExprKind::Ident(ename) = &target.kind {
                    if !env.contains_key(ename) {
                        if let Some(variants) = self.known_enum_variants.get(ename) {
                            if !variants.contains(field) {
                                return Err(format!(
                                    "enum `{}` has no variant `{}`",
                                    ename, field
                                ));
                            }
                            let t = self.tag_of(ename, field);
                            let mut possible_tags = BTreeSet::new();
                            possible_tags.insert(t);
                            return Ok(SymVal::Enum {
                                enum_name: ename.clone(),
                                source_ty: Some(ename.clone()),
                                decl_ty: None,
                                tag: t.to_string(),
                                possible_tags,
                                payloads: BTreeMap::new(),
                            });
                        }
                    }
                }
                let tv = self.eval_expr(target, env, defs)?;
                match tv {
                    SymVal::Record { name, fields, .. } => fields
                        .get(field)
                        .cloned()
                        .ok_or_else(|| format!("record `{}` has no field `{}`", name, field)),
                    _ => Err(format!("field access `.{}` on non-record value", field)),
                }
            }
            ExprKind::TupleIndex { target, index } => {
                let tv = self.eval_expr(target, env, defs)?;
                match tv {
                    SymVal::Tuple { elems, .. } => elems
                        .get(*index)
                        .cloned()
                        .ok_or_else(|| format!("tuple index `.{}` out of range", index)),
                    _ => Err(format!("tuple index `.{}` on non-tuple value", index)),
                }
            }
            ExprKind::Tuple(elems) => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e, env, defs)?);
                }
                Ok(SymVal::Tuple {
                    source_ty: None,
                    elems: out,
                })
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => {
                let mut raw_fields = BTreeMap::new();
                for (fname, fexpr) in fields {
                    let val = self.eval_expr(fexpr, env, defs)?;
                    if raw_fields.insert(fname.clone(), val).is_some() {
                        return Err(format!(
                            "duplicate field `{fname}` in record literal `{name}`"
                        ));
                    }
                }
                let empty_archives = BTreeMap::new();
                let top_defs = TypeDefs {
                    archives: &empty_archives,
                    ..defs
                };
                // JIT and LLVM AOT zero-initialize omitted fields rather than evaluating `= default`.
                // Therefore, a record literal is ONLY soundly modelable when EVERY declared field
                // is explicitly provided; omitted defaulted fields fail closed!
                let lit_exact_match = |rec: &RecordDecl| {
                    rec.fields.len() == raw_fields.len()
                        && rec.fields.iter().all(|f| raw_fields.contains_key(&f.name))
                };
                let (decl, field_defs, resolved_ver): (RecordDecl, TypeDefs<'_>, Option<String>) =
                    if let Some(ver) = version {
                        if self.v1_ver == Some(ver.as_str()) {
                            let rec = self.v1_defs.records.get(name).cloned().ok_or_else(|| {
                                format!("unknown V1 record `{name}@{ver}` in migration lens")
                            })?;
                            (rec, self.v1_defs, Some(ver.clone()))
                        } else if self.v2_ver == Some(ver.as_str()) {
                            let rec = self.v2_defs.records.get(name).cloned().ok_or_else(|| {
                                format!("unknown V2 record `{name}@{ver}` in migration lens")
                            })?;
                            (rec, self.v2_defs, Some(ver.clone()))
                        } else {
                            return Err(format!(
                                "unknown record version `{name}@{ver}` in migration lens"
                            ));
                        }
                    } else if let Some(arch) =
                        defs.archives.get(name).filter(|r| lit_exact_match(r))
                    {
                        (arch.clone(), defs, None)
                    } else if let Some(rec) = defs.records.get(name).filter(|r| lit_exact_match(r))
                    {
                        let ver_tag = if rec.attrs.iter().any(|a| a.name == "evolve.schema") {
                            self.v2_ver.map(str::to_string)
                        } else {
                            None
                        };
                        (rec.clone(), top_defs, ver_tag)
                    } else if self.allow_v1_unversioned_records {
                        if let Some(rec) = self
                            .v1_defs
                            .records
                            .get(name)
                            .filter(|r| lit_exact_match(r))
                        {
                            let ver_tag = if rec.attrs.iter().any(|a| a.name == "evolve.schema") {
                                self.v1_ver.map(str::to_string)
                            } else {
                                None
                            };
                            (rec.clone(), self.v1_defs, ver_tag)
                        } else {
                            return Err(format!(
                                "record literal `{name}` does not explicitly initialize all declared fields (omitted defaulted fields are unsupported in migration verifier)"
                            ));
                        }
                    } else {
                        return Err(format!(
                            "record literal `{name}` does not explicitly initialize all declared V2 fields (omitted defaulted fields are unsupported in migration verifier)"
                        ));
                    };

                if !lit_exact_match(&decl) {
                    return Err(format!(
                        "record literal `{}` must explicitly specify all declared fields of `{}` (omitted defaulted fields are unsupported in migration verifier)",
                        if let Some(v) = version {
                            format!("{name}@{v}")
                        } else {
                            name.clone()
                        },
                        decl.name
                    ));
                }

                let mut fvals = BTreeMap::new();
                for f in &decl.fields {
                    let raw = raw_fields.remove(&f.name).ok_or_else(|| {
                        format!(
                            "record literal `{name}` missing field `{}`",
                            f.name
                        )
                    })?;
                    let f_expr = fields.iter().find(|(fnm, _)| fnm == &f.name).map(|(_, e)| e);
                    Self::check_param_type_compat(&f.ty, f_expr, &raw, field_defs, false)?;
                    let coerced = Self::coerce_sym_to_type(&f.ty, raw, field_defs)?;
                    fvals.insert(f.name.clone(), coerced);
                }
                for f in &decl.fields {
                    let fv = fvals[&f.name].clone();
                    self.check_value_against_type(&f.ty, &fv, field_defs, &fvals)?;
                    if let Some(pred) = &f.predicate {
                        let mut local = fvals.clone();
                        local.insert("self".into(), fv);
                        let test = Self::expect_bool(&self.eval_expr(pred, &local, field_defs)?)?;
                        self.require(test);
                    }
                }
                let rec_val = SymVal::Record {
                    name: name.clone(),
                    version: resolved_ver,
                    source_ty: Some(name.clone()),
                    fields: fvals.clone(),
                };
                if !decl.where_clauses.is_empty() {
                    let mut local = fvals;
                    local.insert("self".into(), rec_val.clone());
                    for pred in &decl.where_clauses {
                        let test = Self::expect_bool(&self.eval_expr(pred, &local, field_defs)?)?;
                        self.require(test);
                    }
                }
                Ok(rec_val)
            }
            ExprKind::Call { callee, args } => {
                if args.iter().any(|a| a.name.is_some()) {
                    return Err(
                        "named arguments are not supported in migration lens calls (runtime binds arguments positionally)"
                            .into(),
                    );
                }
                // Support `.eq(other)` method calls (including `@derive(Eq)` expansions and
                // user-defined `impl Eq` / inherent `fn eq` on scalar, record, and enum types).
                if let ExprKind::Field { target, field } = &callee.kind {
                    if field == "eq" && args.len() == 1 {
                        let is_enum_ctor = matches!(&target.kind, ExprKind::Ident(ename) if !env.contains_key(ename) && self.known_enum_variants.contains_key(ename));
                        if !is_enum_ctor {
                            let tv = self.eval_expr(target, env, defs)?;
                            let av = self.eval_expr(&args[0].value, env, defs)?;
                            let eq = self.eval_method_eq(&tv, &av, Some(&args[0].value), defs)?;
                            return Ok(SymVal::Scalar {
                                sort: ScalarSort::Bool,
                                source_ty: Some("Bool".into()),
                                frontend_kind: None,
                                term: eq,
                            });
                        }
                    }
                }
                let (qualified_enum, cname): (Option<String>, &str) = match &callee.kind {
                    ExprKind::Ident(s) => (None, s.as_str()),
                    ExprKind::Field { target, field } => {
                        if let ExprKind::Ident(ename) = &target.kind {
                            if let Some(variants) = self.known_enum_variants.get(ename) {
                                if !variants.contains(field) {
                                    return Err(format!(
                                        "enum `{}` has no variant `{}`",
                                        ename, field
                                    ));
                                }
                                (Some(ename.clone()), field.as_str())
                            } else {
                                return Err("unsupported method call in migration lens".into());
                            }
                        } else {
                            return Err("unsupported callee in migration lens".into());
                        }
                    }
                    _ => return Err("unsupported indirect call in migration lens".into()),
                };

                // Unqualified user-defined pure functions take precedence at runtime over
                // unqualified builtin/enum variants (matching `lib.rs:6265` & `llvm_aot.rs:10571`,
                // e.g. `pub pure fn None() Option[Int] { Some(7) }` or `pub pure fn Some(x Int) ...`).
                if qualified_enum.is_none() {
                    if let Some(helper) = defs.pure_fns.get(cname) {
                        if helper.params.len() != args.len()
                            || !helper.type_params.is_empty()
                            || helper.is_async
                        {
                            return Err(format!(
                                "unsupported signature or arity for migration helper `{cname}`"
                            ));
                        }
                        let empty_archives = BTreeMap::new();
                        let helper_defs = TypeDefs {
                            archives: &empty_archives,
                            ..defs
                        };
                        let mut bindings = BTreeMap::new();
                        for (param, arg) in helper.params.iter().zip(args.iter()) {
                            let value = self.eval_expr(&arg.value, env, defs)?;
                            Self::check_param_type_compat(
                                &param.ty,
                                Some(&arg.value),
                                &value,
                                helper_defs,
                                false,
                            )?;
                            if param.is_inout
                                || bindings.insert(param.name.clone(), value).is_some()
                            {
                                return Err(format!("unsupported argument binding for `{cname}`"));
                            }
                        }
                        if !self.active_helpers.insert(cname.to_owned()) {
                            return Err(format!("recursive migration helper `{cname}`"));
                        }
                        let result = self.eval_helper(helper, bindings, helper_defs);
                        self.active_helpers.remove(cname);
                        return result;
                    }
                }

                // Builtin or user enum variant constructor (`Some(x)`, `Ok(x)`, `Err(x)`, `Enum.Var(...)`)
                let variant_enum = match qualified_enum {
                    Some(en) => Some(en),
                    None => self.resolve_unqualified_variant(cname)?,
                };
                if let Some(enum_name) = variant_enum {
                    let t = self.tag_of(&enum_name, cname);
                    let mut pvals = Vec::with_capacity(args.len());
                    for a in args {
                        pvals.push(self.eval_expr(&a.value, env, defs)?);
                    }
                    if enum_name == "Option" {
                        if cname == "None" {
                            return Err(
                                "`None` is a unit value, not a callable constructor (matches E0201/E0207); write `None` instead of `None()`"
                                    .into(),
                            );
                        }
                        let expected_arity = match cname {
                            "Some" => 1,
                            _ => {
                                return Err(format!(
                                    "unknown Option variant `{cname}` in migration lens"
                                ));
                            }
                        };
                        if pvals.len() != expected_arity {
                            return Err(format!(
                                "builtin constructor `Option.{cname}` expects {} argument(s), found {} (matches E0202)",
                                expected_arity,
                                pvals.len()
                            ));
                        }
                    } else if enum_name == "Result" {
                        let expected_arity = match cname {
                            "Ok" | "Err" => 1,
                            _ => {
                                return Err(format!(
                                    "unknown Result variant `{cname}` in migration lens"
                                ));
                            }
                        };
                        if pvals.len() != expected_arity {
                            return Err(format!(
                                "builtin constructor `Result.{cname}` expects {} argument(s), found {} (matches E0202)",
                                expected_arity,
                                pvals.len()
                            ));
                        }
                    }
                    let empty_archives = BTreeMap::new();
                    let top_defs = TypeDefs {
                        archives: &empty_archives,
                        ..defs
                    };
                    let enum_decl_and_defs = defs
                        .enums
                        .get(&enum_name)
                        .map(|ed| (ed.clone(), top_defs))
                        .or_else(|| {
                            self.v1_defs
                                .enums
                                .get(&enum_name)
                                .map(|ed| (ed.clone(), self.v1_defs))
                        });
                    if let Some((ed, ed_defs)) = enum_decl_and_defs {
                        if let Some(vdecl) = ed.variants.iter().find(|v| v.name == cname) {
                            if vdecl.fields.len() != pvals.len() {
                                return Err(format!(
                                    "enum variant `{enum_name}.{cname}` expects {} payload argument(s), found {}",
                                    vdecl.fields.len(),
                                    pvals.len()
                                ));
                            }
                            let mut coerced = Vec::with_capacity(pvals.len());
                            let mut v_env = BTreeMap::new();
                            for (pf, pv) in vdecl.fields.iter().zip(pvals.into_iter()) {
                                // Matches `checker.rs` E0205: enum variant payload arguments do NOT
                                // coerce untyped literals or mismatched widths/types implicitly.
                                Self::check_param_type_compat(&pf.ty, None, &pv, ed_defs, false)?;
                                let c = Self::coerce_sym_to_type(&pf.ty, pv, ed_defs)?;
                                v_env.insert(pf.name.clone(), c.clone());
                                coerced.push(c);
                            }
                            for (pf, pv) in vdecl.fields.iter().zip(coerced.iter()) {
                                self.check_value_against_type(&pf.ty, pv, ed_defs, &v_env)?;
                            }
                            pvals = coerced;
                        }
                    }
                    let mk_any = || TypeExpr::Named {
                        name: "Any".into(),
                        version: None,
                        args: Vec::new(),
                        span: expr.span,
                    };
                    let ctor_decl_ty = if enum_name == "Option" && cname == "Some" {
                        Some(TypeExpr::Named {
                            name: "Option".into(),
                            version: None,
                            args: vec![Self::sym_static_ty(&pvals[0]).unwrap_or_else(mk_any)],
                            span: expr.span,
                        })
                    } else if enum_name == "Result" && cname == "Ok" {
                        Some(TypeExpr::Named {
                            name: "Result".into(),
                            version: None,
                            args: vec![
                                Self::sym_static_ty(&pvals[0]).unwrap_or_else(mk_any),
                                mk_any(),
                            ],
                            span: expr.span,
                        })
                    } else if enum_name == "Result" && cname == "Err" {
                        Some(TypeExpr::Named {
                            name: "Result".into(),
                            version: None,
                            args: vec![
                                mk_any(),
                                Self::sym_static_ty(&pvals[0]).unwrap_or_else(mk_any),
                            ],
                            span: expr.span,
                        })
                    } else {
                        None
                    };
                    let mut possible_tags = BTreeSet::new();
                    possible_tags.insert(t);
                    let mut payloads = BTreeMap::new();
                    if !pvals.is_empty() {
                        payloads.insert(cname.to_string(), pvals);
                    }
                    return Ok(SymVal::Enum {
                        enum_name: enum_name.clone(),
                        source_ty: Some(enum_name),
                        decl_ty: ctor_decl_ty,
                        tag: t.to_string(),
                        possible_tags,
                        payloads,
                    });
                }

                Err(format!(
                    "unsupported or unanalyzed function call `{}` in migration lens",
                    cname
                ))
            }
            ExprKind::Unary { op, expr: inner } => {
                let iv = self.eval_expr(inner, env, defs)?;
                match op {
                    UnOp::Neg => {
                        let t = Self::expect_int(&iv)?;
                        self.checked_integer(&iv, format!("(- {t})"))
                    }
                    UnOp::Not => {
                        let t = Self::expect_bool(&iv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(not {})", t),
                        })
                    }
                    _ => Err("unsupported unary operator in migration lens".into()),
                }
            }
            ExprKind::Binary { op, left, right } => {
                let lv = self.eval_expr(left, env, defs)?;
                let saved = self.path_cond.clone();
                if matches!(op, BinOp::And | BinOp::Or) {
                    let left = Self::expect_bool(&lv)?;
                    let gate = if matches!(op, BinOp::And) {
                        left
                    } else {
                        format!("(not {left})")
                    };
                    self.path_cond = conjoin(&[saved.clone(), gate]);
                }
                let rv = self.eval_expr(right, env, defs)?;
                self.path_cond = saved;
                match op {
                    BinOp::Eq => {
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let eq = self.eval_source_eq(&lv, &rv, defs)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: eq,
                        })
                    }
                    BinOp::Ne => {
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let eq = self.eval_source_eq(&lv, &rv, defs)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(not {})", eq),
                        })
                    }
                    BinOp::And => {
                        let l = Self::expect_bool(&lv)?;
                        let r = Self::expect_bool(&rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(and {} {})", l, r),
                        })
                    }
                    BinOp::Or => {
                        let l = Self::expect_bool(&lv)?;
                        let r = Self::expect_bool(&rv)?;
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("(or {} {})", l, r),
                        })
                    }
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let l = Self::expect_int(&lv)?;
                        let r = Self::expect_int(&rv)?;
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let (
                            SymVal::Scalar {
                                sort: ScalarSort::Int(lk_be),
                                ..
                            },
                            SymVal::Scalar {
                                sort: ScalarSort::Int(rk_be),
                                ..
                            },
                        ) = (&lv, &rv)
                        else {
                            unreachable!()
                        };
                        // Match `llvm_aot.rs:9149-9156` & Cranelift JIT signedness selection!
                        let eff_sk = if *lk_be == ScalarKind::I64
                            && *rk_be != ScalarKind::I64
                            && matches!(left.kind, ExprKind::Int(_))
                        {
                            *rk_be
                        } else {
                            *lk_be
                        };
                        let l_eff = Self::reinterpret_int_term(&l, *lk_be, eff_sk);
                        let r_eff = Self::reinterpret_int_term(&r, *rk_be, eff_sk);
                        let sym = match op {
                            BinOp::Lt => "<",
                            BinOp::Le => "<=",
                            BinOp::Gt => ">",
                            BinOp::Ge => ">=",
                            _ => unreachable!(),
                        };
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Bool,
                            source_ty: Some("Bool".into()),
                            frontend_kind: None,
                            term: format!("({} {} {})", sym, l_eff, r_eff),
                        })
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                        let l = Self::expect_int(&lv)?;
                        let r = Self::expect_int(&rv)?;
                        Self::check_int_operand_compat(left, &lv, right, &rv)?;
                        let (
                            SymVal::Scalar {
                                sort: ScalarSort::Int(lk_be),
                                ..
                            },
                            SymVal::Scalar {
                                sort: ScalarSort::Int(rk_be),
                                ..
                            },
                        ) = (&lv, &rv)
                        else {
                            unreachable!()
                        };
                        let lk_fe = Self::sym_frontend_int_kind(&lv).unwrap_or(*lk_be);
                        let rk_fe = Self::sym_frontend_int_kind(&rv).unwrap_or(*rk_be);
                        // Matches `checker.rs:2665-2677` (`infer_expr_type` with `expected = None`),
                        // `llvm_aot.rs:9149`, and `lower_interfaces.rs:709`: ONLY a bare
                        // `ExprKind::Int(_)` left operand adopts the right operand's integer kind.
                        // A compound untyped left like `(0 + 0) + a` infers `Int` (`I64`) unless an
                        // outer expected scalar type pushes down into `left` (handled in
                        // `check_param_type_compat::expr_adopts_expected_int_kind`).
                        let fe_kind = if matches!(left.kind, ExprKind::Int(_)) {
                            rk_fe
                        } else {
                            lk_fe
                        };
                        let eff_sk = if *lk_be == ScalarKind::I64
                            && *rk_be != ScalarKind::I64
                            && matches!(left.kind, ExprKind::Int(_))
                        {
                            *rk_be
                        } else {
                            *lk_be
                        };
                        let static_source_ty = if matches!(left.kind, ExprKind::Int(_)) {
                            Self::sym_source_ty(&rv)
                        } else {
                            Self::sym_source_ty(&lv)
                        };
                        let l_eff = Self::reinterpret_int_term(&l, *lk_be, eff_sk);
                        let r_eff = Self::reinterpret_int_term(&r, *rk_be, eff_sk);
                        let term = match op {
                            BinOp::Add => format!("(+ {l_eff} {r_eff})"),
                            BinOp::Sub => format!("(- {l_eff} {r_eff})"),
                            BinOp::Mul => format!("(* {l_eff} {r_eff})"),
                            BinOp::Div | BinOp::Mod => {
                                self.require(format!("(distinct {r_eff} 0)"));
                                let q = encode_smt_tdiv(&l_eff, &r_eff);
                                if *op == BinOp::Div {
                                    q
                                } else {
                                    self.require(int_domain(eff_sk, &q));
                                    format!("(- {l_eff} (* {r_eff} {q}))")
                                }
                            }
                            _ => unreachable!(),
                        };
                        self.require(int_domain(eff_sk, &term));
                        Ok(SymVal::Scalar {
                            sort: ScalarSort::Int(eff_sk),
                            source_ty: static_source_ty
                                .or_else(|| Some(eff_sk.canonical_name().to_string())),
                            frontend_kind: Some(fe_kind),
                            term,
                        })
                    }
                    _ => Err(format!(
                        "unsupported binary operator `{:?}` in migration lens",
                        op
                    )),
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let iv = self.eval_expr(inner, env, defs)?;
                let ScalarSort::Int(kind) = field_scalar_sort(ty, defs.aliases)? else {
                    return Err(format!(
                        "unsupported migration cast to `{}`",
                        ty.display_name()
                    ));
                };
                let input = Self::expect_int(&iv)?;
                let modulus = 1u128 << kind.bit_width();
                let bits = format!("(mod {input} {modulus})");
                let term = if kind.is_signed() {
                    let sign = modulus / 2;
                    format!("(let ((bits {bits})) (ite (< bits {sign}) bits (- bits {modulus})))")
                } else {
                    bits
                };
                let cast_source_ty = match ty {
                    TypeExpr::Named { name, args, .. } if args.is_empty() => Some(name.clone()),
                    _ => Some(kind.canonical_name().to_string()),
                };
                let value = SymVal::Scalar {
                    sort: ScalarSort::Int(kind),
                    source_ty: cast_source_ty,
                    frontend_kind: Some(kind),
                    term,
                };
                self.check_value_against_type(ty, &value, defs, env)?;
                Ok(value)
            }
            ExprKind::Block(b) => self.eval_block(b, env, defs),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let cv = self.eval_expr(cond, env, defs)?;
                let c_smt = Self::expect_bool(&cv)?;
                let Some(else_expr) = else_branch.as_deref() else {
                    return Err(
                        "`if` expression in migration lens must have an `else` branch".into(),
                    );
                };
                let saved_pc = self.path_cond.clone();
                self.path_cond = conjoin(&[saved_pc.clone(), c_smt.clone()]);
                let tv = self.eval_block(then_block, env, defs)?;
                self.path_cond = conjoin(&[saved_pc.clone(), format!("(not {})", c_smt)]);
                let ev = self.eval_expr(else_expr, env, defs)?;
                self.path_cond = saved_pc;
                self.merge_sym(&c_smt, tv, ev, defs)
            }
            ExprKind::Match { scrutinee, arms } => {
                let sv = self.eval_expr(scrutinee, env, defs)?;
                self.eval_match(&sv, arms, env, defs)
            }
            _ => Err(format!(
                "unsupported expression in migration lens at line {}",
                expr.span.line
            )),
        }
    }

    /// Matches `pat` against symbolic value `sv`, returning `(cond_smt, bindings)`.
    /// Returns `Ok(None)` when the pattern is statically impossible for `sv` (e.g. `Some(a)` when
    /// `sv` is statically guaranteed to be `None` across all paths).
    pub(crate) fn match_pattern(
        &mut self,
        pat: &Pattern,
        sv: &SymVal,
        defs: TypeDefs<'_>,
    ) -> Result<Option<(String, BTreeMap<String, SymVal>)>, String> {
        match pat {
            Pattern::Wildcard(_) => Ok(Some(("true".into(), BTreeMap::new()))),
            Pattern::Ident(name, _) => {
                let mut binds = BTreeMap::new();
                if name != "_" {
                    binds.insert(name.clone(), sv.clone());
                }
                Ok(Some(("true".into(), binds)))
            }
            Pattern::Int(n, _) => {
                let t = Self::expect_int(sv)?;
                let lit = match sv {
                    // Cranelift JIT and LLVM AOT compare `Pattern::Int(i64)` against the raw
                    // 64-bit register via `icmp eq i64`, so a `UInt64` scrutinee matches the
                    // unsigned 64-bit two's-complement bit-pattern of `n` (e.g. `-1` == `u64::MAX`).
                    SymVal::Scalar {
                        sort: ScalarSort::Int(ScalarKind::U64),
                        ..
                    } => (*n as u64).to_string(),
                    _ => {
                        if *n < 0 {
                            format!("(- {})", -(*n as i128))
                        } else {
                            n.to_string()
                        }
                    }
                };
                Ok(Some((format!("(= {} {})", t, lit), BTreeMap::new())))
            }
            Pattern::Bool(b, _) => {
                let t = Self::expect_bool(sv)?;
                let lit = if *b { "true" } else { "false" };
                Ok(Some((format!("(= {} {})", t, lit), BTreeMap::new())))
            }
            Pattern::Str(s, _) => {
                let SymVal::Scalar {
                    sort: ScalarSort::Text,
                    term: t,
                    ..
                } = sv
                else {
                    return Err("text pattern on non-text scrutinee".into());
                };
                let id = text_term(s);
                Ok(Some((format!("(= {} {})", t, id), BTreeMap::new())))
            }
            Pattern::Variant { name, binding, .. } => {
                let SymVal::Enum {
                    enum_name,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } = sv
                else {
                    return Err(format!(
                        "variant pattern `{}` matched against non-enum value",
                        name
                    ));
                };
                let short = if let Some((pat_enum, vshort)) = name.rsplit_once('.') {
                    if pat_enum != enum_name {
                        return Err(format!(
                            "variant pattern `{}` does not match enum `{}`",
                            name, enum_name
                        ));
                    }
                    vshort
                } else {
                    name.as_str()
                };
                let expected_tag = self.tag_of(enum_name, short);
                if !possible_tags.contains(&expected_tag) {
                    // Statically dead arm (e.g. `Some(a)` when `up()` never constructs `Some`).
                    return Ok(None);
                }
                let cond = if possible_tags.len() == 1 {
                    "true".into()
                } else {
                    format!("(= {} {})", tag, expected_tag)
                };
                let mut binds = BTreeMap::new();
                if let Some(bname) = binding {
                    let Some(pvals) = payloads.get(short) else {
                        return Err(format!(
                            "variant `{}` has no payload to bind to `{}`",
                            short, bname
                        ));
                    };
                    if pvals.len() != 1 {
                        return Err(format!(
                            "variant `{}` payload arity mismatch for binding `{}`",
                            short, bname
                        ));
                    }
                    if bname != "_" {
                        let bound_val = if let Some(dt) = decl_ty.as_ref() {
                            let ptys = Self::enum_variant_payload_tys(dt, short, defs);
                            if let Some(pt) = ptys.first() {
                                self.adopt_static_ty(pvals[0].clone(), pt, defs)?
                            } else {
                                pvals[0].clone()
                            }
                        } else {
                            pvals[0].clone()
                        };
                        binds.insert(bname.clone(), bound_val);
                    }
                }
                Ok(Some((cond, binds)))
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let SymVal::Enum {
                    enum_name,
                    decl_ty,
                    tag,
                    possible_tags,
                    payloads,
                    ..
                } = sv
                else {
                    return Err(format!(
                        "variant pattern `{}` matched against non-enum value",
                        name
                    ));
                };
                let short = if let Some((pat_enum, vshort)) = name.rsplit_once('.') {
                    if pat_enum != enum_name {
                        return Err(format!(
                            "variant pattern `{}` does not match enum `{}`",
                            name, enum_name
                        ));
                    }
                    vshort
                } else {
                    name.as_str()
                };
                let expected_tag = self.tag_of(enum_name, short);
                if !possible_tags.contains(&expected_tag) {
                    return Ok(None);
                }
                let Some(pvals) = payloads.get(short) else {
                    if patterns.is_empty() {
                        let cond = if possible_tags.len() == 1 {
                            "true".into()
                        } else {
                            format!("(= {} {})", tag, expected_tag)
                        };
                        return Ok(Some((cond, BTreeMap::new())));
                    }
                    return Err(format!("variant `{}` has no payload values", short));
                };
                if pvals.len() != patterns.len() {
                    return Err(format!("variant `{}` pattern arity mismatch", short));
                }
                let mut conds = Vec::new();
                if possible_tags.len() > 1 {
                    conds.push(format!("(= {} {})", tag, expected_tag));
                }
                let ptys = decl_ty
                    .as_ref()
                    .map(|dt| Self::enum_variant_payload_tys(dt, short, defs))
                    .unwrap_or_default();
                let mut binds = BTreeMap::new();
                for (i, (subp, subv)) in patterns.iter().zip(pvals.iter()).enumerate() {
                    let aligned = if let Some(pt) = ptys.get(i) {
                        self.adopt_static_ty(subv.clone(), pt, defs)?
                    } else {
                        subv.clone()
                    };
                    let Some((sc, sb)) = self.match_pattern(subp, &aligned, defs)? else {
                        return Ok(None);
                    };
                    if sc != "true" {
                        conds.push(sc);
                    }
                    binds.extend(sb);
                }
                Ok(Some((conjoin(&conds), binds)))
            }
            Pattern::Tuple(subpats, _) => {
                let SymVal::Tuple { elems, .. } = sv else {
                    return Err("tuple pattern matched against non-tuple value".into());
                };
                if subpats.len() != elems.len() {
                    return Err("tuple pattern arity mismatch".into());
                }
                let mut conds = Vec::new();
                let mut binds = BTreeMap::new();
                for (subp, subv) in subpats.iter().zip(elems.iter()) {
                    let Some((sc, sb)) = self.match_pattern(subp, subv, defs)? else {
                        return Ok(None);
                    };
                    if sc != "true" {
                        conds.push(sc);
                    }
                    binds.extend(sb);
                }
                Ok(Some((conjoin(&conds), binds)))
            }
        }
    }

    pub(crate) fn eval_match(
        &mut self,
        sv: &SymVal,
        arms: &[MatchArm],
        env: &BTreeMap<String, SymVal>,
        defs: TypeDefs<'_>,
    ) -> Result<SymVal, String> {
        let mut reachable_arms: Vec<(String, SymVal)> = Vec::new();
        let mut covered_unconditionally = false;
        let entry_path = self.path_cond.clone();
        let mut remaining = entry_path.clone();

        for arm in arms {
            if covered_unconditionally {
                break;
            }
            self.path_cond = remaining.clone();
            if arm.patterns.len() != 1 {
                // Handle multi-pattern OR arms (no bindings allowed across differing patterns)
                let mut or_conds = Vec::new();
                let mut any_reachable = false;
                for pat in &arm.patterns {
                    if let Some((pc, pb)) = self.match_pattern(pat, sv, defs)? {
                        if !pb.is_empty() {
                            return Err(
                                "bindings in OR-patterns are not supported in migration lens"
                                    .into(),
                            );
                        }
                        any_reachable = true;
                        or_conds.push(pc);
                    }
                }
                if !any_reachable {
                    continue;
                }
                let pat_cond = if or_conds.iter().any(|c| c == "true") {
                    "true".into()
                } else if or_conds.len() == 1 {
                    or_conds.remove(0)
                } else {
                    format!("(or {})", or_conds.join(" "))
                };
                self.path_cond = conjoin(&[remaining.clone(), pat_cond.clone()]);
                let full_cond = if let Some(g) = &arm.guard {
                    let gv = self.eval_expr(g, env, defs)?;
                    let g_smt = Self::expect_bool(&gv)?;
                    if pat_cond == "true" {
                        g_smt
                    } else {
                        format!("(and {} {})", pat_cond, g_smt)
                    }
                } else {
                    pat_cond
                };
                self.path_cond = conjoin(&[remaining.clone(), full_cond.clone()]);
                remaining = conjoin(&[remaining, format!("(not {full_cond})")]);
                let val = self.eval_expr(&arm.body, env, defs)?;
                if full_cond == "true" {
                    covered_unconditionally = true;
                }
                reachable_arms.push((full_cond, val));
                continue;
            }

            let pat = &arm.patterns[0];
            let Some((pat_cond, binds)) = self.match_pattern(pat, sv, defs)? else {
                // Statically unreachable arm — skip safely!
                continue;
            };
            let mut arm_env = env.clone();
            arm_env.extend(binds);
            self.path_cond = conjoin(&[remaining.clone(), pat_cond.clone()]);
            let full_cond = if let Some(g) = &arm.guard {
                let gv = self.eval_expr(g, &arm_env, defs)?;
                let g_smt = Self::expect_bool(&gv)?;
                if pat_cond == "true" {
                    g_smt
                } else {
                    format!("(and {} {})", pat_cond, g_smt)
                }
            } else {
                pat_cond
            };
            if full_cond == "false" {
                continue;
            }
            self.path_cond = conjoin(&[remaining.clone(), full_cond.clone()]);
            remaining = conjoin(&[remaining, format!("(not {full_cond})")]);
            let val = self.eval_expr(&arm.body, &arm_env, defs)?;
            if full_cond == "true" {
                covered_unconditionally = true;
            }
            reachable_arms.push((full_cond, val));
        }

        self.path_cond = entry_path;
        if reachable_arms.is_empty() {
            return Err("match expression in migration lens has no reachable arms".into());
        }
        if !covered_unconditionally {
            let cases: Vec<_> = reachable_arms
                .iter()
                .map(|(cond, _)| cond.as_str())
                .collect();
            let exhaust = if cases.len() == 1 {
                cases[0].to_string()
            } else {
                format!("(or {})", cases.join(" "))
            };
            self.require(exhaust);
        }

        // Fold reachable arms from back to front: (ite cond_0 val_0 (ite cond_1 val_1 ... last_val))
        let mut iter = reachable_arms.into_iter().rev();
        let (_, mut acc) = iter.next().unwrap();
        for (cond, val) in iter {
            acc = self.merge_sym(&cond, val, acc, defs)?;
        }
        // Match `lower_interfaces.rs:1219-1230` & `1341-1379`: static type of `match`
        // comes from the first arm in source order WITH its full pattern binding `TypeExpr`s in
        // scope (even if that arm is statically unreachable, and recursively for nested `match`es).
        let sv_static_ty = Self::sym_static_ty(sv);
        let ty_env: BTreeMap<String, TypeExpr> = env
            .iter()
            .filter_map(|(k, v)| Self::sym_static_ty(v).map(|t| (k.clone(), t)))
            .collect();
        let mut chosen_arm_ty: Option<TypeExpr> = None;
        let mut seen_arm_tys: Vec<TypeExpr> = Vec::with_capacity(arms.len());
        for arm in arms {
            let mut arm_ty_env = ty_env.clone();
            for pat in &arm.patterns {
                self.bind_pattern_static_tys(
                    Some(sv),
                    sv_static_ty.as_ref(),
                    pat,
                    &mut arm_ty_env,
                    defs,
                );
            }
            if let Some(g) = &arm.guard {
                self.infer_expr_static_ty(g, &arm_ty_env, defs)?;
            }
            let arm_ty = self.infer_expr_static_ty(&arm.body, &arm_ty_env, defs)?;
            for prev in &seen_arm_tys {
                self.check_branch_static_types_compat(prev, &arm_ty, defs)?;
            }
            if chosen_arm_ty.is_none()
                && !matches!(&arm_ty, TypeExpr::Named { name, .. } if name == "Any")
            {
                chosen_arm_ty = Some(arm_ty.clone());
            }
            seen_arm_tys.push(arm_ty);
        }
        if let Some(arm_ty) = chosen_arm_ty {
            acc = self.adopt_static_ty(acc, &arm_ty, defs)?;
        }
        Ok(acc)
    }
}

pub(crate) trait DrainCompat<K, V> {
    fn drain_filter_compat(&mut self) -> Vec<(K, V)>;
}

impl<K: Ord, V> DrainCompat<K, V> for BTreeMap<K, V> {
    fn drain_filter_compat(&mut self) -> Vec<(K, V)> {
        std::mem::take(self).into_iter().collect()
    }
}

