use super::*;

impl SmtQuery {
    pub fn new(pure_fns: impl Into<Arc<BTreeMap<String, FnDecl>>>) -> Self {
        Self {
            pure_fns: pure_fns.into(),
            pure_fn_overloads: Arc::new(BTreeMap::new()),
            type_aliases: Arc::new(BTreeMap::new()),
            precomputed_float_fns: None,
            precomputed_fn_param_sorts: None,
            vars: BTreeMap::new(),
            premises: Vec::new(),
            goal: "true".into(),
            rlimit: 500_000,
            speculative: false,
        }
    }

    pub fn with_type_aliases(
        mut self,
        type_aliases: impl Into<Arc<BTreeMap<String, TypeAliasDecl>>>,
    ) -> Self {
        self.type_aliases = type_aliases.into();
        self
    }

    pub fn with_pure_fn_overloads(
        mut self,
        pure_fn_overloads: impl Into<Arc<BTreeMap<String, Vec<String>>>>,
    ) -> Self {
        self.pure_fn_overloads = pure_fn_overloads.into();
        self
    }

    pub fn with_precomputed_sorts(
        mut self,
        float_fns: Arc<BTreeMap<String, SmtSort>>,
        fn_param_sorts: Arc<BTreeMap<String, Vec<SmtSort>>>,
    ) -> Self {
        self.precomputed_float_fns = Some(float_fns);
        self.precomputed_fn_param_sorts = Some(fn_param_sorts);
        self
    }

    pub fn declare_int(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Int);
    }

    pub fn declare_bool(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Bool);
    }

    pub fn declare_real(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Real);
    }

    pub fn declare_f64(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Float64);
    }

    pub fn declare_f32(&mut self, name: impl Into<String>) {
        self.vars.insert(name.into(), SmtSort::Float32);
    }

    pub(super) fn collect_query_tokens(&self) -> BTreeSet<String> {
        let mut tokens = BTreeSet::new();
        for s in self.premises.iter().chain(std::iter::once(&self.goal)) {
            collect_smt_tokens(s, &mut tokens);
        }
        tokens
    }

    pub(super) fn referenced_pure_fns_from_tokens(&self, tokens: &BTreeSet<String>) -> BTreeSet<String> {
        let mut needed = BTreeSet::new();
        let mut stack: Vec<String> = Vec::new();
        for name in self.pure_fns.keys() {
            if tokens.contains(&smt_ident(name)) {
                if needed.insert(name.clone()) {
                    stack.push(name.clone());
                }
            }
        }
        while let Some(cur) = stack.pop() {
            if let Some(f) = self.pure_fns.get(&cur) {
                let mut deps = Vec::new();
                collect_calls_in_block(&f.body, &mut deps);
                for d in deps {
                    if self.pure_fns.contains_key(&d) && needed.insert(d.clone()) {
                        stack.push(d);
                    }
                }
            }
        }
        needed
    }

    pub fn uses_ieee_fp(&self) -> bool {
        for s in self.premises.iter().chain(std::iter::once(&self.goal)) {
            if s.contains("(fp ") || s.contains("fp.") || s.contains("to_fp") {
                return true;
            }
        }
        let tokens = self.collect_query_tokens();
        if self
            .vars
            .iter()
            .any(|(name, s)| s.is_fp() && tokens.contains(&smt_ident(name)))
        {
            return true;
        }
        let ref_fns = self.referenced_pure_fns_from_tokens(&tokens);
        ref_fns.iter().any(|name| {
            self.pure_fns.get(name).is_some_and(|f| {
                f.ret_ty
                    .as_ref()
                    .and_then(|t| type_to_smt_sort_enum_with_aliases(t, &self.type_aliases).ok())
                    .is_some_and(|s| s.is_fp())
                    || f.params.iter().any(|p| {
                        type_to_smt_sort_enum_with_aliases(&p.ty, &self.type_aliases)
                            .ok()
                            .is_some_and(|s| s.is_fp())
                    })
            })
        })
    }

    pub fn float_var_sorts(&self) -> BTreeMap<String, SmtSort> {
        self.vars
            .iter()
            .filter_map(|(k, v)| if v.is_float_like() { Some((k.clone(), *v)) } else { None })
            .collect()
    }

    pub fn float_fn_sorts(&self) -> Cow<'_, BTreeMap<String, SmtSort>> {
        if let Some(pre) = &self.precomputed_float_fns {
            return Cow::Borrowed(pre.as_ref());
        }
        Cow::Owned(
            self.pure_fns
                .iter()
                .filter_map(|(name, f)| {
                    let s = f
                        .ret_ty
                        .as_ref()
                        .and_then(|t| {
                            type_to_smt_sort_enum_with_aliases(t, &self.type_aliases).ok()
                        })?;
                    if s.is_float_like() {
                        Some((name.clone(), s))
                    } else {
                        None
                    }
                })
                .collect(),
        )
    }

    pub fn fn_param_sorts(&self) -> Cow<'_, BTreeMap<String, Vec<SmtSort>>> {
        if let Some(pre) = &self.precomputed_fn_param_sorts {
            return Cow::Borrowed(pre.as_ref());
        }
        Cow::Owned(fn_param_sorts_from_map_with_aliases(
            &self.pure_fns,
            &self.type_aliases,
        ))
    }

    pub fn real_var_set(&self) -> BTreeSet<String> {
        self.vars
            .iter()
            .filter_map(|(k, v)| if v.is_float_like() { Some(k.clone()) } else { None })
            .collect()
    }

    pub fn real_fn_set(&self) -> BTreeSet<String> {
        self.float_fn_sorts().keys().cloned().collect()
    }

    pub(super) fn is_builtin_smt_fn(fname: &str) -> bool {
        matches!(
            fname,
            "len"
                | "is_finite"
                | "__smt_bind_eq"
                | "__smt_const_array"
                | "__smt_store"
                | "__smt_list_get"
                | "Some"
                | "Ok"
                | "Err"
                | "set_contains"
                | "set_insert"
                | "set_remove"
                | "map_get"
                | "map_contains"
        )
    }

    pub(super) fn find_undefined_callee(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if !Self::is_builtin_smt_fn(fname) && !self.pure_fns.contains_key(fname) {
                        return Some(fname.clone());
                    }
                }
                for a in args {
                    if let Some(missing) = self.find_undefined_callee(&a.value) {
                        return Some(missing);
                    }
                }
                None
            }
            ExprKind::Binary { left, right, .. } => self
                .find_undefined_callee(left)
                .or_else(|| self.find_undefined_callee(right)),
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::Old(inner) => self.find_undefined_callee(inner),
            ExprKind::Field { target, .. } => self.find_undefined_callee(target),
            ExprKind::Index { target, index } => self
                .find_undefined_callee(target)
                .or_else(|| self.find_undefined_callee(index)),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => self
                .find_undefined_callee(cond)
                .or_else(|| self.find_undefined_callee_block(then_block))
                .or_else(|| {
                    else_branch
                        .as_deref()
                        .and_then(|e| self.find_undefined_callee(e))
                }),
            ExprKind::Match { scrutinee, arms } => self
                .find_undefined_callee(scrutinee)
                .or_else(|| {
                    arms.iter().find_map(|a| {
                        a.guard
                            .as_ref()
                            .and_then(|g| self.find_undefined_callee(g))
                            .or_else(|| self.find_undefined_callee(&a.body))
                    })
                }),
            ExprKind::Block(b) => self.find_undefined_callee_block(b),
            ExprKind::Quantifier { lo, hi, body, .. } => self
                .find_undefined_callee(lo)
                .or_else(|| self.find_undefined_callee(hi))
                .or_else(|| self.find_undefined_callee(body)),
            _ => None,
        }
    }

    pub(super) fn find_undefined_callee_block(&self, blk: &Block) -> Option<String> {
        for s in &blk.stmts {
            match s {
                Stmt::Let { value, .. } => {
                    if let Some(m) = self.find_undefined_callee(value) {
                        return Some(m);
                    }
                }
                Stmt::Return { value: Some(e), .. } => {
                    if let Some(m) = self.find_undefined_callee(e) {
                        return Some(m);
                    }
                }
                Stmt::Expr { expr, .. } => {
                    if let Some(m) = self.find_undefined_callee(expr) {
                        return Some(m);
                    }
                }
                _ => {}
            }
        }
        blk.tail
            .as_deref()
            .and_then(|e| self.find_undefined_callee(e))
    }

    pub(super) fn guess_expr_smt_sort(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        local_sorts: &BTreeMap<String, SmtSort>,
    ) -> Option<SmtSort> {
        match &expr.kind {
            ExprKind::Int(_) => Some(SmtSort::Int),
            ExprKind::Float(_) => Some(SmtSort::Float64),
            ExprKind::Bool(_) => Some(SmtSort::Bool),
            ExprKind::Ident(v) => {
                if let Some(s) = local_sorts.get(v) {
                    return Some(*s);
                }
                let mapped = subst.get(v).unwrap_or(v);
                local_sorts
                    .get(mapped)
                    .or_else(|| self.vars.get(mapped))
                    .or_else(|| self.vars.get(v))
                    .copied()
            }
            ExprKind::Field { target, field } => {
                if let Some((key, _)) = resolve_smt_field_path(
                    &Expr {
                        kind: ExprKind::Field {
                            target: target.clone(),
                            field: field.clone(),
                        },
                        span: expr.span,
                    },
                    subst,
                ) {
                    if let Some(s) = local_sorts.get(&key).or_else(|| self.vars.get(&key)) {
                        return Some(*s);
                    }
                }
                None
            }
            ExprKind::Cast { ty, .. } => {
                type_to_smt_sort_enum_with_aliases(ty, &self.type_aliases).ok()
            }
            ExprKind::Unary { op: UnOp::Not, .. } => Some(SmtSort::Bool),
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                self.guess_expr_smt_sort(inner, subst, local_sorts)
            }
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => Some(SmtSort::Bool),
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                    let ls = self.guess_expr_smt_sort(left, subst, local_sorts);
                    let rs = self.guess_expr_smt_sort(right, subst, local_sorts);
                    if ls.is_some_and(|s| s.is_float_like()) {
                        ls
                    } else if rs.is_some_and(|s| s.is_float_like()) {
                        rs
                    } else if ls == Some(SmtSort::Int) || rs == Some(SmtSort::Int) {
                        Some(SmtSort::Int)
                    } else {
                        None
                    }
                }
                _ => Some(SmtSort::Int),
            },
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fnm) = &callee.kind {
                    match fnm.as_str() {
                        "int_to_float" => Some(SmtSort::Float64),
                        "float_to_int" | "len" | "popcnt" | "clz" | "ctz"
                        | "wrapping_add" | "wrapping_sub" | "wrapping_mul" => Some(SmtSort::Int),
                        "is_finite" | "float_is_nan" => Some(SmtSort::Bool),
                        _ => self
                            .pure_fns
                            .get(fnm)
                            .and_then(|f| {
                                f.ret_ty
                                    .as_ref()
                                    .and_then(|rt| type_to_smt_sort_enum_with_aliases(rt, &self.type_aliases).ok())
                            })
                            .or_else(|| {
                                let (mangled, _) =
                                    self.resolve_smt_overload(fnm, args, subst, local_sorts, expr.span)?;
                                self.pure_fns.get(&mangled).and_then(|f| {
                                    f.ret_ty
                                        .as_ref()
                                        .and_then(|rt| type_to_smt_sort_enum_with_aliases(rt, &self.type_aliases).ok())
                                })
                            }),
                    }
                } else {
                    None
                }
            }
            ExprKind::If { then_block, else_branch, .. } => then_block
                .tail
                .as_deref()
                .and_then(|e| self.guess_expr_smt_sort(e, subst, local_sorts))
                .or_else(|| {
                    else_branch
                        .as_deref()
                        .and_then(|e| self.guess_expr_smt_sort(e, subst, local_sorts))
                }),
            ExprKind::Block(b) => b
                .tail
                .as_deref()
                .and_then(|e| self.guess_expr_smt_sort(e, subst, local_sorts)),
            _ => None,
        }
    }

    pub(super) fn resolve_smt_overload(
        &self,
        fname: &str,
        raw_args: &[CallArg],
        subst: &BTreeMap<String, String>,
        local_sorts: &BTreeMap<String, SmtSort>,
        sp: Span,
    ) -> Option<(String, Vec<ResolvedCallArg>)> {
        let cands = self.pure_fn_overloads.get(fname)?;
        let mut matched: Option<(String, Vec<ResolvedCallArg>)> = None;
        for mangled in cands {
            let Some(fdecl) = self.pure_fns.get(mangled) else {
                continue;
            };
            let Ok(resolved) = resolve_call_args(&fdecl.params, raw_args, sp) else {
                continue;
            };
            let mut ok = true;
            for (p, r) in fdecl.params.iter().zip(resolved.iter()) {
                if r.is_default {
                    continue;
                }
                let Ok(psort) = type_to_smt_sort_enum_with_aliases(&p.ty, &self.type_aliases) else {
                    ok = false;
                    break;
                };
                if let Some(asort) = self.guess_expr_smt_sort(&r.arg.value, subst, local_sorts) {
                    let compat = (psort == SmtSort::Int && asort == SmtSort::Int)
                        || (psort == SmtSort::Bool && asort == SmtSort::Bool)
                        || (psort.is_float_like() && asort.is_float_like());
                    if !compat {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if matched.is_some() {
                    return None;
                }
                matched = Some((mangled.clone(), resolved));
            }
        }
        matched
    }

    pub fn canonicalize_expr_calls_with_subst(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
    ) -> Expr {
        let locals = BTreeMap::new();
        self.canonicalize_expr_calls_inner(expr, subst, &locals)
    }

    pub(super) fn canonicalize_expr_calls_inner(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        local_sorts: &BTreeMap<String, SmtSort>,
    ) -> Expr {
        let sp = expr.span;
        let kind = match &expr.kind {
            ExprKind::Call { callee, args } => {
                let mut nc = self.canonicalize_expr_calls_inner(callee, subst, local_sorts);
                let raw_args: Vec<CallArg> = args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: self.canonicalize_expr_calls_inner(&a.value, subst, local_sorts),
                    })
                    .collect();
                let final_args = if let ExprKind::Ident(fname) = nc.kind.clone() {
                    if let Some(fdecl) = self.pure_fns.get(&fname) {
                        if let Ok(resolved) = resolve_call_args(&fdecl.params, &raw_args, sp) {
                            resolved
                                .into_iter()
                                .map(|r| CallArg {
                                    name: None,
                                    value: self.canonicalize_expr_calls_inner(&r.arg.value, subst, local_sorts),
                                })
                                .collect()
                        } else {
                            raw_args
                        }
                    } else if let Some((mangled, resolved)) =
                        self.resolve_smt_overload(&fname, &raw_args, subst, local_sorts, sp)
                    {
                        nc = Expr {
                            kind: ExprKind::Ident(mangled),
                            span: nc.span,
                        };
                        resolved
                            .into_iter()
                            .map(|r| CallArg {
                                name: None,
                                value: self.canonicalize_expr_calls_inner(&r.arg.value, subst, local_sorts),
                            })
                            .collect()
                    } else {
                        raw_args
                    }
                } else {
                    raw_args
                };
                ExprKind::Call {
                    callee: Box::new(nc),
                    args: final_args,
                }
            }
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(self.canonicalize_expr_calls_inner(left, subst, local_sorts)),
                right: Box::new(self.canonicalize_expr_calls_inner(right, subst, local_sorts)),
            },
            ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
                op: *op,
                expr: Box::new(self.canonicalize_expr_calls_inner(inner, subst, local_sorts)),
            },
            ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
                expr: Box::new(self.canonicalize_expr_calls_inner(inner, subst, local_sorts)),
                ty: ty.clone(),
            },
            ExprKind::Old(inner) => {
                ExprKind::Old(Box::new(self.canonicalize_expr_calls_inner(inner, subst, local_sorts)))
            }
            ExprKind::Field { target, field } => ExprKind::Field {
                target: Box::new(self.canonicalize_expr_calls_inner(target, subst, local_sorts)),
                field: field.clone(),
            },
            ExprKind::Index { target, index } => ExprKind::Index {
                target: Box::new(self.canonicalize_expr_calls_inner(target, subst, local_sorts)),
                index: Box::new(self.canonicalize_expr_calls_inner(index, subst, local_sorts)),
            },
            ExprKind::If { cond, then_block, else_branch } => ExprKind::If {
                cond: Box::new(self.canonicalize_expr_calls_inner(cond, subst, local_sorts)),
                then_block: self.canonicalize_block_calls_inner(then_block, subst, local_sorts),
                else_branch: else_branch
                    .as_deref()
                    .map(|e| Box::new(self.canonicalize_expr_calls_inner(e, subst, local_sorts))),
            },
            ExprKind::Match { scrutinee, arms } => ExprKind::Match {
                scrutinee: Box::new(self.canonicalize_expr_calls_inner(scrutinee, subst, local_sorts)),
                arms: arms
                    .iter()
                    .map(|a| MatchArm {
                        patterns: a.patterns.clone(),
                        guard: a
                            .guard
                            .as_ref()
                            .map(|g| self.canonicalize_expr_calls_inner(g, subst, local_sorts)),
                        body: self.canonicalize_expr_calls_inner(&a.body, subst, local_sorts),
                        span: a.span,
                    })
                    .collect(),
            },
            ExprKind::Block(blk) => {
                ExprKind::Block(self.canonicalize_block_calls_inner(blk, subst, local_sorts))
            }
            ExprKind::Quantifier { is_forall, var, lo, hi, body } => {
                let mut q_locals = local_sorts.clone();
                q_locals.insert(var.clone(), SmtSort::Int);
                ExprKind::Quantifier {
                    is_forall: *is_forall,
                    var: var.clone(),
                    lo: Box::new(self.canonicalize_expr_calls_inner(lo, subst, local_sorts)),
                    hi: Box::new(self.canonicalize_expr_calls_inner(hi, subst, local_sorts)),
                    body: Box::new(self.canonicalize_expr_calls_inner(body, subst, &q_locals)),
                }
            }
            other => other.clone(),
        };
        Expr { kind, span: sp }
    }

    pub fn canonicalize_block_calls_with_subst(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
    ) -> Block {
        let locals = BTreeMap::new();
        self.canonicalize_block_calls_inner(blk, subst, &locals)
    }

    pub(super) fn canonicalize_block_calls_inner(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
        outer_locals: &BTreeMap<String, SmtSort>,
    ) -> Block {
        let mut locals = outer_locals.clone();
        let mut stmts = Vec::with_capacity(blk.stmts.len());
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, ty, value, is_mut, span } => {
                    let cval = self.canonicalize_expr_calls_inner(value, subst, &locals);
                    let lsort = ty
                        .as_ref()
                        .and_then(|t| type_to_smt_sort_enum_with_aliases(t, &self.type_aliases).ok())
                        .or_else(|| self.guess_expr_smt_sort(&cval, subst, &locals));
                    if let Some(sr) = lsort {
                        locals.insert(name.clone(), sr);
                    }
                    stmts.push(Stmt::Let {
                        name: name.clone(),
                        ty: ty.clone(),
                        value: cval,
                        is_mut: *is_mut,
                        span: *span,
                    });
                }
                Stmt::Return { value, span } => stmts.push(Stmt::Return {
                    value: value
                        .as_ref()
                        .map(|v| self.canonicalize_expr_calls_inner(v, subst, &locals)),
                    span: *span,
                }),
                Stmt::Expr { expr, is_discard, span } => stmts.push(Stmt::Expr {
                    expr: self.canonicalize_expr_calls_inner(expr, subst, &locals),
                    is_discard: *is_discard,
                    span: *span,
                }),
                Stmt::Assert { cond, span } => stmts.push(Stmt::Assert {
                    cond: self.canonicalize_expr_calls_inner(cond, subst, &locals),
                    span: *span,
                }),
                other => stmts.push(other.clone()),
            }
        }
        Block {
            stmts,
            tail: blk
                .tail
                .as_deref()
                .map(|t| Box::new(self.canonicalize_expr_calls_inner(t, subst, &locals))),
            span: blk.span,
        }
    }

    pub fn encode_expr(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
    ) -> Result<String, String> {
        self.encode_expr_with_default_fp(expr, subst, None)
    }

    pub fn encode_expr_with_default_fp(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        default_fp: Option<SmtSort>,
    ) -> Result<String, String> {
        let canon_expr = self.canonicalize_expr_calls_with_subst(expr, subst);
        let expr = &canon_expr;
        if let Some(missing) = self.find_undefined_callee(expr) {
            return Err(format!(
                "expression references function `{}` which has no SMT definition",
                missing
            ));
        }
        let fvars = self.float_var_sorts();
        let ffns = self.float_fn_sorts();
        let fparams = self.fn_param_sorts();
        let eff_default = default_fp.or_else(|| {
            if self.vars.values().any(|s| *s == SmtSort::Real)
                && !self.vars.values().any(|s| s.is_fp())
            {
                None
            } else {
                Some(SmtSort::Float64)
            }
        });
        let eff_subst_owned;
        let eff_subst = if !subst.contains_key("self")
            && self.vars.keys().any(|k| k.starts_with("self."))
        {
            let mut s = subst.clone();
            s.insert("self".into(), "self".into());
            eff_subst_owned = s;
            &eff_subst_owned
        } else {
            subst
        };
        encode_expr_with_float_env_and_aliases(
            expr,
            eff_subst,
            &fvars,
            &ffns,
            &fparams,
            &self.type_aliases,
            eff_default,
        )
    }

    pub fn encode_block(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
    ) -> Result<String, String> {
        self.encode_block_with_default_fp(blk, subst, None)
    }

    pub fn encode_block_with_default_fp(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
        default_fp: Option<SmtSort>,
    ) -> Result<String, String> {
        let canon_blk = self.canonicalize_block_calls_with_subst(blk, subst);
        let blk = &canon_blk;
        if let Some(missing) = self.find_undefined_callee_block(blk) {
            return Err(format!(
                "block references function `{}` which has no SMT definition",
                missing
            ));
        }
        let fvars = self.float_var_sorts();
        let ffns = self.float_fn_sorts();
        let fparams = self.fn_param_sorts();
        let eff_default = default_fp.or_else(|| {
            if self.vars.values().any(|s| *s == SmtSort::Real)
                && !self.vars.values().any(|s| s.is_fp())
            {
                None
            } else {
                Some(SmtSort::Float64)
            }
        });
        let eff_subst_owned;
        let eff_subst = if !subst.contains_key("self")
            && self.vars.keys().any(|k| k.starts_with("self."))
        {
            let mut s = subst.clone();
            s.insert("self".into(), "self".into());
            eff_subst_owned = s;
            &eff_subst_owned
        } else {
            subst
        };
        encode_block_with_float_env_and_aliases(
            blk,
            eff_subst,
            &fvars,
            &ffns,
            &fparams,
            &self.type_aliases,
            eff_default,
        )
    }

    /// Adds a structural assignment binding `(= <lhs> <rhs>)` — ALWAYS safe for IEEE-754 `NaN`/`-0.0`!
    pub fn add_binding_eq(
        &mut self,
        lhs: &str,
        rhs: &Expr,
        subst: &BTreeMap<String, String>,
    ) -> Result<(), String> {
        if !self.is_expr_declared(rhs, subst) {
            return Err("binding references non-SMT variable".into());
        }
        let lhs_sort = self.vars.get(lhs).copied();
        let default_fp = lhs_sort
            .filter(|s| s.is_float_like())
            .or(Some(SmtSort::Float64));
        let rhs_s = self.encode_expr_with_default_fp(rhs, subst, default_fp)?;
        let fvars = self.float_var_sorts();
        let ffns = self.float_fn_sorts();
        let eff_subst_owned;
        let eff_subst = if !subst.contains_key("self")
            && self.vars.keys().any(|k| k.starts_with("self."))
        {
            let mut s = subst.clone();
            s.insert("self".into(), "self".into());
            eff_subst_owned = s;
            &eff_subst_owned
        } else {
            subst
        };
        let rhs_sort =
            expr_float_sort_with_aliases(rhs, eff_subst, &fvars, &ffns, &self.type_aliases, default_fp);
        let rhs_coerced = match lhs_sort {
            Some(target) if target.is_float_like() => coerce_to_float_sort(rhs_s, rhs_sort, target),
            _ => rhs_s,
        };
        self.premises
            .push(format!("(= {} {})", smt_ident(lhs), rhs_coerced));
        Ok(())
    }

    pub fn is_expr_declared(&self, expr: &Expr, subst: &BTreeMap<String, String>) -> bool {
        let mut bound = BTreeSet::new();
        self.expr_vars_declared(expr, subst, &mut bound)
    }

    pub fn is_block_declared(&self, blk: &Block, subst: &BTreeMap<String, String>) -> bool {
        let mut bound = BTreeSet::new();
        self.block_vars_declared(blk, subst, &mut bound)
    }

    pub(super) fn block_vars_declared(
        &self,
        blk: &Block,
        subst: &BTreeMap<String, String>,
        bound: &mut BTreeSet<String>,
    ) -> bool {
        let mut newly_bound = Vec::new();
        let mut ok = true;
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, value, .. } => {
                    if !self.expr_vars_declared(value, subst, bound) {
                        ok = false;
                        break;
                    }
                    if bound.insert(name.clone()) {
                        newly_bound.push(name.clone());
                    }
                }
                Stmt::Return { value: Some(e), .. } => {
                    if !self.expr_vars_declared(e, subst, bound) {
                        ok = false;
                    }
                    break;
                }
                Stmt::Expr { expr, .. } => {
                    if !self.expr_vars_declared(expr, subst, bound) {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if let Some(tail) = &blk.tail {
                ok = self.expr_vars_declared(tail, subst, bound);
            }
        }
        for name in newly_bound {
            bound.remove(&name);
        }
        ok
    }

    pub fn add_premise_expr(&mut self, expr: &Expr, subst: &BTreeMap<String, String>) -> Result<(), String> {
        if self.is_expr_declared(expr, subst) {
            if let Ok(s) = self.encode_expr(expr, subst) {
                self.premises.push(s);
                return Ok(());
            }
        }
        // Sound conjunction & De Morgan fallback when part of a compound premise is non-SMT:
        //   - `A && B`    <=>  (assert A) and (assert B)
        //   - `!(A || B)` <=>  (assert !A) and (assert !B)
        //   - `!!A`       <=>  (assert A)
        // Preserves every SMT-encodable conjunct (e.g., `if map.get(k) != 0 || x >= MAX { return }`).
        match &expr.kind {
            ExprKind::Binary {
                op: BinOp::And,
                left,
                right,
            } => {
                let r1 = self.add_premise_expr(left, subst);
                let r2 = self.add_premise_expr(right, subst);
                match (r1, r2) {
                    (Ok(()), _) | (_, Ok(())) => Ok(()),
                    (Err(e), Err(_)) => Err(e),
                }
            }
            ExprKind::Unary {
                op: UnOp::Not,
                expr: inner,
            } => match &inner.kind {
                ExprKind::Binary {
                    op: BinOp::Or,
                    left,
                    right,
                } => {
                    let nl = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: left.clone(),
                        },
                        span: left.span,
                    };
                    let nr = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: right.clone(),
                        },
                        span: right.span,
                    };
                    let r1 = self.add_premise_expr(&nl, subst);
                    let r2 = self.add_premise_expr(&nr, subst);
                    match (r1, r2) {
                        (Ok(()), _) | (_, Ok(())) => Ok(()),
                        (Err(e), Err(_)) => Err(e),
                    }
                }
                ExprKind::Unary {
                    op: UnOp::Not,
                    expr: double_inner,
                } => self.add_premise_expr(double_inner, subst),
                _ => Err("premise references non-SMT variable".into()),
            },
            _ => Err("premise references non-SMT variable".into()),
        }
    }

    pub(super) fn expr_vars_declared(
        &self,
        expr: &Expr,
        subst: &BTreeMap<String, String>,
        bound: &mut BTreeSet<String>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) => true,
            ExprKind::Ident(s) => {
                if s == "None"
                    || bound.contains(s)
                    || s.starts_with("__len__")
                    || s.starts_with("__arr__")
                    || s.starts_with("__set__")
                    || s.starts_with("old__")
                {
                    return true;
                }
                if let Some(rep) = subst.get(s) {
                    return rep.starts_with('(')
                        || bound.contains(rep)
                        || rep.starts_with("__len__")
                        || rep.starts_with("__arr__")
                        || self.vars.contains_key(rep);
                }
                self.vars.contains_key(s)
            }
            ExprKind::Old(inner) => match &inner.kind {
                ExprKind::Ident(s) => self.vars.contains_key(&format!("old__{}", s)),
                ExprKind::Field { target, field } => {
                    matches!(&target.kind, ExprKind::Ident(b) if self.vars.contains_key(&format!("old__{}__{}", b, field)))
                }
                _ => false,
            },
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(base) = &target.kind {
                    let full = format!("{}.{}", base, field);
                    if subst.contains_key(&full) || self.vars.contains_key(&full) {
                        return true;
                    }
                    if base == "self" {
                        if let Some(prefix) = subst.get("self") {
                            return self.vars.contains_key(&format!("{}.{}", prefix, field));
                        }
                        return self.vars.contains_key(field);
                    }
                    if let Some(prefix) = subst.get(base) {
                        if !prefix.starts_with('(') {
                            let resolved = format!("{}.{}", prefix, field);
                            return subst.contains_key(&resolved)
                                || self.vars.contains_key(&resolved);
                        }
                    }
                    return false;
                }
                if let Some((full, is_raw)) = resolve_smt_field_path(
                    &Expr {
                        kind: ExprKind::Field {
                            target: target.clone(),
                            field: field.clone(),
                        },
                        span: expr.span,
                    },
                    subst,
                ) {
                    if is_raw || subst.contains_key(&full) || self.vars.contains_key(&full) {
                        return true;
                    }
                }
                false
            }
            ExprKind::Index { target, index } => {
                let target_ok = matches!(&target.kind, ExprKind::Ident(_))
                    || matches!(&target.kind, ExprKind::Field { target: obj, .. } if matches!(&obj.kind, ExprKind::Ident(_)));
                target_ok && self.expr_vars_declared(index, subst, bound)
            }
            ExprKind::Unary { expr: inner, .. } | ExprKind::Cast { expr: inner, .. } => {
                self.expr_vars_declared(inner, subst, bound)
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr_vars_declared(left, subst, bound)
                    && self.expr_vars_declared(right, subst, bound)
            }
            ExprKind::Quantifier { var, lo, hi, body, .. } => {
                if !self.expr_vars_declared(lo, subst, bound)
                    || !self.expr_vars_declared(hi, subst, bound)
                {
                    return false;
                }
                let newly_inserted = bound.insert(var.clone());
                let ok = self.expr_vars_declared(body, subst, bound);
                if newly_inserted {
                    bound.remove(var);
                }
                ok
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    if fname == "len"
                        && args.len() == 1
                        && matches!(
                            &args[0].value.kind,
                            ExprKind::Ident(_)
                                | ExprKind::List(_)
                                | ExprKind::Str(_)
                                | ExprKind::Field { .. }
                        )
                    {
                        return true;
                    }
                    if matches!(
                        fname.as_str(),
                        "is_finite"
                            | "__smt_bind_eq"
                            | "__smt_const_array"
                            | "__smt_store"
                            | "__smt_list_get"
                            | "Some"
                            | "Ok"
                            | "Err"
                            | "set_contains"
                            | "set_insert"
                            | "set_remove"
                            | "map_get"
                            | "map_contains"
                    ) || self.pure_fns.contains_key(fname)
                        || self.pure_fn_overloads.contains_key(fname)
                    {
                        return args
                            .iter()
                            .all(|a| self.expr_vars_declared(&a.value, subst, bound));
                    }
                }
                false
            }
            ExprKind::If { cond, then_block, else_branch } => {
                self.expr_vars_declared(cond, subst, bound)
                    && self.block_vars_declared(then_block, subst, bound)
                    && else_branch.as_deref().is_none_or(|e| self.expr_vars_declared(e, subst, bound))
            }
            ExprKind::Block(blk) => self.block_vars_declared(blk, subst, bound),
            _ => false,
        }
    }

    pub fn set_goal_expr(&mut self, expr: &Expr, subst: &BTreeMap<String, String>) -> Result<(), String> {
        let canon = self.canonicalize_expr_calls_with_subst(expr, subst);
        if let Some(missing) = self.find_undefined_callee(&canon) {
            return Err(format!(
                "goal references function `{}` which has no SMT definition",
                missing
            ));
        }
        self.goal = self.encode_expr(&canon, subst)?;
        Ok(())
    }

    pub fn render_smtlib(&self) -> Result<String, String> {
        let mut out = String::new();
        out.push_str("(set-logic ALL)\n");
        let goal_uses_fp = self.uses_ieee_fp()
            && Self::smt_expr_uses_fp(&self.goal, &self.collect_fp_symbols());
        let eff_rlimit = if goal_uses_fp {
            self.rlimit.max(5_000_000)
        } else {
            self.rlimit
        };
        out.push_str(&format!("(set-option :rlimit {})\n", eff_rlimit));
        out.push_str("(set-option :smt.random_seed 42)\n");

        // Topologically emit ONLY pure functions referenced by premises or goal;
        // recursive pure functions get sound bounded fuel unrolling (k=4).
        let query_tokens = self.collect_query_tokens();
        let ref_pure_fns = self.referenced_pure_fns_from_tokens(&query_tokens);
        if !ref_pure_fns.is_empty() {
            let subset: BTreeMap<String, FnDecl> = ref_pure_fns
                .iter()
                .filter_map(|n| self.pure_fns.get(n).map(|f| (n.clone(), f.clone())))
                .collect();
            let ordered = order_pure_fns(&subset);
            let float_fns = self.float_fn_sorts();
            let fn_param_sorts = self.fn_param_sorts();
            let mut emitted = BTreeSet::new();
            for f in ordered {
                let mut deps = Vec::new();
                collect_calls_in_block(&f.body, &mut deps);
                let is_rec = deps.iter().any(|d| d == &f.name);
                let other_deps_ready = deps.iter().all(|d| d == &f.name || emitted.contains(d));
                if !other_deps_ready {
                    continue;
                }
                if !is_rec {
                    if let Ok(def) = encode_pure_fn_with_aliases(
                        &f,
                        &float_fns,
                        &fn_param_sorts,
                        &self.type_aliases,
                    ) {
                        out.push_str(&def);
                        out.push('\n');
                        emitted.insert(f.name.clone());
                    }
                } else if let Ok(defs) = encode_recursive_pure_fn_with_aliases(
                    &f,
                    4,
                    &float_fns,
                    &fn_param_sorts,
                    &self.type_aliases,
                ) {
                    out.push_str(&defs);
                    out.push('\n');
                    emitted.insert(f.name.clone());
                }
            }
        }

        // Auto-declare non-negative `__len__*`, `(Array Int Int)` `__arr__*`, `(Array Int Bool)` `__set__*`,
        // and algebraic datatypes (`TautOptionInt`, `TautResultInt`) when referenced in premises or goal.
        let mut auto_len_vars = BTreeSet::new();
        let mut auto_arr_vars = BTreeSet::new();
        let mut auto_set_vars = BTreeSet::new();
        let mut uses_opt_adt = self.vars.values().any(|s| *s == SmtSort::OptionInt);
        let mut uses_res_adt = self.vars.values().any(|s| *s == SmtSort::ResultInt);
        for s in self.premises.iter().chain(std::iter::once(&self.goal)) {
            collect_prefixed_symbols(s, "__len__", &mut auto_len_vars);
            collect_prefixed_symbols(s, "__arr__", &mut auto_arr_vars);
            collect_prefixed_symbols(s, "__set__", &mut auto_set_vars);
            if s.contains("TN_Some") || s.contains("TN_None") || s.contains("TautOptionInt") {
                uses_opt_adt = true;
            }
            if s.contains("TN_Ok") || s.contains("TN_Err") || s.contains("TautResultInt") {
                uses_res_adt = true;
            }
        }
        if uses_opt_adt {
            out.push_str(
                "(declare-datatypes ((TautOptionInt 0)) (((TN_None) (TN_Some (tn_some_val Int)))))\n",
            );
        }
        if uses_res_adt {
            out.push_str(
                "(declare-datatypes ((TautResultInt 0)) (((TN_Ok (tn_ok_val Int)) (TN_Err (tn_err_val Int)))))\n",
            );
        }
        let mut all_vars = self.vars.clone();
        for lv in &auto_len_vars {
            all_vars.entry(lv.clone()).or_insert(SmtSort::Int);
        }
        for av in &auto_arr_vars {
            all_vars.entry(av.clone()).or_insert(SmtSort::IntArray);
        }
        for sv in &auto_set_vars {
            all_vars.entry(sv.clone()).or_insert(SmtSort::IntSet);
        }

        let mut emitted_consts: BTreeSet<String> = BTreeSet::new();
        for (name, sort) in &all_vars {
            let sym = smt_ident(name);
            if sort.is_fp() && !query_tokens.contains(&sym) {
                continue;
            }
            if emitted_consts.insert(sym.clone()) {
                out.push_str(&format!("(declare-const {} {})\n", sym, sort.as_str()));
            }
        }
        for lv in &auto_len_vars {
            out.push_str(&format!("(assert (>= {} 0))\n", smt_ident(lv)));
        }
        for p in &self.premises {
            out.push_str(&format!("(assert {})\n", p));
        }
        out.push_str(&format!("(assert (not {}))\n", self.goal));
        out.push_str("(check-sat)\n");
        Ok(out)
    }

    pub(super) fn is_coi_symbol(tok: &str) -> bool {
        if tok.is_empty()
            || tok
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
        {
            return false;
        }
        !matches!(
            tok,
            "and"
                | "or"
                | "not"
                | "xor"
                | "=>"
                | "="
                | "<"
                | "<="
                | ">"
                | ">="
                | "+"
                | "-"
                | "*"
                | "/"
                | "div"
                | "mod"
                | "abs"
                | "ite"
                | "let"
                | "forall"
                | "exists"
                | "true"
                | "false"
                | "Int"
                | "Bool"
                | "Real"
                | "Array"
                | "Float64"
                | "Float32"
                | "RoundingMode"
                | "RNE"
                | "RNA"
                | "RTP"
                | "RTN"
                | "RTZ"
                | "select"
                | "store"
                | "const"
                | "as"
                | "_"
                | "to_real"
                | "to_int"
                | "to_fp"
                | "fp"
                | "fp.add"
                | "fp.sub"
                | "fp.mul"
                | "fp.div"
                | "fp.neg"
                | "fp.abs"
                | "fp.sqrt"
                | "fp.lt"
                | "fp.leq"
                | "fp.gt"
                | "fp.geq"
                | "fp.eq"
                | "fp.isNaN"
                | "fp.isInfinite"
                | "fp.isNormal"
                | "fp.isSubnormal"
                | "fp.isZero"
                | "fp.isPositive"
                | "fp.isNegative"
                | "distinct"
                | "TautSome"
                | "TautNone"
                | "TautOk"
                | "TautErr"
                | "taut_some_val"
                | "taut_ok_val"
                | "taut_err_val"
        )
    }

    pub(super) fn collect_fp_symbols(&self) -> BTreeSet<String> {
        let mut fp_syms = BTreeSet::new();
        for (name, sort) in &self.vars {
            if sort.is_fp() {
                fp_syms.insert(smt_ident(name));
            }
        }
        for (name, sort) in self.float_fn_sorts().iter() {
            if sort.is_fp() {
                fp_syms.insert(smt_ident(name));
            }
        }
        fp_syms
    }

    pub(super) fn smt_expr_uses_fp(s: &str, fp_syms: &BTreeSet<String>) -> bool {
        if s.contains("(fp ") || s.contains("fp.") || s.contains("to_fp") || s.contains("abs_f") {
            return true;
        }
        if fp_syms.is_empty() {
            return false;
        }
        let mut toks = BTreeSet::new();
        collect_smt_tokens(s, &mut toks);
        toks.iter().any(|t| fp_syms.contains(t))
    }

    /// Computes the transitive Cone-of-Influence (COI) subset of `self.premises` reachable from
    /// `self.goal` via shared SMT symbols. When `drop_fp` is true, IEEE-754 floating-point
    /// premises are excluded so pure-integer/boolean goals discharge in `QF_LIA`/`QF_NIA` instead
    /// of `(set-logic ALL)` with FP bit-blasting.
    ///
    /// Soundness: every returned premise is an exact member of `self.premises` (`Γ' ⊆ Γ`), so by
    /// monotonicity of classical logic `UNSAT(Γ' ∧ ¬φ) ⟹ UNSAT(Γ ∧ ¬φ)`. If the sliced query
    /// does not return `Proved`, `solve()` falls back to the full `self.premises`.
    pub(super) fn cone_of_influence_premises(
        &self,
        drop_fp: bool,
        fp_syms: &BTreeSet<String>,
    ) -> Vec<String> {
        let mut relevant = BTreeSet::new();
        let mut goal_toks = BTreeSet::new();
        collect_smt_tokens(&self.goal, &mut goal_toks);
        for t in goal_toks {
            if Self::is_coi_symbol(&t) {
                relevant.insert(t);
            }
        }
        if relevant.is_empty() {
            return Vec::new();
        }
        let mut cand_toks: Vec<Option<Vec<String>>> = Vec::with_capacity(self.premises.len());
        for p in &self.premises {
            if drop_fp && Self::smt_expr_uses_fp(p, fp_syms) {
                cand_toks.push(None);
                continue;
            }
            let mut toks = BTreeSet::new();
            collect_smt_tokens(p, &mut toks);
            let syms: Vec<String> = toks.into_iter().filter(|t| Self::is_coi_symbol(t)).collect();
            cand_toks.push(Some(syms));
        }
        let mut included = vec![false; self.premises.len()];
        loop {
            let mut changed = false;
            for (i, syms_opt) in cand_toks.iter().enumerate() {
                if included[i] {
                    continue;
                }
                let Some(syms) = syms_opt else { continue };
                if syms.iter().any(|t| relevant.contains(t)) {
                    included[i] = true;
                    for t in syms {
                        relevant.insert(t.clone());
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.premises
            .iter()
            .enumerate()
            .filter_map(|(i, p)| if included[i] { Some(p.clone()) } else { None })
            .collect()
    }

    /// Execute Z3 with Sound Monotonicity Cone-of-Influence fast path, Canonical SHA-256 VC
    /// caching (memory + `.taut-cache/vc_cache_v1.json`), and strict Fail-Closed semantics.
    pub fn solve(&self) -> SmtOutcome {
        // Sound Monotonicity COI + Non-FP Fast Path:
        // If `Γ' ⊆ Γ` already proves `φ` (`UNSAT(Γ' ∧ ¬φ)`), then `Γ ⊢ φ` holds mathematically!
        // Prevents unrelated IEEE-754 float premises or distant loop assertions from forcing
        // `(set-logic ALL)` + `rlimit 5_000_000` FP bit-blasting on pure integer VCs.
        if self.premises.len() > 2 {
            let uses_fp = self.uses_ieee_fp();
            let fp_syms = if uses_fp {
                self.collect_fp_symbols()
            } else {
                BTreeSet::new()
            };
            let goal_uses_fp = uses_fp && Self::smt_expr_uses_fp(&self.goal, &fp_syms);
            let drop_fp = uses_fp && !goal_uses_fp;
            if drop_fp || self.premises.len() >= 8 || (self.speculative && self.premises.len() >= 3) {
                let coi = self.cone_of_influence_premises(drop_fp, &fp_syms);
                if coi.len() < self.premises.len() {
                    let mut fast_q = self.clone();
                    fast_q.premises = coi;
                    let fast_out = fast_q.solve_rendered();
                    if fast_out == SmtOutcome::Proved {
                        return SmtOutcome::Proved;
                    }
                    // For optimization-only speculative queries (e.g. bounds-check elision),
                    // if the complete transitive COI already hit Unknown or Counterexample
                    // (without dropping FP premises), adding unrelated premises will not help
                    // except on dead-code contradictions; skip redundant full-premise Z3 retry.
                    if self.speculative && !drop_fp {
                        return fast_out;
                    }
                }
            }
        }
        self.solve_rendered()
    }

    pub(super) fn solve_rendered(&self) -> SmtOutcome {
        let script = match self.render_smtlib() {
            Ok(s) => s,
            Err(e) => return SmtOutcome::Unknown(format!("SMT encoding unsupported: {}", e)),
        };

        let mut hasher = Sha256::new();
        hasher.update(script.as_bytes());
        let hash = format!("{:x}", hasher.finalize());

        if let Some(hit) = cache().lock().unwrap().get(&hash).cloned() {
            if hit == SmtOutcome::Proved {
                maybe_record_proved_cert(&hash, &script);
            }
            return hit;
        }

        let mut outcome = run_z3(&script, &self.vars);
        // Older Z3 versions can exhaust their nonlinear budget on products of
        // provably equal tensor dimensions. Use the same tactic as MIR.
        // For speculative bounds-elision with a linear goal, skip nonlinear tactic retry on
        // unrelated nonlinear premises (e.g. fee/hash multiplications).
        if matches!(outcome, SmtOutcome::Unknown(_))
            && script.contains("(* ")
            && (!self.speculative || self.goal.contains("(* "))
            && let Some(retry) = simplified_z3_check(&script)
        {
            outcome = run_z3(&retry, &self.vars);
        }
        if outcome == SmtOutcome::Proved {
            maybe_record_proved_cert(&hash, &script);
        }
        // Cache definite answers (Proved / Counterexample) AND deterministic Z3 solver-limit
        // unknowns (`z3 returned \`unknown\` (Fail-Closed)` for a fixed `:rlimit` & `:smt.random_seed`),
        // while NEVER caching transient/environment errors (missing `z3`, spawn failure, EOF, syntax error)!
        let is_deterministic_unknown = matches!(
            &outcome,
            SmtOutcome::Unknown(msg) if msg == "z3 returned `unknown` (Fail-Closed)"
        );
        if matches!(outcome, SmtOutcome::Proved | SmtOutcome::Counterexample(_))
            || is_deterministic_unknown
        {
            insert_vc_cache(hash, outcome.clone());
        }
        outcome
    }
}

