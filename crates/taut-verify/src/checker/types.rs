use super::*;

impl CheckerCtx {
    pub(super) fn types_compatible(&self, expected: &TypeExpr, actual: &TypeExpr) -> bool {
        let exp = self.resolve_base_type(expected);
        let act = self.resolve_base_type(actual);
        match (&exp, &act) {
            (TypeExpr::Named { name: en, .. }, _) if en == "Any" => true,
            (_, TypeExpr::Named { name: an, .. }) if an == "Any" => true,
            (TypeExpr::Named { name: en, .. }, _) if en == "AnyInt" => self.is_int_ty(&act),
            (TypeExpr::Dyn { interface: ei, .. }, TypeExpr::Dyn { interface: ai, .. }) => ei == ai,
            (TypeExpr::Dyn { interface: ei, .. }, _) => self.type_implements(actual, ei),
            (
                TypeExpr::Array { elem: ee, len: el, .. },
                TypeExpr::Array { elem: ae, len: al, .. },
            ) => el == al && self.types_compatible(ee, ae),
            (
                TypeExpr::Named { name: en, args: ea, .. },
                TypeExpr::Named { name: an, args: aa, .. },
            ) => {
                if self.cur_type_params.contains(en) || self.cur_type_params.contains(an) {
                    return true;
                }
                if let (Some(ek), Some(ak)) = (self.scalar_kind_of_name(en), self.scalar_kind_of_name(an)) {
                    return ek == ak;
                }
                if let (Some(es), Some(as_)) = (SimdKind::from_type_expr(&exp), SimdKind::from_type_expr(&act)) {
                    return es == as_;
                }
                // C pointer interop: `MutPtr[T]` coerces to `Ptr[T]`; `CStr` <-> `Ptr[UInt8]`; `CVoid` ptr wildcard
                if en == "CStr" && (an == "Ptr" || an == "MutPtr") {
                    return true;
                }
                if (en == "Ptr" || en == "MutPtr") && an == "CStr" {
                    return true;
                }
                if en == "Ptr" && an == "MutPtr" {
                    if ea.is_empty() || aa.is_empty() {
                        return true;
                    }
                    if ea[0].display_name() == "CVoid" || aa[0].display_name() == "CVoid" {
                        return true;
                    }
                    return self.types_compatible(&ea[0], &aa[0]);
                }
                if (en == "Ptr" || en == "MutPtr") && en == an {
                    if ea.is_empty() || aa.is_empty() {
                        return true;
                    }
                    if ea[0].display_name() == "CVoid" || aa[0].display_name() == "CVoid" {
                        return true;
                    }
                    return self.types_compatible(&ea[0], &aa[0]);
                }
                if en != an {
                    return false;
                }
                if ea.is_empty() || aa.is_empty() {
                    return true;
                }
                if ea.len() != aa.len() {
                    return false;
                }
                ea.iter()
                    .zip(aa.iter())
                    .all(|(x, y)| self.types_compatible(x, y))
            }
            (TypeExpr::Tuple(es, _), TypeExpr::Tuple(as_, _)) => {
                es.len() == as_.len()
                    && es
                        .iter()
                        .zip(as_.iter())
                        .all(|(x, y)| self.types_compatible(x, y))
            }
            (
                TypeExpr::Fn { params: ep, ret: er, .. },
                TypeExpr::Fn { params: ap, ret: ar, .. },
            ) => {
                ep.len() == ap.len()
                    && ep
                        .iter()
                        .zip(ap.iter())
                        .all(|(x, y)| self.types_compatible(x, y))
                    && match (er, ar) {
                        (None, _) => true,
                        (Some(e), Some(a)) => self.types_compatible(e, a),
                        (Some(e), None) => e.display_name() == "Any",
                    }
            }
            _ => false,
        }
    }

    pub(super) fn infer_expr_type(
        &self,
        expr: &Expr,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        self.infer_expr_type_expected(expr, None, var_types)
    }

    pub(super) fn infer_expr_type_expected(
        &self,
        expr: &Expr,
        expected: Option<&TypeExpr>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => {
                if let Some(exp) = expected {
                    if self.scalar_kind_of_ty(exp).is_some_and(|k| k.is_int()) {
                        return exp.clone();
                    }
                }
                named_ty("Int")
            }
            ExprKind::Float(_) => {
                if let Some(exp) = expected {
                    if self.scalar_kind_of_ty(exp).is_some_and(|k| k.is_float()) {
                        return exp.clone();
                    }
                }
                named_ty("Float")
            }
            ExprKind::Bool(_) | ExprKind::Quantifier { .. } => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return generic_ty("Option", vec![named_ty("Any")]);
                }
                if let Some(ty) = var_types.get(s) {
                    return ty.clone();
                }
                if let Some((c, _, _)) = self.consts.get(s) {
                    return c.ty.clone();
                }
                if let Some(vi) = self.enum_variants.get(s) {
                    if let Some(ed) = self.enums.get(&vi.enum_name) {
                        if !ed.type_params.is_empty() {
                            return generic_ty(
                                &vi.enum_name,
                                vec![named_ty("Any"); ed.type_params.len()],
                            );
                        }
                    }
                    return named_ty(&vi.enum_name);
                }
                named_ty("Any")
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(rec) = self.records.get(name) {
                    if !rec.type_params.is_empty() {
                        let mut subst = BTreeMap::new();
                        if let Some(exp) = expected {
                            if let TypeExpr::Named { name: en, args: ea, .. } = self.resolve_base_type(exp) {
                                if en == *name {
                                    let (eb, _) = resolve_type_args(
                                        &rec.type_params,
                                        &rec.type_param_defaults,
                                        None,
                                        &ea,
                                    );
                                    for (k, v) in eb {
                                        if v.display_name() != "Any" {
                                            subst.insert(k, v);
                                        }
                                    }
                                }
                            }
                        }
                        for (fname, fval) in fields {
                            if let Some(fd) = rec.fields.iter().find(|f| f.name == *fname) {
                                let aty = self.infer_expr_type(fval, var_types);
                                self.unify_type_pattern(&fd.ty, &aty, &rec.type_params, &mut subst);
                            }
                        }
                        let targs: Vec<TypeExpr> = rec
                            .type_params
                            .iter()
                            .map(|tp| {
                                subst
                                    .get(tp)
                                    .cloned()
                                    .or_else(|| rec.type_param_defaults.get(tp).cloned())
                                    .unwrap_or_else(|| named_ty("Any"))
                            })
                            .collect();
                        return generic_ty(name, targs);
                    }
                }
                named_ty(name)
            }
            ExprKind::List(elems) => {
                if let Some(TypeExpr::Array { elem, len, .. }) =
                    expected.map(|t| self.resolve_base_type(t))
                {
                    if elems.len() == len {
                        return TypeExpr::Array {
                            elem,
                            len,
                            span: expr.span,
                        };
                    }
                }
                if let Some(first) = elems.first() {
                    generic_ty("List", vec![self.infer_expr_type(first, var_types)])
                } else {
                    generic_ty("List", vec![named_ty("Any")])
                }
            }
            ExprKind::ArrayRepeat { value, len } => {
                let exp_elem = match expected.map(|t| self.resolve_base_type(t)) {
                    Some(TypeExpr::Array { elem, .. }) => Some(*elem),
                    _ => None,
                };
                let ety = self.infer_expr_type_expected(value, exp_elem.as_ref(), var_types);
                TypeExpr::Array {
                    elem: Box::new(ety),
                    len: *len,
                    span: expr.span,
                }
            }
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::TryCast { ty, .. } => generic_ty("Result", vec![ty.clone(), named_ty("Text")]),
            ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                if let Some(t) = &b.tail {
                    self.infer_expr_type_expected(t, expected, var_types)
                } else {
                    named_ty("Any")
                }
            }
            ExprKind::ComptimeIf { then_block, else_branch, .. } => {
                if let Some(exp) = expected {
                    return exp.clone();
                }
                if let Some(t) = &then_block.tail {
                    let tt = self.infer_expr_type_expected(t, expected, var_types);
                    if tt.display_name() != "Any" {
                        return tt;
                    }
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_expected(eb, expected, var_types);
                }
                named_ty("Any")
            }
            ExprKind::ComptimeFor { .. } | ExprKind::MacroCall { .. } => {
                expected.cloned().unwrap_or_else(|| named_ty("Any"))
            }
            ExprKind::Tuple(elems) => TypeExpr::Tuple(
                elems.iter().map(|e| self.infer_expr_type(e, var_types)).collect(),
                expr.span,
            ),
            ExprKind::TupleIndex { target, index } => {
                let t = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                if let TypeExpr::Tuple(elems, _) = t {
                    if let Some(et) = elems.get(*index) {
                        return et.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Range { .. } => generic_ty("Range", vec![named_ty("Int")]),
            ExprKind::Try(inner) => {
                let inner_ty = self.resolve_base_type(&self.infer_expr_type(inner, var_types));
                if let TypeExpr::Named { name, args, .. } = inner_ty {
                    if (name == "Result" || name == "Option") && !args.is_empty() {
                        return args[0].clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Lambda { params, ret_ty, body } => {
                let (exp_params, exp_ret): (Vec<TypeExpr>, Option<TypeExpr>) = match expected
                    .map(|t| self.resolve_base_type(t))
                {
                    Some(TypeExpr::Fn { params: ep, ret: er, .. }) => {
                        (ep, er.map(|r| *r))
                    }
                    _ => (Vec::new(), None),
                };
                let mut lam_vars = var_types.clone();
                let mut resolved_params = Vec::with_capacity(params.len());
                for (i, p) in params.iter().enumerate() {
                    let pty = p
                        .ty
                        .clone()
                        .or_else(|| exp_params.get(i).cloned())
                        .unwrap_or_else(|| named_ty("Any"));
                    if p.name != "_" {
                        lam_vars.insert(p.name.clone(), pty.clone());
                    }
                    resolved_params.push(pty);
                }
                let inferred_ret = if let Some(rt) = ret_ty {
                    Some(Box::new(rt.clone()))
                } else if matches!(&body.kind, ExprKind::Block(b) if b.tail.is_none()) {
                    None
                } else {
                    Some(Box::new(self.infer_expr_type_expected(
                        body,
                        exp_ret.as_ref(),
                        &lam_vars,
                    )))
                };
                TypeExpr::Fn {
                    params: resolved_params,
                    ret: inferred_ret,
                    span: expr.span,
                }
            }
            ExprKind::Unary { op, expr: inner } => match op {
                UnOp::Neg | UnOp::BitNot => {
                    let it = self.infer_expr_type_expected(inner, expected, var_types);
                    if matches!(op, UnOp::Neg) {
                        if let Some(m) = self.resolve_op_method(&it, "neg") {
                            return m.ret_ty.unwrap_or(it);
                        }
                    }
                    if self.scalar_kind_of_ty(&it).is_some() {
                        it
                    } else if matches!(op, UnOp::Neg) && self.is_float_ty(&it) {
                        named_ty("Float")
                    } else {
                        named_ty("Int")
                    }
                }
                UnOp::Not => named_ty("Bool"),
            },
            ExprKind::Binary { op, left, right } => match op {
                BinOp::Concat => named_ty("Text"),
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::MatMul
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr => {
                    let lt = self.infer_expr_type_expected(left, expected, var_types);
                    let lbase = self.resolve_base_type(&lt);
                    if let Some(sk) = SimdKind::from_type_expr(&lbase) {
                        if sk.binop_builtin(*op).is_some() {
                            return named_ty(sk.canonical_name());
                        }
                    }
                    let op_method = match op {
                        BinOp::Add => Some("add"),
                        BinOp::Sub => Some("sub"),
                        BinOp::Mul => Some("mul"),
                        BinOp::Div => Some("div"),
                        BinOp::MatMul => Some("matmul"),
                        _ => None,
                    };
                    if let Some(mname) = op_method {
                        if let Some(m) = self.resolve_op_method(&lt, mname) {
                            return m.ret_ty.unwrap_or(lt);
                        }
                    }
                    if matches!(op, BinOp::MatMul) {
                        return named_ty("Any");
                    }
                    let rt = self.infer_expr_type_expected(right, Some(&lt), var_types);
                    if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_))
                        && self.scalar_kind_of_ty(&rt).is_some()
                    {
                        rt
                    } else if self.scalar_kind_of_ty(&lt).is_some() {
                        lt
                    } else if self.scalar_kind_of_ty(&rt).is_some() {
                        rt
                    } else {
                        named_ty("Int")
                    }
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or | BinOp::Implies => named_ty("Bool"),
            },
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some(vi) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                        if let Some(ed) = self.enums.get(&vi.enum_name) {
                            if !ed.type_params.is_empty() {
                                return generic_ty(
                                    &vi.enum_name,
                                    vec![named_ty("Any"); ed.type_params.len()],
                                );
                            }
                        }
                        return named_ty(&vi.enum_name);
                    }
                }
                let t = self.resolve_base_type(&self.infer_expr_type(target, var_types));
                if let TypeExpr::Named { name: rname, args: rargs, .. } = t {
                    if let Some(rec) = self.records.get(&rname) {
                        if let Some(f) = rec.fields.iter().find(|f| f.name == *field) {
                            if !rec.type_params.is_empty() && !rargs.is_empty() {
                                let mut fsubst = BTreeMap::new();
                                for (tp, ra) in rec.type_params.iter().zip(rargs.iter()) {
                                    fsubst.insert(tp.clone(), ra.clone());
                                }
                                return subst_type_expr(&f.ty, &fsubst);
                            }
                            return f.ty.clone();
                        }
                    }
                    if let Some(bf) = self.bitfields.get(&rname) {
                        if bf.fields.iter().any(|f| f.name == *field) {
                            return bf.backing_ty.clone();
                        }
                    }
                    if let Some(u) = self.unions.get(&rname) {
                        if let Some(f) = u.fields.iter().find(|f| f.name == *field) {
                            return f.ty.clone();
                        }
                    }
                }
                named_ty("Any")
            }
            ExprKind::Index { target, .. } => {
                let raw_t = self.infer_expr_type(target, var_types);
                let t = self.resolve_base_type(&raw_t);
                match t {
                    TypeExpr::Array { elem, .. } => *elem,
                    TypeExpr::Named { name, args, .. } if name == "List" && !args.is_empty() => {
                        args[0].clone()
                    }
                    _ => self
                        .resolve_op_method(&raw_t, "index")
                        .and_then(|m| m.ret_ty)
                        .unwrap_or_else(|| named_ty("Any")),
                }
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field }
                    if field == "parse"
                        && matches!(&target.kind, ExprKind::Ident(rname) if self.records.contains_key(rname) && self.resolve_assoc_method_sig(rname, "parse").is_none()) =>
                {
                    if let ExprKind::Ident(rname) = &target.kind {
                        return generic_ty("Result", vec![named_ty(rname), named_ty("Int")]);
                    }
                    named_ty("Any")
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::GenericInst { expr: inner, type_args } = &target.kind {
                        if let ExprKind::Ident(tname) = &inner.kind {
                            if !var_types.contains_key(tname) && self.is_known_type_name(tname) {
                                let cands: Vec<FnDecl> = self
                                    .resolve_assoc_method_candidates(tname, field)
                                    .into_iter()
                                    .map(|m| self.instantiate_container_method(&m, tname, type_args))
                                    .collect();
                                if let Some(m) = (!cands.is_empty()).then(|| {
                                    self.select_overload(&format!("{}.{}", tname, field), &cands, false, &[], args, var_types, Span::default())
                                        .ok()
                                        .unwrap_or_else(|| cands[0].clone())
                                }) {
                                    let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                                    return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                                }
                            }
                        }
                    }
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some(vi) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                            return self.infer_variant_ctor_type(vi, args, var_types);
                        }
                        if !var_types.contains_key(ename) && self.is_known_type_name(ename) {
                            if field == "from_raw" && self.bitfields.contains_key(ename) {
                                return named_ty(ename);
                            }
                            if let Some(m) = self.resolve_assoc_method_overload_best(ename, field, &[], args, var_types) {
                                let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                                return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    let recv_ty = self.infer_expr_type(target, var_types);
                    if field == "raw" {
                        if let TypeExpr::Named { name: bn, .. } = self.resolve_base_type(&recv_ty) {
                            if let Some(bf) = self.bitfields.get(&bn) {
                                return bf.backing_ty.clone();
                            }
                        }
                    }
                    if let Some(m) = self.resolve_method_overload_best(&recv_ty, field, &[], args, var_types) {
                        let inst = self.instantiate_method_from_args(&m, true, args, var_types);
                        return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                    }
                    // Callable field on a record (e.g. `obj.callback(x)` or callable record field `self.head(x)`)
                    let raw_fty = self.infer_expr_type(callee, var_types);
                    let fty = self.resolve_base_type(&raw_fty);
                    if let TypeExpr::Fn { ret, .. } = fty {
                        return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                    }
                    if let Some(cm) = self.resolve_method_overload_best(&raw_fty, "call", &[], args, var_types) {
                        let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                        return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                    }
                    named_ty("Any")
                }
                ExprKind::GenericInst { expr: inner, type_args } => {
                    if let ExprKind::Ident(fname) = &inner.kind {
                        if fname == "size_of" || fname == "align_of" {
                            return named_ty("USize");
                        }
                        if fname == "null_ptr" {
                            return generic_ty(
                                "MutPtr",
                                vec![type_args.first().cloned().unwrap_or_else(|| named_ty("CVoid"))],
                            );
                        }
                        if fname == "chan_new" || fname == "chan_bounded" {
                            return generic_ty(
                                "Channel",
                                vec![type_args.first().cloned().unwrap_or_else(|| named_ty("Any"))],
                            );
                        }
                        if fname == "refine_cast" && args.len() == 1 {
                            if let Some(cached) = self.refine_cast_types.get(&expr.span.start) {
                                return cached.clone();
                            }
                            let dst_ty = type_args.first().cloned().unwrap_or_else(|| named_ty("Any"));
                            let src_ty = self.infer_expr_type(&args[0].value, var_types);
                            return match self.eval_type_subsumption(&src_ty, &dst_ty) {
                                CastVerdict::Infallible => dst_ty,
                                CastVerdict::Fallible | CastVerdict::Disjoint(_) => {
                                    generic_ty("Result", vec![dst_ty, named_ty("Text")])
                                }
                            };
                        }
                        if let Some(fdecl) = self.resolve_fn_overload_best(fname, type_args, args, var_types, inner.span) {
                            if let Some(rt) = &fdecl.ret_ty {
                                let mut subst = BTreeMap::new();
                                for (tp, ta) in fdecl.type_params.iter().zip(type_args.iter()) {
                                    subst.insert(tp.clone(), ta.clone());
                                }
                                return subst_type_expr(rt, &subst);
                            }
                        } else if !var_types.contains_key(fname) && self.is_known_type_name(fname) {
                            let cands: Vec<FnDecl> = self
                                .resolve_assoc_method_candidates(fname, "new")
                                .into_iter()
                                .map(|m| self.instantiate_container_method(&m, fname, type_args))
                                .collect();
                            if !cands.is_empty() {
                                let m = self
                                    .select_overload(&format!("{}.new", fname), &cands, false, &[], args, var_types, Span::default())
                                    .ok()
                                    .unwrap_or_else(|| cands[0].clone());
                                let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                                return inst.ret_ty.unwrap_or_else(|| generic_ty(fname, type_args.clone()));
                            }
                        }
                    } else if let ExprKind::Field { target, field } = &inner.kind {
                        if let ExprKind::Ident(tname) = &target.kind {
                            if !var_types.contains_key(tname) {
                                if let Some(m) = self.resolve_assoc_method_overload_best(tname, field, type_args, args, var_types) {
                                    let mut subst = BTreeMap::new();
                                    for (tp, ta) in m.type_params.iter().zip(type_args.iter()) {
                                        subst.insert(tp.clone(), ta.clone());
                                    }
                                    let mut pre = m.clone();
                                    for p in &mut pre.params {
                                        p.ty = subst_type_expr(&p.ty, &subst);
                                    }
                                    if let Some(rt) = &pre.ret_ty {
                                        pre.ret_ty = Some(subst_type_expr(rt, &subst));
                                    }
                                    pre.type_params.retain(|tp| !subst.contains_key(tp));
                                    let inst = self.instantiate_assoc_method_from_args(&pre, args, var_types);
                                    return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                                }
                            }
                        }
                        let recv_ty = self.infer_expr_type(target, var_types);
                        if let Some(m) = self.resolve_method_overload_best(&recv_ty, field, type_args, args, var_types) {
                            let mut subst = BTreeMap::new();
                            for (tp, ta) in m.type_params.iter().zip(type_args.iter()) {
                                subst.insert(tp.clone(), ta.clone());
                            }
                            let mut pre = m.clone();
                            for p in &mut pre.params {
                                p.ty = subst_type_expr(&p.ty, &subst);
                            }
                            if let Some(rt) = &pre.ret_ty {
                                pre.ret_ty = Some(subst_type_expr(rt, &subst));
                            }
                            pre.type_params.retain(|tp| !subst.contains_key(tp));
                            let inst = self.instantiate_method_from_args(&pre, true, args, var_types);
                            return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                        }
                    }
                    named_ty("Any")
                }
                ExprKind::Ident(fname) => {
                    if let Some(vty) = var_types.get(fname) {
                        if let TypeExpr::Fn { ret, .. } = self.resolve_base_type(vty) {
                            return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                        }
                        if let Some(cm) = self.resolve_method_overload_best(vty, "call", &[], args, var_types) {
                            let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                            return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                        }
                    }
                    if (fname == "ptr_of" || fname == "mut_ptr_of") && args.len() == 1 {
                        let raw_inner = self.infer_expr_type(&args[0].value, var_types);
                        let inner = match self.resolve_base_type(&raw_inner) {
                            TypeExpr::Array { elem, .. } => *elem,
                            _ => raw_inner,
                        };
                        let pname = if fname == "mut_ptr_of" { "MutPtr" } else { "Ptr" };
                        return generic_ty(pname, vec![inner]);
                    }
                    if matches!(
                        fname.as_str(),
                        "wrapping_add"
                            | "wrapping_sub"
                            | "wrapping_mul"
                            | "saturating_add"
                            | "saturating_sub"
                    ) && !args.is_empty()
                    {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if fname == "ptr_add" && args.len() == 2 {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if (fname == "ptr_read" || fname == "volatile_read") && args.len() == 1 {
                        let pt = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: pa, .. } = pt {
                            if (name == "Ptr" || name == "MutPtr") && !pa.is_empty() {
                                return pa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if fname == "mutex_new" && args.len() == 1 {
                        return generic_ty("Mutex", vec![self.infer_expr_type(&args[0].value, var_types)]);
                    }
                    if fname == "weak_new" && args.len() == 1 {
                        return generic_ty("Weak", vec![self.infer_expr_type(&args[0].value, var_types)]);
                    }
                    if fname == "weak_upgrade" && args.len() == 1 {
                        let wt = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: wa, .. } = wt {
                            if name == "Weak" && !wa.is_empty() {
                                return generic_ty("Option", vec![wa[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if fname == "weak_is_alive" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if fname == "async_task" && args.len() == 1 {
                        return generic_ty("Future", vec![self.infer_expr_type(&args[0].value, var_types)]);
                    }
                    if fname == "future_poll" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if fname == "future_wait_hint" && args.len() == 1 {
                        return named_ty("Int");
                    }
                    if fname == "future_result" && args.len() == 1 {
                        let ft = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: fa, .. } = ft {
                            if name == "Future" && !fa.is_empty() {
                                return fa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if fname == "mutex_get" && args.len() == 1 {
                        let mt = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: ma, .. } = mt {
                            if name == "Mutex" && !ma.is_empty() {
                                return ma[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if (fname == "chan_recv" || fname == "chan_try_recv") && args.len() == 1 {
                        let ct = self.resolve_base_type(&self.infer_expr_type(&args[0].value, var_types));
                        if let TypeExpr::Named { name, args: ca, .. } = ct {
                            if name == "Channel" && !ca.is_empty() {
                                return generic_ty("Option", vec![ca[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if let Some(ef) = self.extern_fns.get(fname) {
                        return ef.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                    }
                    if fname == "Ok" && args.len() == 1 && !self.all_fns.contains_key(fname) {
                        return generic_ty(
                            "Result",
                            vec![self.infer_expr_type(&args[0].value, var_types), named_ty("Any")],
                        );
                    }
                    if fname == "Err" && args.len() == 1 && !self.all_fns.contains_key(fname) {
                        return generic_ty(
                            "Result",
                            vec![named_ty("Any"), self.infer_expr_type(&args[0].value, var_types)],
                        );
                    }
                    if fname == "Some" && args.len() == 1 && !self.all_fns.contains_key(fname) {
                        return generic_ty(
                            "Option",
                            vec![self.infer_expr_type(&args[0].value, var_types)],
                        );
                    }
                    if fname == "push" && args.len() == 2 {
                        let lt = self.infer_expr_type(&args[0].value, var_types);
                        if matches!(&lt, TypeExpr::Named { name, args: la, .. } if name == "List" && la.first().is_some_and(|x| x.display_name() != "Any")) {
                            return lt;
                        }
                        return generic_ty("List", vec![self.infer_expr_type(&args[1].value, var_types)]);
                    }
                    if fname == "list_filled" && args.len() == 2 {
                        return generic_ty("List", vec![self.infer_expr_type(&args[1].value, var_types)]);
                    }
                    if fname == "list_pop_shrink" && args.len() == 1 {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if fname == "block_on" && args.len() == 1 {
                        return self.infer_expr_type(&args[0].value, var_types);
                    }
                    if let Some(fdecl) = self.resolve_fn_overload_best(fname, &[], args, var_types, callee.span) {
                        let inst = self.instantiate_method_from_args(&fdecl, false, args, var_types);
                        return inst.ret_ty.unwrap_or_else(|| named_ty("Any"));
                    }
                    if let Some(vi) = self.enum_variants.get(fname) {
                        return self.infer_variant_ctor_type(vi, args, var_types);
                    }
                    if let Some(b) = lookup_builtin(fname) {
                        return if b.ret_type == "List[Any]" {
                            generic_ty("List", vec![named_ty("Any")])
                        } else if b.ret_type == "List[Int]" {
                            generic_ty("List", vec![named_ty("Int")])
                        } else if b.ret_type == "List[Text]" {
                            generic_ty("List", vec![named_ty("Text")])
                        } else if b.ret_type == "List[Float32]" {
                            generic_ty("List", vec![named_ty("Float32")])
                        } else if b.ret_type == "Option[Any]" {
                            generic_ty("Option", vec![named_ty("Any")])
                        } else if b.ret_type == "Result[Any, Any]" {
                            generic_ty("Result", vec![named_ty("Any"), named_ty("Any")])
                        } else if b.ret_type == "Ptr[CVoid]" {
                            generic_ty("Ptr", vec![named_ty("CVoid")])
                        } else if b.ret_type == "Ptr[UInt8]" {
                            generic_ty("Ptr", vec![named_ty("UInt8")])
                        } else if b.ret_type == "MutPtr[UInt8]" {
                            generic_ty("MutPtr", vec![named_ty("UInt8")])
                        } else if b.ret_type == "Ptr[Any]" {
                            generic_ty("Ptr", vec![named_ty("Any")])
                        } else if b.ret_type == "MutPtr[Any]" {
                            generic_ty("MutPtr", vec![named_ty("Any")])
                        } else if b.ret_type == "Mutex[Any]" {
                            generic_ty("Mutex", vec![named_ty("Any")])
                        } else if b.ret_type == "Channel[Any]" {
                            generic_ty("Channel", vec![named_ty("Any")])
                        } else if b.ret_type == "Weak[Any]" {
                            generic_ty("Weak", vec![named_ty("Any")])
                        } else {
                            named_ty(b.ret_type)
                        };
                    }
                    if !var_types.contains_key(fname) && self.is_known_type_name(fname) {
                        if let Some(m) = self.resolve_assoc_method_overload_best(fname, "new", &[], args, var_types) {
                            let inst = self.instantiate_assoc_method_from_args(&m, args, var_types);
                            return inst.ret_ty.unwrap_or_else(|| named_ty(fname));
                        }
                    }
                    named_ty("Any")
                }
                _ => {
                    let raw_cty = self.infer_expr_type(callee, var_types);
                    let cty = self.resolve_base_type(&raw_cty);
                    if let TypeExpr::Fn { ret, .. } = cty {
                        ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"))
                    } else if let Some(cm) = self.resolve_method_sig(&raw_cty, "call") {
                        let inst = self.instantiate_method_from_args(&cm, true, args, var_types);
                        inst.ret_ty.unwrap_or_else(|| named_ty("Any"))
                    } else {
                        named_ty("Any")
                    }
                }
            },
            ExprKind::If { then_block, else_branch, .. } => {
                if let Some(t) = &then_block.tail {
                    let ty = self.infer_expr_type_expected(t, expected, var_types);
                    if ty.display_name() != "Any" {
                        return ty;
                    }
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_type_expected(eb, expected, var_types);
                }
                named_ty("Any")
            }
            ExprKind::Match { scrutinee, arms } => {
                let st = self.infer_expr_type(scrutinee, var_types);
                for arm in arms {
                    let mut arm_vars = var_types.clone();
                    self.bind_match_arm_types(&st, arm, &mut arm_vars);
                    let aty = self.infer_expr_type_expected(&arm.body, expected, &arm_vars);
                    if aty.display_name() != "Any" {
                        return aty;
                    }
                }
                named_ty("Any")
            }
            ExprKind::Block(b) => {
                if let Some(t) = &b.tail {
                    self.infer_expr_type_expected(t, expected, var_types)
                } else {
                    named_ty("Any")
                }
            }
            ExprKind::Await(inner) => self.infer_expr_type(inner, var_types),
            _ => named_ty("Any"),
        }
    }

    pub(super) fn infer_variant_ctor_type(
        &self,
        vi: &VariantInfo,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        if let Some(ed) = self.enums.get(&vi.enum_name) {
            if !ed.type_params.is_empty() {
                let mut subst = BTreeMap::new();
                for (pty, a) in vi.payload_tys.iter().zip(args.iter()) {
                    let aty = self.infer_expr_type(&a.value, var_types);
                    self.unify_type_pattern(pty, &aty, &ed.type_params, &mut subst);
                }
                let targs: Vec<TypeExpr> = ed
                    .type_params
                    .iter()
                    .map(|tp| subst.get(tp).cloned().unwrap_or_else(|| named_ty("Any")))
                    .collect();
                return generic_ty(&vi.enum_name, targs);
            }
        }
        named_ty(&vi.enum_name)
    }

    pub(super) fn resolve_variant_payload_tys(&self, scrutinee_base: &TypeExpr, variant_name: &str) -> Vec<TypeExpr> {
        let short = variant_name.rsplit('.').next().unwrap_or(variant_name);
        if short == "Some" {
            if let TypeExpr::Named { name: tn, args, .. } = scrutinee_base {
                if tn == "Option" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if short == "Ok" {
            if let TypeExpr::Named { name: tn, args, .. } = scrutinee_base {
                if tn == "Result" && !args.is_empty() {
                    return vec![args[0].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if short == "Err" {
            if let TypeExpr::Named { name: tn, args, .. } = scrutinee_base {
                if tn == "Result" && args.len() >= 2 {
                    return vec![args[1].clone()];
                }
            }
            return vec![named_ty("Any")];
        }
        if let Some(vi) = self.enum_variants.get(variant_name).or_else(|| self.enum_variants.get(short)) {
            if let Some(ed) = self.enums.get(&vi.enum_name) {
                if !ed.type_params.is_empty() {
                    if let TypeExpr::Named { args, .. } = scrutinee_base {
                        if !args.is_empty() {
                            let mut subst = BTreeMap::new();
                            for (tp, ta) in ed.type_params.iter().zip(args.iter()) {
                                subst.insert(tp.clone(), ta.clone());
                            }
                            return vi
                                .payload_tys
                                .iter()
                                .map(|pty| subst_type_expr(pty, &subst))
                                .collect();
                        }
                    }
                }
            }
            return vi.payload_tys.clone();
        }
        Vec::new()
    }

    pub(super) fn bind_pattern_types(
        &self,
        scrutinee_ty: &TypeExpr,
        pat: &Pattern,
        arm_vars: &mut BTreeMap<String, TypeExpr>,
    ) {
        let base = self.resolve_base_type(scrutinee_ty);
        match pat {
            Pattern::Ident(name, _) => {
                if name != "_" {
                    arm_vars.insert(name.clone(), scrutinee_ty.clone());
                }
            }
            Pattern::Tuple(pats, _) => {
                if let TypeExpr::Tuple(elems, _) = &base {
                    for (i, sp) in pats.iter().enumerate() {
                        let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                        self.bind_pattern_types(&ety, sp, arm_vars);
                    }
                } else {
                    for sp in pats {
                        self.bind_pattern_types(&named_ty("Any"), sp, arm_vars);
                    }
                }
            }
            Pattern::Variant { name, binding: Some(bname), .. } => {
                if bname != "_" {
                    let ptys = self.resolve_variant_payload_tys(&base, name);
                    let ty = ptys.into_iter().next().unwrap_or_else(|| named_ty("Any"));
                    arm_vars.insert(bname.clone(), ty);
                }
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (i, sp) in patterns.iter().enumerate() {
                    let pty = ptys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_types(&pty, sp, arm_vars);
                }
            }
            _ => {}
        }
    }

    pub(super) fn bind_match_arm_types(
        &self,
        scrutinee_ty: &TypeExpr,
        arm: &MatchArm,
        arm_vars: &mut BTreeMap<String, TypeExpr>,
    ) {
        for p in &arm.patterns {
            self.bind_pattern_types(scrutinee_ty, p, arm_vars);
        }
    }

    pub(super) fn fresh_internal_name(&mut self, stem: &str) -> String {
        loop {
            let cand = format!("{}_{}", stem, self.ssa_counter);
            self.ssa_counter += 1;
            if self.cur_used_idents.insert(cand.clone()) {
                return cand;
            }
        }
    }

    pub(super) fn alloc_val_symbol(&mut self) -> String {
        if self.cur_used_idents.contains("__val") {
            self.fresh_internal_name("__val")
        } else {
            "__val".to_string()
        }
    }

    pub(super) fn alpha_rename_body_with_init(
        &mut self,
        body: &Block,
        initial_scope: &BTreeSet<String>,
        init_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
    ) -> Block {
        let mut used_names = initial_scope.clone();
        self.alpha_rename_block(body, init_map, old_map, &mut used_names)
    }

    pub(super) fn alpha_rename_expr_with_init(
        &mut self,
        expr: &Expr,
        initial_scope: &BTreeSet<String>,
        init_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
    ) -> Expr {
        let mut used_names = initial_scope.clone();
        self.alpha_rename_expr(expr, init_map, old_map, &mut used_names)
    }

    pub(super) fn alpha_bind_name(
        &mut self,
        orig: &str,
        local_map: &mut BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> String {
        if orig == "_" {
            return "_".to_string();
        }
        if used_names.contains(orig) || is_reserved_verifier_local(orig) {
            let safe_stem = orig.replace("__", "_");
            let fresh = self.fresh_internal_name(&format!("__sh_{}", safe_stem));
            used_names.insert(fresh.clone());
            local_map.insert(orig.to_string(), fresh.clone());
            fresh
        } else {
            used_names.insert(orig.to_string());
            self.cur_used_idents.insert(orig.to_string());
            local_map.remove(orig);
            orig.to_string()
        }
    }

    pub(super) fn alpha_rename_pattern(
        &mut self,
        pat: &Pattern,
        arm_map: &mut BTreeMap<String, String>,
        arm_bound: &mut BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> Pattern {
        match pat {
            Pattern::Wildcard(sp) => Pattern::Wildcard(*sp),
            Pattern::Int(n, sp) => Pattern::Int(*n, *sp),
            Pattern::Bool(b, sp) => Pattern::Bool(*b, *sp),
            Pattern::Str(s, sp) => Pattern::Str(s.clone(), *sp),
            Pattern::Ident(s, sp) => {
                if s == "_" || s == "None" || self.enum_variants.contains_key(s) {
                    Pattern::Ident(s.clone(), *sp)
                } else {
                    let mapped = if let Some(existing) = arm_bound.get(s) {
                        existing.clone()
                    } else {
                        let m = self.alpha_bind_name(s, arm_map, used_names);
                        arm_bound.insert(s.clone(), m.clone());
                        m
                    };
                    Pattern::Ident(mapped, *sp)
                }
            }
            Pattern::Variant { name, binding, span } => {
                let new_binding = binding.as_ref().map(|b| {
                    if b == "_" {
                        "_".to_string()
                    } else if let Some(existing) = arm_bound.get(b) {
                        existing.clone()
                    } else {
                        let m = self.alpha_bind_name(b, arm_map, used_names);
                        arm_bound.insert(b.clone(), m.clone());
                        m
                    }
                });
                Pattern::Variant {
                    name: name.clone(),
                    binding: new_binding,
                    span: *span,
                }
            }
            Pattern::VariantMulti { name, patterns, span } => Pattern::VariantMulti {
                name: name.clone(),
                patterns: patterns
                    .iter()
                    .map(|p| self.alpha_rename_pattern(p, arm_map, arm_bound, used_names))
                    .collect(),
                span: *span,
            },
            Pattern::Tuple(patterns, span) => Pattern::Tuple(
                patterns
                    .iter()
                    .map(|p| self.alpha_rename_pattern(p, arm_map, arm_bound, used_names))
                    .collect(),
                *span,
            ),
        }
    }

    pub(super) fn alpha_rename_block(
        &mut self,
        blk: &Block,
        env_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> Block {
        let mut local_map = env_map.clone();
        let mut new_stmts = Vec::with_capacity(blk.stmts.len());
        for stmt in &blk.stmts {
            let ns = match stmt {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    // Rewrite RHS in OUTER lexical scope BEFORE binding `name`!
                    let new_val = self.alpha_rename_expr(value, &local_map, old_map, used_names);
                    let new_name = self.alpha_bind_name(name, &mut local_map, used_names);
                    Stmt::Let {
                        name: new_name,
                        ty: ty.clone(),
                        value: new_val,
                        is_mut: *is_mut,
                        span: *span,
                    }
                }
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => {
                    let new_val = self.alpha_rename_expr(value, &local_map, old_map, used_names);
                    let new_names = names
                        .iter()
                        .map(|n| self.alpha_bind_name(n, &mut local_map, used_names))
                        .collect();
                    Stmt::LetTuple {
                        names: new_names,
                        ty: ty.clone(),
                        value: new_val,
                        is_mut: *is_mut,
                        span: *span,
                    }
                }
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => Stmt::Assign {
                    target: self.alpha_rename_expr(target, &local_map, old_map, used_names),
                    op: *op,
                    value: self.alpha_rename_expr(value, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Return { value, span } => Stmt::Return {
                    value: value
                        .as_ref()
                        .map(|e| self.alpha_rename_expr(e, &local_map, old_map, used_names)),
                    span: *span,
                },
                Stmt::Assert { cond, span } => Stmt::Assert {
                    cond: self.alpha_rename_expr(cond, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Mutate { target, body, span } => {
                    let new_target = local_map
                        .get(target)
                        .cloned()
                        .unwrap_or_else(|| target.clone());
                    Stmt::Mutate {
                        target: new_target,
                        body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                        span: *span,
                    }
                }
                Stmt::Phase { target, body, span } => {
                    let new_target = local_map
                        .get(target)
                        .cloned()
                        .unwrap_or_else(|| target.clone());
                    Stmt::Phase {
                        target: new_target,
                        body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                        span: *span,
                    }
                }
                Stmt::While {
                    cond,
                    invariants,
                    decreases,
                    body,
                    span,
                } => Stmt::While {
                    cond: self.alpha_rename_expr(cond, &local_map, old_map, used_names),
                    invariants: invariants
                        .iter()
                        .map(|e| self.alpha_rename_expr(e, &local_map, old_map, used_names))
                        .collect(),
                    decreases: decreases
                        .as_ref()
                        .map(|e| self.alpha_rename_expr(e, &local_map, old_map, used_names)),
                    body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::For {
                    binding,
                    iter,
                    body,
                    span,
                } => {
                    let new_iter = self.alpha_rename_expr(iter, &local_map, old_map, used_names);
                    let mut body_map = local_map.clone();
                    let new_binding = match binding {
                        ForBinding::Ident(v) => {
                            ForBinding::Ident(self.alpha_bind_name(v, &mut body_map, used_names))
                        }
                        ForBinding::Tuple(vs) => ForBinding::Tuple(
                            vs.iter()
                                .map(|v| self.alpha_bind_name(v, &mut body_map, used_names))
                                .collect(),
                        ),
                    };
                    Stmt::For {
                        binding: new_binding,
                        iter: new_iter,
                        body: self.alpha_rename_block(body, &body_map, old_map, used_names),
                        span: *span,
                    }
                }
                Stmt::Break { span } => Stmt::Break { span: *span },
                Stmt::Continue { span } => Stmt::Continue { span: *span },
                Stmt::Defer { body, span } => Stmt::Defer {
                    body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Ghost { body, span } => Stmt::Ghost {
                    body: self.alpha_rename_block(body, &local_map, old_map, used_names),
                    span: *span,
                },
                Stmt::Expr { expr, is_discard, span } => Stmt::Expr {
                    expr: self.alpha_rename_expr(expr, &local_map, old_map, used_names),
                    is_discard: *is_discard,
                    span: *span,
                },
            };
            new_stmts.push(ns);
        }
        let new_tail = blk
            .tail
            .as_deref()
            .map(|e| Box::new(self.alpha_rename_expr(e, &local_map, old_map, used_names)));
        Block {
            stmts: new_stmts,
            tail: new_tail,
            span: blk.span,
        }
    }

    pub(super) fn alpha_rename_expr(
        &mut self,
        expr: &Expr,
        env_map: &BTreeMap<String, String>,
        old_map: &BTreeMap<String, String>,
        used_names: &mut BTreeSet<String>,
    ) -> Expr {
        let kind = match &expr.kind {
            ExprKind::Int(n) => ExprKind::Int(*n),
            ExprKind::Float(x) => ExprKind::Float(*x),
            ExprKind::Bool(b) => ExprKind::Bool(*b),
            ExprKind::Str(s) => ExprKind::Str(s.clone()),
            ExprKind::UnitValue { value, unit } => ExprKind::UnitValue {
                value: *value,
                unit: unit.clone(),
            },
            ExprKind::Ident(s) => {
                if let Some(mapped) = env_map.get(s) {
                    ExprKind::Ident(mapped.clone())
                } else {
                    ExprKind::Ident(s.clone())
                }
            }
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(self.alpha_rename_expr(left, env_map, old_map, used_names)),
                right: Box::new(self.alpha_rename_expr(right, env_map, old_map, used_names)),
            },
            ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
                op: *op,
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
            },
            ExprKind::Call { callee, args } => ExprKind::Call {
                callee: Box::new(self.alpha_rename_expr(callee, env_map, old_map, used_names)),
                args: args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: self.alpha_rename_expr(&a.value, env_map, old_map, used_names),
                    })
                    .collect(),
            },
            ExprKind::GenericInst { expr: inner, type_args } => ExprKind::GenericInst {
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
                type_args: type_args.clone(),
            },
            ExprKind::Field { target, field } => ExprKind::Field {
                target: Box::new(self.alpha_rename_expr(target, env_map, old_map, used_names)),
                field: field.clone(),
            },
            ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
                target: Box::new(self.alpha_rename_expr(target, env_map, old_map, used_names)),
                index: *index,
            },
            ExprKind::Index { target, index } => ExprKind::Index {
                target: Box::new(self.alpha_rename_expr(target, env_map, old_map, used_names)),
                index: Box::new(self.alpha_rename_expr(index, env_map, old_map, used_names)),
            },
            ExprKind::Try(inner) => {
                ExprKind::Try(Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)))
            }
            ExprKind::Range { start, end } => ExprKind::Range {
                start: Box::new(self.alpha_rename_expr(start, env_map, old_map, used_names)),
                end: Box::new(self.alpha_rename_expr(end, env_map, old_map, used_names)),
            },
            ExprKind::Lambda {
                params,
                ret_ty,
                body,
            } => {
                let mut lam_map = env_map.clone();
                let new_params = params
                    .iter()
                    .map(|p| LambdaParam {
                        name: self.alpha_bind_name(&p.name, &mut lam_map, used_names),
                        ty: p.ty.clone(),
                        span: p.span,
                    })
                    .collect();
                ExprKind::Lambda {
                    params: new_params,
                    ret_ty: ret_ty.clone(),
                    body: Box::new(self.alpha_rename_expr(body, &lam_map, old_map, used_names)),
                }
            }
            ExprKind::RecordLit {
                name,
                version,
                fields,
            } => ExprKind::RecordLit {
                name: name.clone(),
                version: version.clone(),
                fields: fields
                    .iter()
                    .map(|(fnm, fexpr)| {
                        (
                            fnm.clone(),
                            self.alpha_rename_expr(fexpr, env_map, old_map, used_names),
                        )
                    })
                    .collect(),
            },
            ExprKind::Tuple(elems) => ExprKind::Tuple(
                elems
                    .iter()
                    .map(|e| self.alpha_rename_expr(e, env_map, old_map, used_names))
                    .collect(),
            ),
            ExprKind::List(elems) => ExprKind::List(
                elems
                    .iter()
                    .map(|e| self.alpha_rename_expr(e, env_map, old_map, used_names))
                    .collect(),
            ),
            ExprKind::ArrayRepeat { value, len } => ExprKind::ArrayRepeat {
                value: Box::new(self.alpha_rename_expr(value, env_map, old_map, used_names)),
                len: *len,
            },
            ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
                ty: ty.clone(),
            },
            ExprKind::TryCast { expr: inner, ty } => ExprKind::TryCast {
                expr: Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)),
                ty: ty.clone(),
            },
            ExprKind::Unsafe(b) => {
                ExprKind::Unsafe(self.alpha_rename_block(b, env_map, old_map, used_names))
            }
            ExprKind::Comptime(b) => {
                ExprKind::Comptime(self.alpha_rename_block(b, env_map, old_map, used_names))
            }
            ExprKind::ComptimeIf {
                cond,
                then_block,
                else_branch,
            } => ExprKind::ComptimeIf {
                cond: Box::new(self.alpha_rename_expr(cond, env_map, old_map, used_names)),
                then_block: self.alpha_rename_block(then_block, env_map, old_map, used_names),
                else_branch: else_branch
                    .as_deref()
                    .map(|e| Box::new(self.alpha_rename_expr(e, env_map, old_map, used_names))),
            },
            ExprKind::ComptimeFor {
                binding,
                iter,
                body,
            } => {
                let new_iter = Box::new(self.alpha_rename_expr(iter, env_map, old_map, used_names));
                let mut body_map = env_map.clone();
                let new_binding = self.alpha_bind_name(binding, &mut body_map, used_names);
                ExprKind::ComptimeFor {
                    binding: new_binding,
                    iter: new_iter,
                    body: self.alpha_rename_block(body, &body_map, old_map, used_names),
                }
            }
            ExprKind::MacroCall { name, args } => ExprKind::MacroCall {
                name: name.clone(),
                args: args
                    .iter()
                    .map(|e| self.alpha_rename_expr(e, env_map, old_map, used_names))
                    .collect(),
            },
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => ExprKind::If {
                cond: Box::new(self.alpha_rename_expr(cond, env_map, old_map, used_names)),
                then_block: self.alpha_rename_block(then_block, env_map, old_map, used_names),
                else_branch: else_branch
                    .as_deref()
                    .map(|e| Box::new(self.alpha_rename_expr(e, env_map, old_map, used_names))),
            },
            ExprKind::Match { scrutinee, arms } => ExprKind::Match {
                scrutinee: Box::new(self.alpha_rename_expr(scrutinee, env_map, old_map, used_names)),
                arms: arms
                    .iter()
                    .map(|arm| {
                        let mut arm_map = env_map.clone();
                        let mut arm_bound = BTreeMap::new();
                        let new_pats = arm
                            .patterns
                            .iter()
                            .map(|p| {
                                self.alpha_rename_pattern(
                                    p,
                                    &mut arm_map,
                                    &mut arm_bound,
                                    used_names,
                                )
                            })
                            .collect();
                        MatchArm {
                            patterns: new_pats,
                            guard: arm
                                .guard
                                .as_ref()
                                .map(|g| self.alpha_rename_expr(g, &arm_map, old_map, used_names)),
                            body: self.alpha_rename_expr(&arm.body, &arm_map, old_map, used_names),
                            span: arm.span,
                        }
                    })
                    .collect(),
            },
            ExprKind::Block(b) => {
                ExprKind::Block(self.alpha_rename_block(b, env_map, old_map, used_names))
            }
            ExprKind::Await(inner) => {
                ExprKind::Await(Box::new(self.alpha_rename_expr(inner, env_map, old_map, used_names)))
            }
            // `old(...)` always refers to function entry parameters (using entry `old_map`,
            // NEVER inner shadowed local bindings in `env_map`)!
            ExprKind::Old(inner) => {
                if old_map.is_empty() {
                    ExprKind::Old(inner.clone())
                } else {
                    ExprKind::Old(Box::new(
                        self.alpha_rename_expr(inner, old_map, old_map, used_names),
                    ))
                }
            }
            ExprKind::Quantifier {
                is_forall,
                var,
                lo,
                hi,
                body,
            } => {
                let new_lo = Box::new(self.alpha_rename_expr(lo, env_map, old_map, used_names));
                let new_hi = Box::new(self.alpha_rename_expr(hi, env_map, old_map, used_names));
                let mut q_map = env_map.clone();
                let new_var = self.alpha_bind_name(var, &mut q_map, used_names);
                ExprKind::Quantifier {
                    is_forall: *is_forall,
                    var: new_var,
                    lo: new_lo,
                    hi: new_hi,
                    body: Box::new(self.alpha_rename_expr(body, &q_map, old_map, used_names)),
                }
            }
            ExprKind::QuoteExpr(_) | ExprKind::QuoteItems(_) => expr.kind.clone(),
        };
        Expr {
            kind,
            span: expr.span,
        }
    }

}
