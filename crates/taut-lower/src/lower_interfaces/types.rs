use super::*;

impl LowerCtx {
    pub(super) fn is_fn_visible(&self, orig_name: &str, def_file_id: u32, use_span: Span) -> bool {
        if self.file_visibility.is_empty() {
            return true;
        }
        let use_file_id = if use_span.file_id != 0 {
            use_span.file_id
        } else {
            self.cur_file_id
        };
        if use_file_id == 0 || def_file_id == 0 {
            return true;
        }
        let Some(vis) = self.file_visibility.get(use_file_id as usize) else {
            return true;
        };
        let def_pkg = self
            .file_packages
            .get(def_file_id as usize)
            .copied()
            .unwrap_or(0);
        if def_pkg == 0 {
            return true;
        }
        if let Some(qpkgs) = vis.qualified_spans.get(&(use_span.start, use_span.end)) {
            return qpkgs.contains(&def_pkg);
        }
        let use_pkg = self
            .file_packages
            .get(use_file_id as usize)
            .copied()
            .unwrap_or(0);
        if use_file_id == def_file_id || (use_pkg != 0 && use_pkg == def_pkg) {
            return true;
        }
        if vis.glob_pkgs.contains(&def_pkg) {
            return true;
        }
        if vis
            .direct_items
            .get(orig_name)
            .is_some_and(|pkgs| pkgs.contains(&def_pkg))
        {
            return true;
        }
        false
    }

    pub(super) fn has_visible_fn_overload(&self, orig_name: &str, callee_span: Span) -> bool {
        let Some(cands) = self.fn_overloads.get(orig_name) else {
            return false;
        };
        cands.iter().any(|cname| {
            let def_fid = self
                .fn_sigs
                .get(cname)
                .or_else(|| self.generic_templates.get(cname))
                .map(|d| d.span.file_id)
                .unwrap_or(0);
            self.is_fn_visible(orig_name, def_fid, callee_span)
        })
    }
    pub(super) fn is_ghost_record_field(&self, rec_name: &str, field_name: &str) -> bool {
        self.ghost_fields
            .get(rec_name)
            .is_some_and(|fs| fs.contains(field_name))
    }

    pub(super) fn is_ghost_field_target(
        &self,
        target: &Expr,
        field_name: &str,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> bool {
        if self.ghost_fields.is_empty() {
            return false;
        }
        let tty = self.resolve_alias(&self.infer_expr_ty(target, var_types));
        if let TypeExpr::Named { name, .. } = &tty {
            if name != "Any" && (self.records.contains_key(name) || self.generic_records.contains_key(name)) {
                return self.is_ghost_record_field(name, field_name);
            }
        }
        self.ghost_only_field_names.contains(field_name)
    }

    pub(super) fn expr_uses_ghost_data(&self, expr: &Expr, var_types: &BTreeMap<String, TypeExpr>) -> bool {
        if self.ghost_fields.is_empty() && self.erased_ghost_locals.is_empty() {
            return false;
        }
        match &expr.kind {
            ExprKind::Ident(name) => self.erased_ghost_locals.contains(name),
            ExprKind::Field { target, field } => {
                self.is_ghost_field_target(target, field, var_types)
                    || self.expr_uses_ghost_data(target, var_types)
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(cname) = &callee.kind {
                    if self.ghost_fns.contains(cname) {
                        return true;
                    }
                }
                self.expr_uses_ghost_data(callee, var_types)
                    || args.iter().any(|a| self.expr_uses_ghost_data(&a.value, var_types))
            }
            ExprKind::RecordLit { name, fields, .. } => fields.iter().any(|(k, v)| {
                !self.is_ghost_record_field(name, k) && self.expr_uses_ghost_data(v, var_types)
            }),
            ExprKind::Binary { left, right, .. } => {
                self.expr_uses_ghost_data(left, var_types)
                    || self.expr_uses_ghost_data(right, var_types)
            }
            ExprKind::Unary { expr: e, .. }
            | ExprKind::Try(e)
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::TryCast { expr: e, .. }
            | ExprKind::Await(e)
            | ExprKind::Old(e)
            | ExprKind::GenericInst { expr: e, .. }
            | ExprKind::TupleIndex { target: e, .. }
            | ExprKind::ArrayRepeat { value: e, .. } => self.expr_uses_ghost_data(e, var_types),
            ExprKind::Index { target, index } => {
                self.expr_uses_ghost_data(target, var_types)
                    || self.expr_uses_ghost_data(index, var_types)
            }
            ExprKind::Range { start, end } => {
                self.expr_uses_ghost_data(start, var_types)
                    || self.expr_uses_ghost_data(end, var_types)
            }
            ExprKind::Tuple(es) | ExprKind::List(es) => {
                es.iter().any(|e| self.expr_uses_ghost_data(e, var_types))
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.expr_uses_ghost_data(cond, var_types)
                    || then_block
                        .tail
                        .as_ref()
                        .is_some_and(|t| self.expr_uses_ghost_data(t, var_types))
                    || else_branch
                        .as_ref()
                        .is_some_and(|e| self.expr_uses_ghost_data(e, var_types))
            }
            ExprKind::Match { scrutinee, arms } => {
                self.expr_uses_ghost_data(scrutinee, var_types)
                    || arms
                        .iter()
                        .any(|a| self.expr_uses_ghost_data(&a.body, var_types))
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => b
                .tail
                .as_ref()
                .is_some_and(|t| self.expr_uses_ghost_data(t, var_types)),
            _ => false,
        }
    }

    pub(super) fn fresh_id(&mut self) -> usize {
        let id = self.next_tmp_id;
        self.next_tmp_id += 1;
        id
    }

    pub(super) fn resolve_alias(&self, ty: &TypeExpr) -> TypeExpr {
        let mut cur = ty.clone();
        for _ in 0..8 {
            if let TypeExpr::Named { name, args, .. } = &cur {
                if let Some(ta) = self.type_aliases.get(name) {
                    cur = instantiate_alias_base(ta, args);
                    continue;
                }
                if args.is_empty() {
                    if let Some((head, assoc)) = name.split_once('.') {
                        if let Some((impl_tps, aty)) =
                            self.impl_assoc_types.get(&(head.to_string(), assoc.to_string()))
                        {
                            if impl_tps.is_empty() {
                                cur = aty.clone();
                                continue;
                            }
                        }
                    }
                    if let Some(base) = self.alias_bases.get(name) {
                        cur = base.clone();
                        continue;
                    }
                }
            }
            break;
        }
        cur
    }

    pub(super) fn is_float_ty(&self, ty: &TypeExpr) -> bool {
        matches!(
            self.resolve_alias(ty),
            TypeExpr::Named { ref name, .. } if matches!(name.as_str(), "Float" | "Float64" | "Float32" | "Float16" | "BFloat16")
        )
    }

    pub(super) fn type_is_rc(&self, ty: &TypeExpr) -> bool {
        let resolved = self.resolve_alias(ty);
        match resolved {
            TypeExpr::Dyn { .. }
            | TypeExpr::Tuple(_, _)
            | TypeExpr::Fn { .. }
            | TypeExpr::Array { .. } => true,
            TypeExpr::Named { name, .. } => {
                matches!(
                    name.as_str(),
                    "Text"
                        | "List"
                        | "Option"
                        | "Result"
                        | "Range"
                        | "Bytes"
                        | "BytesSlice"
                        | "AtomicInt"
                        | "Mutex"
                        | "Cell"
                        | "Channel"
                        | "Weak"
                        | "Future"
                ) || SimdKind::from_name(&name).is_some()
                    || self.records.contains_key(&name)
                    || self.generic_records.contains_key(&name)
                    || self.unions.contains_key(&name)
                    || self.enum_names.contains(&name)
                    || self.generic_enums.contains_key(&name)
            }
        }
    }

    pub(super) fn is_known_type(&self, name: &str) -> bool {
        self.records.contains_key(name)
            || self.generic_records.contains_key(name)
            || self.enum_names.contains(name)
            || self.generic_enums.contains_key(name)
            || self.bitfields.contains_key(name)
            || self.unions.contains_key(name)
            || self.alias_bases.contains_key(name)
            || ScalarKind::from_name(name).is_some()
            || SimdKind::from_name(name).is_some()
            || matches!(
                name,
                "Bool"
                    | "Text"
                    | "Bytes"
                    | "BytesSlice"
                    | "Option"
                    | "Result"
                    | "List"
                    | "Range"
                    | "Array"
                    | "Ptr"
                    | "MutPtr"
                    | "CStr"
                    | "CVoid"
                    | "AtomicInt"
                    | "Mutex"
                    | "Channel"
                    | "Weak"
                    | "Future"
                    | "Simd"
            )
    }

    pub(super) fn infer_expr_ty(&self, expr: &Expr, var_types: &BTreeMap<String, TypeExpr>) -> TypeExpr {
        self.infer_expr_ty_expected(expr, None, var_types)
    }

    pub(super) fn infer_expr_ty_expected(
        &self,
        expr: &Expr,
        expected: Option<&TypeExpr>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        match &expr.kind {
            ExprKind::Int(_) => named_ty("Int"),
            ExprKind::Float(_) => named_ty("Float"),
            ExprKind::Bool(_) => named_ty("Bool"),
            ExprKind::Str(_) => named_ty("Text"),
            ExprKind::Ident(s) => {
                if s == "None" {
                    return generic_ty("Option", vec![named_ty("Any")]);
                }
                if let Some(t) = var_types.get(s) {
                    return t.clone();
                }
                if let Some((ename, _)) = self.enum_variants.get(s) {
                    if let Some(ge) = self.generic_enums.get(ename) {
                        return generic_ty(ename, vec![named_ty("Any"); ge.type_params.len()]);
                    }
                    return named_ty(ename);
                }
                named_ty("Any")
            }
            ExprKind::RecordLit { name, fields, .. } => {
                if let Some(rec) = self.generic_records.get(name) {
                    let mut subst = BTreeMap::new();
                    for (fname, fval) in fields {
                        if let Some(fd) = rec.fields.iter().find(|f| f.name == *fname) {
                            let aty = self.infer_expr_ty(fval, var_types);
                            self.unify_type_params(&fd.ty, &aty, &rec.type_params, &mut subst);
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
                named_ty(name)
            }
            ExprKind::List(es) => {
                if let Some(first) = es.first() {
                    generic_ty("List", vec![self.infer_expr_ty(first, var_types)])
                } else {
                    generic_ty("List", vec![named_ty("Any")])
                }
            }
            ExprKind::Tuple(es) => TypeExpr::Tuple(
                es.iter().map(|e| self.infer_expr_ty(e, var_types)).collect(),
                expr.span,
            ),
            ExprKind::TupleIndex { target, index } => {
                let t = self.resolve_alias(&self.infer_expr_ty(target, var_types));
                if let TypeExpr::Tuple(es, _) = t {
                    if let Some(et) = es.get(*index) {
                        return et.clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Range { .. } => generic_ty("Range", vec![named_ty("Int")]),
            ExprKind::Try(inner) => {
                let t = self.resolve_alias(&self.infer_expr_ty(inner, var_types));
                if let TypeExpr::Named { name, args, .. } = t {
                    if (name == "Result" || name == "Option") && !args.is_empty() {
                        return args[0].clone();
                    }
                }
                named_ty("Any")
            }
            ExprKind::Lambda { params, ret_ty, body } => {
                let (exp_params, exp_ret): (Vec<TypeExpr>, Option<TypeExpr>) =
                    match expected.map(|t| self.resolve_alias(t)) {
                        Some(TypeExpr::Fn { params: ep, ret: er, .. }) => (ep, er.map(|r| *r)),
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
                    Some(Box::new(self.infer_expr_ty_expected(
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
            ExprKind::Binary { op: BinOp::Concat, .. } => named_ty("Text"),
            ExprKind::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or | BinOp::Implies,
                ..
            } => named_ty("Bool"),
            ExprKind::Binary { op, left, right } => {
                let lt = self.infer_expr_ty(left, var_types);
                let lbase = self.resolve_alias(&lt);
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
                    if let Some(ret_t) = self.infer_user_op_ret_ty(&lt, mname, Some(right), var_types) {
                        return ret_t;
                    }
                }
                let rt = self.infer_expr_ty(right, var_types);
                if matches!(left.kind, ExprKind::Int(_) | ExprKind::Float(_))
                    && matches!(self.resolve_alias(&rt), TypeExpr::Named { ref name, .. } if ScalarKind::from_name(name).is_some())
                {
                    rt
                } else if matches!(self.resolve_alias(&lt), TypeExpr::Named { ref name, .. } if ScalarKind::from_name(name).is_some())
                {
                    lt
                } else if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod)
                    && (self.is_float_ty(&lt) || self.is_float_ty(&rt))
                {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Unary { op: UnOp::Not, .. } => named_ty("Bool"),
            ExprKind::Unary { op: op @ (UnOp::Neg | UnOp::BitNot), expr: inner } => {
                let it = self.infer_expr_ty(inner, var_types);
                if matches!(op, UnOp::Neg) {
                    if let Some(ret_t) = self.infer_user_op_ret_ty(&it, "neg", None, var_types) {
                        return ret_t;
                    }
                }
                if matches!(self.resolve_alias(&it), TypeExpr::Named { ref name, .. } if ScalarKind::from_name(name).is_some()) {
                    it
                } else if self.is_float_ty(&it) {
                    named_ty("Float")
                } else {
                    named_ty("Int")
                }
            }
            ExprKind::Cast { ty, .. } => ty.clone(),
            ExprKind::TryCast { ty, .. } => {
                generic_ty("Result", vec![ty.clone(), named_ty("Text")])
            }
            ExprKind::Unsafe(b) => {
                let mut local = var_types.clone();
                self.infer_block_ty(b, &mut local)
            }
            ExprKind::ArrayRepeat { value, len } => {
                let et = self.infer_expr_ty(value, var_types);
                TypeExpr::Array {
                    elem: Box::new(et),
                    len: *len,
                    span: expr.span,
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    if let Some((en, _)) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                        if let Some(ge) = self.generic_enums.get(en) {
                            return generic_ty(en, vec![named_ty("Any"); ge.type_params.len()]);
                        }
                        return named_ty(en);
                    }
                }
                let t = self.resolve_alias(&self.infer_expr_ty(target, var_types));
                if let TypeExpr::Named { name: rname, args: rargs, .. } = t {
                    if let Some(rec) = self
                        .records
                        .get(&rname)
                        .or_else(|| self.generic_records.get(&rname))
                    {
                        if let Some(fl) = rec.fields.iter().find(|f| f.name == *field) {
                            if !rec.type_params.is_empty() && !rargs.is_empty() {
                                let mut fsubst = BTreeMap::new();
                                for (tp, ra) in rec.type_params.iter().zip(rargs.iter()) {
                                    fsubst.insert(tp.clone(), ra.clone());
                                }
                                return subst_type(&fl.ty, &fsubst);
                            }
                            return fl.ty.clone();
                        }
                    }
                    if let Some(bf) = self.bitfields.get(&rname) {
                        if bf.fields.iter().any(|f| f.name == *field) {
                            return named_ty(bf.backing.canonical_name());
                        }
                    }
                    if let Some(u) = self.unions.get(&rname) {
                        if let Some(fl) = u.fields.iter().find(|f| f.name == *field) {
                            return fl.ty.clone();
                        }
                    }
                }
                named_ty("Any")
            }
            ExprKind::Index { target, index } => {
                let raw_t = self.infer_expr_ty(target, var_types);
                let t = self.resolve_alias(&raw_t);
                match t {
                    TypeExpr::Array { elem, .. } => *elem,
                    TypeExpr::Named { name, args, .. } if name == "List" && !args.is_empty() => {
                        args[0].clone()
                    }
                    _ => self
                        .infer_user_op_ret_ty(&raw_t, "index", Some(index), var_types)
                        .unwrap_or_else(|| named_ty("Any")),
                }
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Ident(fname) => {
                    if fname == "__cell_get" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ca, .. } =
                            self.resolve_alias(&self.infer_expr_ty(&args[0].value, var_types))
                        {
                            if name == "Cell" && !ca.is_empty() {
                                return ca[0].clone();
                            }
                        }
                    }
                    if fname == "__make_closure" {
                        if let Some(a0) = args.first() {
                            if let ExprKind::Str(csym) = &a0.value.kind {
                                if let Some(sig) = self.fn_sigs.get(csym) {
                                    let ps: Vec<TypeExpr> =
                                        sig.params.iter().skip(1).map(|p| p.ty.clone()).collect();
                                    return TypeExpr::Fn {
                                        params: ps,
                                        ret: sig.ret_ty.clone().map(Box::new),
                                        span: expr.span,
                                    };
                                }
                            }
                        }
                    }
                    if fname == "__call_closure" {
                        if let Some(a0) = args.first() {
                            if let TypeExpr::Fn { ret, .. } =
                                self.resolve_alias(&self.infer_expr_ty(&a0.value, var_types))
                            {
                                return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                            }
                        }
                    }
                    if fname == "__box_dyn" {
                        if let Some(a1) = args.get(1) {
                            if let ExprKind::Str(vsym) = &a1.value.kind {
                                for ((iface, _), sym) in &self.vtable_syms {
                                    if sym == vsym {
                                        return TypeExpr::Dyn {
                                            interface: iface.clone(),
                                            args: vec![],
                                            span: expr.span,
                                        };
                                    }
                                }
                            }
                        }
                    }
                    if let Some(vty) = var_types.get(fname) {
                        if let TypeExpr::Fn { ret, .. } = self.resolve_alias(vty) {
                            return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                        }
                        if let Some(ret_t) = self.infer_callable_obj_ret_ty(vty, callee, args, var_types) {
                            return ret_t;
                        }
                    }
                    if fname == "Ok"
                        && args.len() == 1
                        && !self.fn_overloads.contains_key(fname)
                        && !self.fn_sigs.contains_key(fname)
                    {
                        return generic_ty(
                            "Result",
                            vec![self.infer_expr_ty(&args[0].value, var_types), named_ty("Any")],
                        );
                    }
                    if fname == "Err"
                        && args.len() == 1
                        && !self.fn_overloads.contains_key(fname)
                        && !self.fn_sigs.contains_key(fname)
                    {
                        return generic_ty(
                            "Result",
                            vec![named_ty("Any"), self.infer_expr_ty(&args[0].value, var_types)],
                        );
                    }
                    if fname == "Some"
                        && args.len() == 1
                        && !self.fn_overloads.contains_key(fname)
                        && !self.fn_sigs.contains_key(fname)
                    {
                        return generic_ty("Option", vec![self.infer_expr_ty(&args[0].value, var_types)]);
                    }
                    if fname == "push" && args.len() == 2 {
                        let lt = self.infer_expr_ty(&args[0].value, var_types);
                        if matches!(&lt, TypeExpr::Named { name, args: la, .. } if name == "List" && la.first().is_some_and(|x| x.display_name() != "Any")) {
                            return lt;
                        }
                        return generic_ty("List", vec![self.infer_expr_ty(&args[1].value, var_types)]);
                    }
                    if fname == "list_filled" && args.len() == 2 {
                        return generic_ty("List", vec![self.infer_expr_ty(&args[1].value, var_types)]);
                    }
                    if fname == "list_pop_shrink" && args.len() == 1 {
                        return self.infer_expr_ty(&args[0].value, var_types);
                    }
                    if matches!(
                        fname.as_str(),
                        "__print_int"
                            | "__print_float"
                            | "__print_bool"
                            | "__print_text"
                            | "__print_int_part"
                            | "__print_float_part"
                            | "__print_bool_part"
                            | "__print_text_part"
                    ) || (fname == "print"
                        && !self.has_visible_fn_overload("print", callee.span)
                        && !self.extern_fns.contains_key("print")
                        && !var_types.contains_key("print"))
                    {
                        return named_ty("Unit");
                    }
                    if let Some(resolved) =
                        self.resolve_fn_overload(fname, &[], args, var_types, callee.span)
                    {
                        if let Some(sig) = self.fn_sigs.get(&resolved) {
                            return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                        }
                        if let Some(tmpl) = self.generic_templates.get(&resolved) {
                            if let Some(rt) = &tmpl.ret_ty {
                                let subst = self.infer_generic_subst(tmpl, &[], args, var_types);
                                return subst_type(rt, &subst);
                            }
                        }
                    }
                    if let Some(sig) = self.fn_sigs.get(fname) {
                        return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                    }
                    if let Some(tmpl) = self.generic_templates.get(fname) {
                        if let Some(rt) = &tmpl.ret_ty {
                            let subst = self.infer_generic_subst(tmpl, &[], args, var_types);
                            return subst_type(rt, &subst);
                        }
                    }
                    if let Some((ename, ptys)) = self.enum_variants.get(fname) {
                        return self.infer_enum_ctor_ty(ename, ptys, args, var_types);
                    }
                    if let Some(ef) = self.extern_fns.get(fname) {
                        return ef.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                    }
                    if !var_types.contains_key(fname) && self.is_known_type(fname) {
                        if let Some(mname) =
                            self.resolve_concrete_method(fname, "new", false, &[], args, var_types)
                        {
                            if let Some(sig) = self.fn_sigs.get(&mname) {
                                return sig.ret_ty.clone().unwrap_or_else(|| named_ty(fname));
                            }
                            if let Some(tmpl) = self.generic_templates.get(&mname) {
                                if let Some(rt) = &tmpl.ret_ty {
                                    let subst = self.infer_generic_subst(tmpl, &[], args, var_types);
                                    return subst_type(rt, &subst);
                                }
                            }
                        }
                    }
                    if (fname == "ptr_of" || fname == "mut_ptr_of") && args.len() == 1 {
                        let raw_inner = self.infer_expr_ty(&args[0].value, var_types);
                        let inner = match self.resolve_alias(&raw_inner) {
                            TypeExpr::Array { elem, .. } => *elem,
                            _ => raw_inner,
                        };
                        let pname = if fname == "mut_ptr_of" { "MutPtr" } else { "Ptr" };
                        return generic_ty(pname, vec![inner]);
                    }
                    if (fname == "ptr_add" || fname == "__ptr_add") && !args.is_empty() {
                        return self.infer_expr_ty(&args[0].value, var_types);
                    }
                    if (fname == "ptr_read" || fname == "volatile_read") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: pa, .. } =
                            self.resolve_alias(&self.infer_expr_ty(&args[0].value, var_types))
                        {
                            if (name == "Ptr" || name == "MutPtr") && !pa.is_empty() {
                                return pa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if fname == "mutex_new" || fname == "__mutex_new" {
                        return generic_ty(
                            "Mutex",
                            vec![args
                                .first()
                                .map(|a| self.infer_expr_ty(&a.value, var_types))
                                .unwrap_or_else(|| named_ty("Any"))],
                        );
                    }
                    if fname == "weak_new" {
                        return generic_ty(
                            "Weak",
                            vec![args
                                .first()
                                .map(|a| self.infer_expr_ty(&a.value, var_types))
                                .unwrap_or_else(|| named_ty("Any"))],
                        );
                    }
                    if fname == "weak_upgrade" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: wa, .. } =
                            self.resolve_alias(&self.infer_expr_ty(&args[0].value, var_types))
                        {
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
                        return generic_ty(
                            "Future",
                            vec![self.infer_expr_ty(&args[0].value, var_types)],
                        );
                    }
                    if fname == "future_poll" && args.len() == 1 {
                        return named_ty("Bool");
                    }
                    if fname == "future_wait_hint" && args.len() == 1 {
                        return named_ty("Int");
                    }
                    if fname == "future_result" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: fa, .. } =
                            self.resolve_alias(&self.infer_expr_ty(&args[0].value, var_types))
                        {
                            if name == "Future" && !fa.is_empty() {
                                return fa[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if fname == "c_fn_ptr" && args.len() == 1 {
                        return generic_ty("Ptr", vec![named_ty("CVoid")]);
                    }
                    if fname == "mutex_get" && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ma, .. } =
                            self.resolve_alias(&self.infer_expr_ty(&args[0].value, var_types))
                        {
                            if name == "Mutex" && !ma.is_empty() {
                                return ma[0].clone();
                            }
                        }
                        return named_ty("Any");
                    }
                    if (fname == "chan_recv" || fname == "chan_try_recv") && args.len() == 1 {
                        if let TypeExpr::Named { name, args: ca, .. } =
                            self.resolve_alias(&self.infer_expr_ty(&args[0].value, var_types))
                        {
                            if name == "Channel" && !ca.is_empty() {
                                return generic_ty("Option", vec![ca[0].clone()]);
                            }
                        }
                        return generic_ty("Option", vec![named_ty("Any")]);
                    }
                    if matches!(fname.as_str(), "int_to_float" | "parse_float" | "simd_f64x4_lane" | "simd_f64x4_reduce_sum" | "simd_f64x4_dot") {
                        return named_ty("Float");
                    }
                    if matches!(fname.as_str(), "parse_f32" | "simd_f32x4_lane" | "simd_f32x4_reduce_sum" | "simd_f32x4_dot" | "simd_f32x8_lane" | "simd_f32x8_reduce_sum" | "simd_f32x8_dot") {
                        return named_ty("Float32");
                    }
                    if matches!(
                        fname.as_str(),
                        "simd_u8x16_reduce_sum"
                            | "simd_u8x16_cmpeq_mask"
                            | "simd_u8x16_cmpeq_vec_mask"
                            | "simd_u8x16_cmplt_mask"
                            | "simd_bytes_cmpeq_mask16"
                            | "simd_bytes_cmplt_mask16"
                            | "simd_bytes_cmpgt_mask16"
                            | "simd_i64x4_lane"
                            | "simd_i64x4_reduce_sum"
                    ) {
                        return named_ty("Int");
                    }
                    if matches!(fname.as_str(), "bytes_get" | "slice_get" | "simd_u8x16_lane") {
                        return named_ty("UInt8");
                    }
                    if matches!(fname.as_str(), "bswap16" | "bytes_read_u16_le" | "bytes_read_u16_be") {
                        return named_ty("UInt16");
                    }
                    if matches!(fname.as_str(), "bswap32" | "bytes_read_u32_le" | "bytes_read_u32_be") {
                        return named_ty("UInt32");
                    }
                    if matches!(fname.as_str(), "bswap64" | "rotl64" | "rotr64" | "bytes_read_u64_le" | "bytes_read_u64_be") {
                        return named_ty("UInt64");
                    }
                    if matches!(fname.as_str(), "simd_i32x4_lane" | "simd_i32x4_reduce_sum") {
                        return named_ty("Int32");
                    }
                    if matches!(
                        fname.as_str(),
                        "bytes_new"
                            | "bytes_filled"
                            | "bytes_set"
                            | "bytes_push"
                            | "bytes_write_u16_le"
                            | "bytes_write_u16_be"
                            | "bytes_write_u32_le"
                            | "bytes_write_u32_be"
                            | "bytes_write_u64_le"
                            | "bytes_write_u64_be"
                            | "text_to_bytes"
                            | "net_read"
                    ) {
                        return named_ty("Bytes");
                    }
                    if fname == "bytes_slice" {
                        return named_ty("BytesSlice");
                    }
                    if fname == "atomic_new" {
                        return named_ty("AtomicInt");
                    }
                    if matches!(fname.as_str(), "bytes_ptr" | "text_cstr_ptr") {
                        return generic_ty("Ptr", vec![named_ty("UInt8")]);
                    }
                    if matches!(fname.as_str(), "raw_alloc" | "raw_memcpy" | "raw_memset") {
                        return generic_ty("MutPtr", vec![named_ty("UInt8")]);
                    }
                    if fname.starts_with("simd_f32x4_") {
                        return named_ty("Float32x4");
                    }
                    if fname.starts_with("simd_f32x8_") {
                        return named_ty("Float32x8");
                    }
                    if fname.starts_with("simd_f64x4_") {
                        return named_ty("Float64x4");
                    }
                    if fname.starts_with("simd_i32x4_") {
                        return named_ty("Int32x4");
                    }
                    if fname.starts_with("simd_i64x4_") {
                        return named_ty("Int64x4");
                    }
                    if fname.starts_with("simd_u8x16_") {
                        return named_ty("UInt8x16");
                    }
                    if matches!(
                        fname.as_str(),
                        "str_slice"
                            | "byte_to_text"
                            | "str_concat"
                            | "buf_finish"
                            | "float_to_text"
                            | "f32_to_text"
                            | "bytes_to_text"
                            | "cstr_to_text"
                            | "sys_read_line"
                            | "sys_env"
                            | "sys_cwd"
                            | "sys_read_file"
                            | "sys_exec"
                            | "sys_http_sse_next_line"
                            | "sys_http_sse_error"
                    ) {
                        return named_ty("Text");
                    }
                    if matches!(
                        fname.as_str(),
                        "float_is_nan"
                            | "is_finite"
                            | "ptr_is_null"
                            | "atomic_cas"
                            | "chan_send"
                            | "net_set_nonblocking"
                            | "sys_is_eof"
                            | "sys_file_ok"
                            | "sys_write_file"
                            | "sys_http_sse_eof"
                    ) {
                        return named_ty("Bool");
                    }
                    named_ty("Int")
                }
                ExprKind::GenericInst { expr: inner, type_args } => {
                    if let ExprKind::Ident(fname) = &inner.kind {
                        if (fname == "chan_new" || fname == "chan_bounded") && type_args.len() == 1 {
                            return generic_ty("Channel", vec![type_args[0].clone()]);
                        }
                        if fname == "refine_cast" && type_args.len() == 1 && args.len() == 1 {
                            let dst_ty = &type_args[0];
                            let src_ty = self.infer_expr_ty(&args[0].value, var_types);
                            if self.is_refinement_cast_infallible(&src_ty, dst_ty, expr.span) {
                                return dst_ty.clone();
                            }
                            return generic_ty("Result", vec![dst_ty.clone(), named_ty("Text")]);
                        }
                        if let Some(resolved) =
                            self.resolve_fn_overload(fname, type_args, args, var_types, inner.span)
                        {
                            if let Some(tmpl) = self.generic_templates.get(&resolved) {
                                if let Some(rt) = &tmpl.ret_ty {
                                    let subst = self.infer_generic_subst(tmpl, type_args, args, var_types);
                                    return subst_type(rt, &subst);
                                }
                            }
                            if let Some(sig) = self.fn_sigs.get(&resolved) {
                                return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                            }
                        } else if let Some(tmpl) = self.generic_templates.get(fname) {
                            if let Some(rt) = &tmpl.ret_ty {
                                let subst = self.infer_generic_subst(tmpl, type_args, args, var_types);
                                return subst_type(rt, &subst);
                            }
                        } else if !var_types.contains_key(fname) && self.is_known_type(fname) {
                            if let Some(mname) = self.resolve_concrete_method(
                                fname, "new", false, type_args, args, var_types,
                            ) {
                                if let Some(tmpl) = self.generic_templates.get(&mname) {
                                    if let Some(rt) = &tmpl.ret_ty {
                                        let subst = self.infer_generic_subst(tmpl, type_args, args, var_types);
                                        return subst_type(rt, &subst);
                                    }
                                }
                                if let Some(sig) = self.fn_sigs.get(&mname) {
                                    return sig.ret_ty.clone().unwrap_or_else(|| generic_ty(fname, type_args.clone()));
                                }
                            }
                        }
                    } else if let ExprKind::Field { target, field } = &inner.kind {
                        if let ExprKind::Ident(tname) = &target.kind {
                            if !var_types.contains_key(tname) && self.is_known_type(tname) {
                                if let Some(mname) = self.resolve_concrete_method(
                                    tname, field, false, type_args, args, var_types,
                                ) {
                                    if let Some(tmpl) = self.generic_templates.get(&mname) {
                                        if let Some(rt) = &tmpl.ret_ty {
                                            let subst = self.infer_generic_subst(tmpl, type_args, args, var_types);
                                            return subst_type(rt, &subst);
                                        }
                                    }
                                    if let Some(sig) = self.fn_sigs.get(&mname) {
                                        return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                                    }
                                }
                            }
                        }
                        let rty = self.infer_expr_ty(target, var_types);
                        let rbase = self.resolve_alias(&rty);
                        if let TypeExpr::Named { name, args: rargs, .. } = &rbase {
                            let lookup_name = if let TypeExpr::Named { name: orig, .. } = &rty {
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
                                if let Some(tmpl) = self.generic_templates.get(&mname) {
                                    if let Some(rt) = &tmpl.ret_ty {
                                        let mut explicit_targs = rargs.clone();
                                        explicit_targs.extend(type_args.iter().cloned());
                                        let mut full_args = Vec::with_capacity(args.len() + 1);
                                        full_args.push(CallArg {
                                            name: None,
                                            value: (**target).clone(),
                                        });
                                        full_args.extend(args.iter().cloned());
                                        let subst = self.infer_generic_subst(
                                            tmpl,
                                            &explicit_targs,
                                            &full_args,
                                            var_types,
                                        );
                                        return subst_type(rt, &subst);
                                    }
                                }
                                if let Some(sig) = self.fn_sigs.get(&mname) {
                                    return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                                }
                            }
                        }
                    }
                    named_ty("Any")
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::GenericInst { expr: inner, type_args } = &target.kind {
                        if let ExprKind::Ident(tname) = &inner.kind {
                            if !var_types.contains_key(tname) && self.is_known_type(tname) {
                                if let Some(mname) = self.resolve_concrete_method(
                                    tname, field, false, type_args, args, var_types,
                                ) {
                                    if let Some(tmpl) = self.generic_templates.get(&mname) {
                                        if let Some(rt) = &tmpl.ret_ty {
                                            let subst = self.infer_generic_subst(tmpl, type_args, args, var_types);
                                            return subst_type(rt, &subst);
                                        }
                                    }
                                    if let Some(sig) = self.fn_sigs.get(&mname) {
                                        return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                                    }
                                }
                            }
                        }
                    }
                    if field == "parse" {
                        if let ExprKind::Ident(rname) = &target.kind {
                            if self.records.contains_key(rname)
                                && !self.has_concrete_method(rname, "parse")
                            {
                                return generic_ty("Result", vec![named_ty(rname), named_ty("Int")]);
                            }
                        }
                    }
                    if let ExprKind::Ident(ename) = &target.kind {
                        if let Some((en, ptys)) = self.enum_variants.get(&format!("{}.{}", ename, field)) {
                            return self.infer_enum_ctor_ty(en, ptys, args, var_types);
                        }
                        if !var_types.contains_key(ename) && self.is_known_type(ename) {
                            if let Some(mname) = self.resolve_concrete_method(
                                ename, field, false, &[], args, var_types,
                            ) {
                                if let Some(sig) = self.fn_sigs.get(&mname) {
                                    return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                                }
                                if let Some(tmpl) = self.generic_templates.get(&mname) {
                                    if let Some(rt) = &tmpl.ret_ty {
                                        let subst = self.infer_generic_subst(tmpl, &[], args, var_types);
                                        return subst_type(rt, &subst);
                                    }
                                }
                            }
                        }
                    }
                    let rty = self.infer_expr_ty(target, var_types);
                    let rbase = self.resolve_alias(&rty);
                    match &rbase {
                        TypeExpr::Dyn { interface, .. } => {
                            if let Some(layout) = self.dyn_interfaces.get(interface) {
                                if let Some(dm) = layout.methods.iter().find(|m| m.name == *field) {
                                    return dm.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                                }
                            }
                        }
                        TypeExpr::Named { name, args: rargs, .. } => {
                            let lookup_name = if let TypeExpr::Named { name: orig, .. } = &rty {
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
                                if let Some(sig) = self.fn_sigs.get(&mname) {
                                    return sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any"));
                                }
                                if let Some(tmpl) = self.generic_templates.get(&mname) {
                                    if let Some(rt) = &tmpl.ret_ty {
                                        let mut full_args = Vec::with_capacity(args.len() + 1);
                                        full_args.push(CallArg {
                                            name: None,
                                            value: (**target).clone(),
                                        });
                                        full_args.extend(args.iter().cloned());
                                        let subst = self.infer_generic_subst(tmpl, rargs, &full_args, var_types);
                                        return subst_type(rt, &subst);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    let raw_fty = self.infer_expr_ty(callee, var_types);
                    if let TypeExpr::Fn { ret, .. } = self.resolve_alias(&raw_fty) {
                        return ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"));
                    }
                    if let Some(ret_t) = self.infer_callable_obj_ret_ty(&raw_fty, callee, args, var_types) {
                        return ret_t;
                    }
                    named_ty("Any")
                }
                _ => {
                    let raw_cty = self.infer_expr_ty(callee, var_types);
                    if let TypeExpr::Fn { ret, .. } = self.resolve_alias(&raw_cty) {
                        ret.map(|r| *r).unwrap_or_else(|| named_ty("Any"))
                    } else if let Some(ret_t) = self.infer_callable_obj_ret_ty(&raw_cty, callee, args, var_types) {
                        ret_t
                    } else {
                        named_ty("Any")
                    }
                }
            },
            ExprKind::If { then_block, else_branch, .. } => {
                let mut local = var_types.clone();
                let t = self.infer_block_ty(then_block, &mut local);
                if t.display_name() != "Any" {
                    return t;
                }
                if let Some(eb) = else_branch {
                    return self.infer_expr_ty_expected(eb, expected, var_types);
                }
                named_ty("Any")
            }
            ExprKind::Match { scrutinee, arms } => {
                let st = self.infer_expr_ty(scrutinee, var_types);
                for arm in arms {
                    let mut av = var_types.clone();
                    self.bind_arm_vars(&st, arm, &mut av);
                    let t = self.infer_expr_ty_expected(&arm.body, expected, &av);
                    if t.display_name() != "Any" {
                        return t;
                    }
                }
                named_ty("Any")
            }
            ExprKind::Block(b) => {
                let mut local = var_types.clone();
                self.infer_block_ty(b, &mut local)
            }
            ExprKind::Await(inner) => self.infer_expr_ty(inner, var_types),
            _ => named_ty("Any"),
        }
    }

    pub(super) fn infer_enum_ctor_ty(
        &self,
        ename: &str,
        ptys: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> TypeExpr {
        if let Some(ge) = self.generic_enums.get(ename) {
            let mut subst = BTreeMap::new();
            for (pty, a) in ptys.iter().zip(args.iter()) {
                let aty = self.infer_expr_ty(&a.value, var_types);
                self.unify_type_params(pty, &aty, &ge.type_params, &mut subst);
            }
            let targs: Vec<TypeExpr> = ge
                .type_params
                .iter()
                .map(|tp| subst.get(tp).cloned().unwrap_or_else(|| named_ty("Any")))
                .collect();
            return generic_ty(ename, targs);
        }
        named_ty(ename)
    }

    pub(super) fn infer_block_ty(&self, blk: &Block, var_types: &mut BTreeMap<String, TypeExpr>) -> TypeExpr {
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, ty, value, .. } => {
                    let t = ty
                        .clone()
                        .unwrap_or_else(|| self.infer_expr_ty(value, var_types));
                    var_types.insert(name.clone(), t);
                }
                Stmt::LetTuple { names, ty, value, .. } => {
                    let t = ty
                        .clone()
                        .unwrap_or_else(|| self.infer_expr_ty(value, var_types));
                    if let TypeExpr::Tuple(es, _) = self.resolve_alias(&t) {
                        for (i, n) in names.iter().enumerate() {
                            if n != "_" {
                                let et = es.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                                var_types.insert(n.clone(), et);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        blk.tail
            .as_deref()
            .map(|t| self.infer_expr_ty(t, var_types))
            .unwrap_or_else(|| named_ty("Any"))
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
        if let Some((ename, ptys)) = self
            .enum_variants
            .get(variant_name)
            .or_else(|| self.enum_variants.get(short))
        {
            if let Some(ge) = self.generic_enums.get(ename) {
                if let TypeExpr::Named { args, .. } = scrutinee_base {
                    if !args.is_empty() {
                        let mut subst = BTreeMap::new();
                        for (tp, ta) in ge.type_params.iter().zip(args.iter()) {
                            subst.insert(tp.clone(), ta.clone());
                        }
                        return ptys.iter().map(|t| subst_type(t, &subst)).collect();
                    }
                }
            }
            return ptys.clone();
        }
        Vec::new()
    }

    pub(super) fn bind_pattern_vars(&self, scrutinee_ty: &TypeExpr, pat: &Pattern, vars: &mut BTreeMap<String, TypeExpr>) {
        let base = self.resolve_alias(scrutinee_ty);
        match pat {
            Pattern::Ident(name, _) if name != "_" => {
                vars.insert(name.clone(), scrutinee_ty.clone());
            }
            Pattern::Tuple(pats, _) => {
                if let TypeExpr::Tuple(elems, _) = &base {
                    for (i, sp) in pats.iter().enumerate() {
                        let ety = elems.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                        self.bind_pattern_vars(&ety, sp, vars);
                    }
                } else {
                    for sp in pats {
                        self.bind_pattern_vars(&named_ty("Any"), sp, vars);
                    }
                }
            }
            Pattern::Variant { name, binding: Some(bn), .. } if bn != "_" => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                let bty = ptys.into_iter().next().unwrap_or_else(|| named_ty("Any"));
                vars.insert(bn.clone(), bty);
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (i, sp) in patterns.iter().enumerate() {
                    let pty = ptys.get(i).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.bind_pattern_vars(&pty, sp, vars);
                }
            }
            _ => {}
        }
    }

    pub(super) fn bind_arm_vars(&self, scrutinee_ty: &TypeExpr, arm: &MatchArm, vars: &mut BTreeMap<String, TypeExpr>) {
        for p in &arm.patterns {
            self.bind_pattern_vars(scrutinee_ty, p, vars);
        }
    }

    pub(super) fn has_concrete_method(&self, ty_name: &str, method: &str) -> bool {
        self.inherent_methods
            .get(&(ty_name.to_string(), method.to_string()))
            .is_some_and(|v| !v.is_empty())
            || self
                .impl_methods
                .get(&(ty_name.to_string(), method.to_string()))
                .is_some_and(|v| !v.is_empty())
    }

    pub(super) fn type_contains_tparam(ty: &TypeExpr, tparams: &BTreeSet<&str>) -> bool {
        if tparams.is_empty() {
            return false;
        }
        match ty {
            TypeExpr::Named { name, args, .. } => {
                tparams.contains(name.as_str())
                    || args.iter().any(|a| Self::type_contains_tparam(a, tparams))
            }
            TypeExpr::Tuple(es, _) => es.iter().any(|e| Self::type_contains_tparam(e, tparams)),
            TypeExpr::Fn { params, ret, .. } => {
                params.iter().any(|p| Self::type_contains_tparam(p, tparams))
                    || ret
                        .as_deref()
                        .is_some_and(|r| Self::type_contains_tparam(r, tparams))
            }
            TypeExpr::Array { elem, .. } => Self::type_contains_tparam(elem, tparams),
            TypeExpr::Dyn { .. } => false,
        }
    }

    pub(super) fn erased_types_compatible(&self, pty: &TypeExpr, aty: &TypeExpr, arg_expr: &Expr) -> bool {
        let pb = self.resolve_alias(pty);
        let ab = self.resolve_alias(aty);
        match (&pb, &ab) {
            (TypeExpr::Named { name: pn, .. }, _) if pn == "Any" => true,
            (_, TypeExpr::Named { name: an, .. }) if an == "Any" => true,
            (TypeExpr::Dyn { interface: iname, .. }, TypeExpr::Named { name: an, .. }) => {
                self.vtable_syms.contains_key(&(iname.clone(), an.clone()))
            }
            (TypeExpr::Named { name: pn, args: pa, .. }, TypeExpr::Named { name: an, args: aa, .. }) => {
                if pn == an && pa.len() == aa.len() {
                    return pa
                        .iter()
                        .zip(aa.iter())
                        .all(|(p, a)| self.erased_types_compatible(p, a, arg_expr));
                }
                if let Some(pk) = ScalarKind::from_name(pn) {
                    if let Some(ak) = ScalarKind::from_name(an) {
                        if pk.is_int() && ak.is_int() {
                            return matches!(arg_expr.kind, ExprKind::Int(_))
                                || pk.canonical_name() == ak.canonical_name()
                                || (an == "Int" || pn == "Int");
                        }
                        if pk.is_float() && ak.is_float() {
                            return matches!(arg_expr.kind, ExprKind::Float(_))
                                || pk.canonical_name() == ak.canonical_name();
                        }
                    }
                }
                false
            }
            (TypeExpr::Tuple(ps, _), TypeExpr::Tuple(as_, _)) if ps.len() == as_.len() => ps
                .iter()
                .zip(as_.iter())
                .all(|(p, a)| self.erased_types_compatible(p, a, arg_expr)),
            (TypeExpr::Array { elem: pe, len: pl, .. }, TypeExpr::Array { elem: ae, len: al, .. }) => {
                pl == al && self.erased_types_compatible(pe, ae, arg_expr)
            }
            (TypeExpr::Fn { params: pp, .. }, TypeExpr::Fn { params: ap, .. }) => {
                pp.len() == ap.len()
            }
            _ => false,
        }
    }

    pub(super) fn score_overload_arg(
        &self,
        pty: &TypeExpr,
        aty: &TypeExpr,
        arg_expr: &Expr,
        tparam_set: &BTreeSet<&str>,
    ) -> Option<u8> {
        let a_key = erased_type_key(aty, &self.type_aliases);
        let p_key = erased_type_key(pty, &self.type_aliases);
        if a_key == "Any" || p_key == "Any" {
            return Some(1);
        }
        if !Self::type_contains_tparam(pty, tparam_set) {
            if p_key == a_key {
                return Some(2);
            }
            if self.erased_types_compatible(pty, aty, arg_expr) {
                return Some(1);
            }
            return None;
        }
        // Generic parameter type
        let pb = self.resolve_alias(pty);
        let ab = self.resolve_alias(aty);
        match (&pb, &ab) {
            (TypeExpr::Named { name, args, .. }, _)
                if args.is_empty() && tparam_set.contains(name.as_str()) =>
            {
                Some(0)
            }
            (
                TypeExpr::Named { name: pn, args: pa, .. },
                TypeExpr::Named { name: an, args: aa, .. },
            ) if pn == an && pa.len() == aa.len() => {
                for (p_sub, a_sub) in pa.iter().zip(aa.iter()) {
                    if !Self::type_contains_tparam(p_sub, tparam_set)
                        && erased_type_key(p_sub, &self.type_aliases)
                            != erased_type_key(a_sub, &self.type_aliases)
                        && !self.erased_types_compatible(p_sub, a_sub, arg_expr)
                    {
                        return None;
                    }
                }
                Some(1)
            }
            (TypeExpr::Tuple(ps, _), TypeExpr::Tuple(as_, _)) if ps.len() == as_.len() => Some(1),
            (TypeExpr::Fn { params: pp, .. }, TypeExpr::Fn { params: ap, .. })
                if pp.len() == ap.len() =>
            {
                Some(1)
            }
            _ => None,
        }
    }

    pub(super) fn candidate_overload_scores(
        &self,
        decl: &FnDecl,
        skip_first_self: bool,
        explicit_type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<Vec<u8>> {
        if skip_first_self && !decl.params.first().is_some_and(|p| p.name == "self") {
            return None;
        }
        if !explicit_type_args.is_empty() && explicit_type_args.len() > decl.type_params.len() {
            return None;
        }
        let params: &[ParamDecl] = if skip_first_self {
            &decl.params[1..]
        } else {
            &decl.params[..]
        };
        let has_var = params.last().is_some_and(|p| p.is_variadic);
        let fixed_n = if has_var { params.len() - 1 } else { params.len() };
        if !has_var && args.len() > params.len() {
            return None;
        }
        let mut bound: Vec<Option<usize>> = vec![None; fixed_n];
        let mut var_arg_indices: Vec<usize> = Vec::new();
        let mut seen_named = false;
        let mut next_pos = 0usize;
        for (ai, arg) in args.iter().enumerate() {
            if let Some(aname) = &arg.name {
                seen_named = true;
                let pi = params[..fixed_n].iter().position(|p| p.name == *aname)?;
                if bound[pi].is_some() {
                    return None;
                }
                bound[pi] = Some(ai);
            } else {
                if seen_named {
                    return None;
                }
                if next_pos < fixed_n {
                    if bound[next_pos].is_some() {
                        return None;
                    }
                    bound[next_pos] = Some(ai);
                    next_pos += 1;
                } else if has_var {
                    var_arg_indices.push(ai);
                } else {
                    return None;
                }
            }
        }
        for (pi, p) in params[..fixed_n].iter().enumerate() {
            if bound[pi].is_none() && p.default.is_none() {
                return None;
            }
        }
        let tparam_set: BTreeSet<&str> = decl.type_params.iter().map(|s| s.as_str()).collect();
        let mut scores = vec![0u8; args.len() + 1];
        for (pi, opt_ai) in bound.iter().enumerate() {
            if let Some(ai) = *opt_ai {
                let aty = self.infer_expr_ty(&args[ai].value, var_types);
                let sc = self.score_overload_arg(
                    &params[pi].ty,
                    &aty,
                    &args[ai].value,
                    &tparam_set,
                )?;
                scores[ai] = sc;
            }
        }
        if has_var {
            let var_elem_ty = &params[fixed_n].ty;
            for ai in var_arg_indices {
                let aty = self.infer_expr_ty(&args[ai].value, var_types);
                let sc = self.score_overload_arg(var_elem_ty, &aty, &args[ai].value, &tparam_set)?;
                scores[ai] = sc;
            }
        }
        // Non-variadic exact match strictly dominates variadic match!
        scores[args.len()] = if has_var { 0 } else { 1 };
        Some(scores)
    }

    pub(super) fn pick_best_overload(
        &self,
        candidates: &[String],
        skip_first_self: bool,
        explicit_type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<String> {
        if candidates.is_empty() {
            return None;
        }
        if candidates.len() == 1 {
            return Some(candidates[0].clone());
        }
        let mut matches: Vec<(&String, Vec<u8>)> = Vec::new();
        for cname in candidates {
            let Some(decl) = self
                .fn_sigs
                .get(cname)
                .or_else(|| self.generic_templates.get(cname))
            else {
                continue;
            };
            if let Some(sc) =
                self.candidate_overload_scores(decl, skip_first_self, explicit_type_args, args, var_types)
            {
                matches.push((cname, sc));
            }
        }
        if matches.is_empty() {
            return None;
        }
        if matches.len() == 1 {
            return Some(matches[0].0.clone());
        }
        // Rank dominance: find candidate whose score vector >= every other in all positions and > in at least one
        for (i, (cname, si)) in matches.iter().enumerate() {
            let dominates_all = matches.iter().enumerate().all(|(j, (_, sj))| {
                if i == j {
                    return true;
                }
                si.iter().zip(sj.iter()).all(|(a, b)| a >= b)
                    && si.iter().zip(sj.iter()).any(|(a, b)| a > b)
            });
            if dominates_all {
                return Some((*cname).clone());
            }
        }
        // Tie-break fallback by highest total score (checker has already rejected truly ambiguous calls)
        matches
            .into_iter()
            .max_by_key(|(_, sc)| sc.iter().map(|&v| v as usize).sum::<usize>())
            .map(|(c, _)| c.clone())
    }

    pub(super) fn resolve_fn_overload(
        &self,
        fname: &str,
        explicit_type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
        callee_span: Span,
    ) -> Option<String> {
        let cands = self.fn_overloads.get(fname)?;
        let visible: Vec<String> = cands
            .iter()
            .filter(|cname| {
                let def_fid = self
                    .fn_sigs
                    .get(*cname)
                    .or_else(|| self.generic_templates.get(*cname))
                    .map(|d| d.span.file_id)
                    .unwrap_or(0);
                self.is_fn_visible(fname, def_fid, callee_span)
            })
            .cloned()
            .collect();
        if visible.is_empty() {
            return None;
        }
        self.pick_best_overload(&visible, false, explicit_type_args, args, var_types)
    }

    pub(super) fn resolve_concrete_method(
        &self,
        ty_name: &str,
        method: &str,
        has_self: bool,
        explicit_type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<String> {
        if let Some(cands) = self
            .inherent_methods
            .get(&(ty_name.to_string(), method.to_string()))
        {
            if let Some(best) =
                self.pick_best_overload(cands, has_self, explicit_type_args, args, var_types)
            {
                return Some(best);
            }
        }
        if let Some(list) = self.impl_methods.get(&(ty_name.to_string(), method.to_string())) {
            if let Some((_, m)) = list.first() {
                return Some(m.clone());
            }
        }
        None
    }

    pub(super) fn resolve_assoc_for_type(
        &self,
        concrete_ty: &TypeExpr,
        assoc: &str,
        depth: usize,
    ) -> Option<TypeExpr> {
        if depth > 8 {
            return None;
        }
        let base = self.resolve_alias(concrete_ty);
        let TypeExpr::Named { name, args, .. } = &base else {
            return None;
        };
        let (impl_tps, raw_aty) = self.impl_assoc_types.get(&(name.clone(), assoc.to_string()))?;
        if impl_tps.is_empty() {
            return Some(raw_aty.clone());
        }
        let mut local_subst = BTreeMap::new();
        for (tp, ta) in impl_tps.iter().zip(args.iter()) {
            local_subst.insert(tp.clone(), ta.clone());
        }
        self.expand_assoc_projections_depth(&mut local_subst, depth + 1);
        Some(subst_type(raw_aty, &local_subst))
    }

    pub(super) fn expand_assoc_projections(&self, subst: &mut BTreeMap<String, TypeExpr>) {
        self.expand_assoc_projections_depth(subst, 0);
    }

    pub(super) fn expand_assoc_projections_depth(&self, subst: &mut BTreeMap<String, TypeExpr>, depth: usize) {
        if depth > 8 {
            return;
        }
        let base_bindings: Vec<(String, TypeExpr)> = subst
            .iter()
            .filter(|(k, _)| !k.contains('.'))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let assoc_names: Vec<String> = self
            .impl_assoc_types
            .keys()
            .map(|(_, a)| a.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for (tp, concrete_ty) in base_bindings {
            for assoc in &assoc_names {
                if let Some(resolved) = self.resolve_assoc_for_type(&concrete_ty, assoc, depth + 1)
                {
                    subst.insert(format!("{tp}.{assoc}"), resolved);
                }
            }
        }
    }

    pub(super) fn infer_callable_obj_ret_ty(
        &self,
        recv_ty: &TypeExpr,
        recv_expr: &Expr,
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<TypeExpr> {
        let rbase = self.resolve_alias(recv_ty);
        match &rbase {
            TypeExpr::Dyn { interface, .. } => {
                let layout = self.dyn_interfaces.get(interface)?;
                let dm = layout.methods.iter().find(|m| m.name == "call")?;
                Some(dm.ret_ty.clone().unwrap_or_else(|| named_ty("Any")))
            }
            TypeExpr::Named { name, args: rargs, .. } => {
                let lookup_name = if let TypeExpr::Named { name: orig, .. } = recv_ty {
                    if self.has_concrete_method(orig, "call") {
                        orig.clone()
                    } else {
                        name.clone()
                    }
                } else {
                    name.clone()
                };
                let mname = self.resolve_concrete_method(
                    &lookup_name,
                    "call",
                    true,
                    &[],
                    args,
                    var_types,
                )?;
                if let Some(sig) = self.fn_sigs.get(&mname) {
                    return Some(sig.ret_ty.clone().unwrap_or_else(|| named_ty("Any")));
                }
                if let Some(tmpl) = self.generic_templates.get(&mname) {
                    if let Some(rt) = &tmpl.ret_ty {
                        let mut full_args = Vec::with_capacity(args.len() + 1);
                        full_args.push(CallArg {
                            name: None,
                            value: recv_expr.clone(),
                        });
                        full_args.extend(args.iter().cloned());
                        let subst = self.infer_generic_subst(tmpl, rargs, &full_args, var_types);
                        return Some(subst_type(rt, &subst));
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(super) fn infer_generic_subst(
        &self,
        tmpl: &FnDecl,
        explicit_type_args: &[TypeExpr],
        args: &[CallArg],
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> BTreeMap<String, TypeExpr> {
        let mut subst = BTreeMap::new();
        for (tp, ta) in tmpl.type_params.iter().zip(explicit_type_args.iter()) {
            if ta.display_name() != "Any" {
                subst.insert(tp.clone(), ta.clone());
            }
        }
        let resolved_slots = resolve_call_args_best_effort(&tmpl.params, args);
        // Pass 1: non-lambda arguments
        for (p, opt_ra) in tmpl.params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            if !matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let aty = self.infer_expr_ty(&a.value, var_types);
                self.unify_type_params(&p.ty, &aty, &tmpl.type_params, &mut subst);
            }
        }
        // Expand associated type projections BEFORE lambda unification so unannotated lambdas get concrete `I.Item`!
        self.expand_assoc_projections(&mut subst);
        // Pass 2: lambda arguments (using expected fn type with Pass-1 substitutions!)
        for (p, opt_ra) in tmpl.params.iter().zip(resolved_slots.iter()) {
            let Some(ra) = opt_ra else { continue; };
            let a = &ra.arg;
            if matches!(a.value.kind, ExprKind::Lambda { .. }) {
                let expected_pty = subst_type(&p.ty, &subst);
                let aty = self.infer_expr_ty_expected(&a.value, Some(&expected_pty), var_types);
                self.unify_type_params(&p.ty, &aty, &tmpl.type_params, &mut subst);
            }
        }
        self.expand_assoc_projections(&mut subst);
        subst
    }

    pub(super) fn unify_type_params(
        &self,
        pat: &TypeExpr,
        actual: &TypeExpr,
        type_params: &[String],
        subst: &mut BTreeMap<String, TypeExpr>,
    ) {
        let mut act = self.resolve_alias(actual);
        if let TypeExpr::Named { name, args, version, span } = &act {
            if let Some(rec) = self.generic_records.get(name) {
                if !rec.type_params.is_empty()
                    && (args.len() < rec.type_params.len()
                        || args.iter().any(|a| a.as_named_arg().is_some()))
                {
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
                    act = TypeExpr::Named {
                        name: name.clone(),
                        version: version.clone(),
                        args: filled,
                        span: *span,
                    };
                }
            }
        }
        let pat_res = match pat {
            TypeExpr::Named { name, args, .. } if args.is_empty() && type_params.contains(name) => {
                pat.clone()
            }
            _ => self.resolve_alias(pat),
        };
        match (&pat_res, &act) {
            (TypeExpr::Named { name, args, .. }, _) if args.is_empty() && type_params.contains(name) => {
                if act.display_name() != "Any" {
                    subst.entry(name.clone()).or_insert_with(|| act.clone());
                }
            }
            (
                TypeExpr::Named { name: pn, args: pa, .. },
                TypeExpr::Named { name: an, args: aa, .. },
            ) if pn == an && pa.len() == aa.len() => {
                for (x, y) in pa.iter().zip(aa.iter()) {
                    self.unify_type_params(x, y, type_params, subst);
                }
            }
            (TypeExpr::Tuple(pe, _), TypeExpr::Tuple(ae, _)) if pe.len() == ae.len() => {
                for (x, y) in pe.iter().zip(ae.iter()) {
                    self.unify_type_params(x, y, type_params, subst);
                }
            }
            (
                TypeExpr::Fn { params: pp, ret: pr, .. },
                TypeExpr::Fn { params: ap, ret: ar, .. },
            ) if pp.len() == ap.len() => {
                for (x, y) in pp.iter().zip(ap.iter()) {
                    self.unify_type_params(x, y, type_params, subst);
                }
                if let (Some(pr_ty), Some(ar_ty)) = (pr, ar) {
                    self.unify_type_params(pr_ty, ar_ty, type_params, subst);
                }
            }
            _ => {}
        }
    }

    pub(super) fn ensure_monomorphized(
        &mut self,
        tmpl_name: &str,
        subst: &BTreeMap<String, TypeExpr>,
    ) -> Option<String> {
        let tmpl = self.generic_templates.get(tmpl_name)?.clone();
        let suffix_parts: Vec<String> = tmpl
            .type_params
            .iter()
            .map(|tp| {
                subst
                    .get(tp)
                    .map(mangle_ty)
                    .unwrap_or_else(|| "Int".into())
            })
            .collect();
        let mono_name = format!("{}__mono__{}", tmpl_name, suffix_parts.join("__"));
        if self.mono_emitted.insert(mono_name.clone()) {
            let mut spec = subst_fn_types(&tmpl, subst);
            spec.name = mono_name.clone();
            spec.type_params.clear();
            spec.type_param_bounds.clear();
            let _ = eval_comptime_in_fn(&self.comptime_ctx, &mut spec);
            self.fn_sigs.insert(mono_name.clone(), spec.clone());
            self.mono_queue.push_back(spec);
        }
        Some(mono_name)
    }

    pub(super) fn maybe_box_dyn(&self, expr: Expr, expected: &TypeExpr, actual: &TypeExpr) -> Expr {
        let TypeExpr::Dyn { interface, .. } = expected else {
            return expr;
        };
        if matches!(actual, TypeExpr::Dyn { .. }) {
            return expr;
        }
        let concrete_name = type_head_name(&self.resolve_alias(actual));
        let orig_name = type_head_name(actual);
        let vsym = self
            .vtable_syms
            .get(&(interface.clone(), orig_name.clone()))
            .or_else(|| self.vtable_syms.get(&(interface.clone(), concrete_name.clone())));
        let Some(vsym) = vsym else {
            return expr;
        };
        let is_rc = if self.type_is_rc(actual) { 1i64 } else { 0i64 };
        let sp = expr.span;
        Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident("__box_dyn".into()),
                    span: sp,
                }),
                args: vec![
                    CallArg { name: None, value: expr },
                    CallArg {
                        name: None,
                        value: Expr {
                            kind: ExprKind::Str(vsym.clone()),
                            span: sp,
                        },
                    },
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
        }
    }

    pub(super) fn lower_fn(&mut self, f: &FnDecl) -> FnDecl {
        let prev_fid = self.cur_file_id;
        if f.span.file_id != 0 {
            self.cur_file_id = f.span.file_id;
        }
        let mut var_types = BTreeMap::new();
        for p in &f.params {
            var_types.insert(p.name.clone(), p.effective_type());
        }
        let mut out = f.clone();
        out.body = self.lower_block(&f.body, &mut var_types, f.ret_ty.as_ref());
        self.cur_file_id = prev_fid;
        out
    }

    pub(super) fn infer_user_op_ret_ty(
        &self,
        recv_ty: &TypeExpr,
        method: &str,
        rhs_expr: Option<&Expr>,
        var_types: &BTreeMap<String, TypeExpr>,
    ) -> Option<TypeExpr> {
        let base = self.resolve_alias(recv_ty);
        let TypeExpr::Named { name, args: rargs, .. } = &base else {
            return None;
        };
        let is_prim = ScalarKind::from_name(name).is_some()
            || self.bitfields.contains_key(name)
            || matches!(
                name.as_str(),
                "Bool" | "Text" | "Bytes" | "List" | "Any" | "Ptr" | "MutPtr" | "CStr"
            );
        if is_prim {
            return None;
        }
        let lookup_name = if let TypeExpr::Named { name: orig, .. } = recv_ty {
            if self.has_concrete_method(orig, method) {
                orig.clone()
            } else {
                name.clone()
            }
        } else {
            name.clone()
        };
        let rhs_args: Vec<CallArg> = rhs_expr
            .map(|r| vec![CallArg { name: None, value: r.clone() }])
            .unwrap_or_default();
        let mname =
            self.resolve_concrete_method(&lookup_name, method, true, &[], &rhs_args, var_types)?;
        let sig = self
            .fn_sigs
            .get(&mname)
            .or_else(|| self.generic_templates.get(&mname))?;
        let raw_ret = sig.ret_ty.clone().unwrap_or_else(|| recv_ty.clone());
        let mut subst = BTreeMap::new();
        for (tp, ra) in sig.type_params.iter().zip(rargs.iter()) {
            subst.insert(tp.clone(), ra.clone());
        }
        for assoc in ["Key", "Output", "Item"] {
            if let Some((itps, aty)) = self.impl_assoc_types.get(&(lookup_name.clone(), assoc.into())) {
                let mut asub = BTreeMap::new();
                for (tp, ra) in itps.iter().zip(rargs.iter()) {
                    asub.insert(tp.clone(), ra.clone());
                }
                subst.insert(format!("Self.{assoc}"), subst_type(aty, &asub));
            }
        }
        if subst.is_empty() {
            Some(raw_ret)
        } else {
            Some(subst_type(&raw_ret, &subst))
        }
    }

    pub(super) fn lower_user_op(
        &mut self,
        op_method: &str,
        recv: Expr,
        rhs: Option<Expr>,
        var_types: &BTreeMap<String, TypeExpr>,
        sp: Span,
    ) -> Option<Expr> {
        let lty = self.infer_expr_ty(&recv, var_types);
        let lbase = self.resolve_alias(&lty);
        let TypeExpr::Named { name, args: rargs, .. } = &lbase else {
            return None;
        };
        let is_prim = ScalarKind::from_name(name).is_some()
            || self.bitfields.contains_key(name)
            || matches!(
                name.as_str(),
                "Bool" | "Text" | "Bytes" | "List" | "Any" | "Ptr" | "MutPtr" | "CStr"
            );
        if is_prim {
            return None;
        }
        let lookup_name = if let TypeExpr::Named { name: orig, .. } = &lty {
            if self.has_concrete_method(orig, op_method) {
                orig.clone()
            } else {
                name.clone()
            }
        } else {
            name.clone()
        };
        let rhs_args: Vec<CallArg> = rhs
            .as_ref()
            .map(|r| vec![CallArg { name: None, value: r.clone() }])
            .unwrap_or_default();
        let mname =
            self.resolve_concrete_method(&lookup_name, op_method, true, &[], &rhs_args, var_types)?;
        let mut full_args = vec![CallArg { name: None, value: recv }];
        if let Some(r) = rhs {
            full_args.push(CallArg { name: None, value: r });
        }
        let final_fn = if let Some(tmpl) = self.generic_templates.get(&mname).cloned() {
            let mut subst = BTreeMap::new();
            for (tp, ra) in tmpl.type_params.iter().zip(rargs.iter()) {
                if ra.display_name() != "Any" {
                    subst.insert(tp.clone(), ra.clone());
                }
            }
            if let Some(self_p) = tmpl.params.first() {
                self.unify_type_params(&self_p.ty, &lbase, &tmpl.type_params, &mut subst);
            }
            let inferred = self.infer_generic_subst(&tmpl, &[], &full_args, var_types);
            for (k, v) in inferred {
                subst.entry(k).or_insert(v);
            }
            self.ensure_monomorphized(&mname, &subst).unwrap_or(mname)
        } else {
            mname
        };
        self.box_call_args(&final_fn, &mut full_args, var_types);
        Some(Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Ident(final_fn),
                    span: sp,
                }),
                args: full_args,
            },
            span: sp,
        })
    }

    pub(super) fn resolve_for_iterator_elem_ty(&self, iter_ty: &TypeExpr) -> Option<TypeExpr> {
        let base = self.resolve_alias(iter_ty);
        match &base {
            TypeExpr::Dyn { interface, .. } => {
                let layout = self.dyn_interfaces.get(interface)?;
                let m = layout.methods.iter().find(|m| m.name == "next")?;
                let ret = m.ret_ty.as_ref()?;
                match self.resolve_alias(ret) {
                    TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
                        Some(args[0].clone())
                    }
                    _ => None,
                }
            }
            TypeExpr::Named { name, .. }
                if !matches!(name.as_str(), "Range" | "Map" | "List" | "Any") =>
            {
                let empty_vars = BTreeMap::new();
                let opt_ty = self.infer_user_op_ret_ty(iter_ty, "next", None, &empty_vars)?;
                match self.resolve_alias(&opt_ty) {
                    TypeExpr::Named { name: on, args: oa, .. } if on == "Option" && oa.len() == 1 => {
                        Some(oa[0].clone())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

}
