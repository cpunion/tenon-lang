use super::*;

// =========================================================================
// Substitution & Type-Param Helpers
// =========================================================================

pub(super) fn type_mentions_type_params(ty: &TypeExpr, tps: &BTreeSet<String>) -> bool {
    if tps.is_empty() {
        return false;
    }
    match ty {
        TypeExpr::Named { name, args, .. } => {
            tps.contains(name) || args.iter().any(|a| type_mentions_type_params(a, tps))
        }
        TypeExpr::Dyn { args, .. } => args.iter().any(|a| type_mentions_type_params(a, tps)),
        TypeExpr::Tuple(es, _) => es.iter().any(|a| type_mentions_type_params(a, tps)),
        TypeExpr::Fn { params, ret, .. } => {
            params.iter().any(|a| type_mentions_type_params(a, tps))
                || ret
                    .as_ref()
                    .is_some_and(|r| type_mentions_type_params(r, tps))
        }
        TypeExpr::Array { elem, .. } => type_mentions_type_params(elem, tps),
    }
}

pub(super) fn block_mentions_type_params(blk: &Block, tps: &BTreeSet<String>) -> bool {
    if tps.is_empty() {
        return false;
    }
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { ty, value, .. } | Stmt::LetTuple { ty, value, .. } => {
            ty.as_ref().is_some_and(|t| type_mentions_type_params(t, tps))
                || expr_mentions_type_params(value, tps)
        }
        Stmt::Assign { target, value, .. } => {
            expr_mentions_type_params(target, tps) || expr_mentions_type_params(value, tps)
        }
        Stmt::Return { value: Some(e), .. }
        | Stmt::Assert { cond: e, .. }
        | Stmt::Expr { expr: e, .. } => expr_mentions_type_params(e, tps),
        Stmt::While { cond, body, .. } => {
            expr_mentions_type_params(cond, tps) || block_mentions_type_params(body, tps)
        }
        Stmt::For { iter, body, .. } => {
            expr_mentions_type_params(iter, tps) || block_mentions_type_params(body, tps)
        }
        Stmt::Mutate { body, .. }
        | Stmt::Phase { body, .. }
        | Stmt::Defer { body, .. }
        | Stmt::Ghost { body, .. } => {
            block_mentions_type_params(body, tps)
        }
        _ => false,
    }) || blk
        .tail
        .as_ref()
        .is_some_and(|t| expr_mentions_type_params(t, tps))
}

pub(super) fn expr_mentions_type_params(expr: &Expr, tps: &BTreeSet<String>) -> bool {
    if tps.is_empty() {
        return false;
    }
    match &expr.kind {
        ExprKind::Ident(s) => tps.contains(s),
        ExprKind::GenericInst { expr: inner, type_args } => {
            expr_mentions_type_params(inner, tps)
                || type_args.iter().any(|t| type_mentions_type_params(t, tps))
        }
        ExprKind::Call { callee, args } => {
            expr_mentions_type_params(callee, tps)
                || args.iter().any(|a| expr_mentions_type_params(&a.value, tps))
        }
        ExprKind::MacroCall { args, .. } => args.iter().any(|a| expr_mentions_type_params(a, tps)),
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_type_params(left, tps) || expr_mentions_type_params(right, tps)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Try(inner)
        | ExprKind::Old(inner) => expr_mentions_type_params(inner, tps),
        ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
            expr_mentions_type_params(inner, tps) || type_mentions_type_params(ty, tps)
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            block_mentions_type_params(b, tps)
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            expr_mentions_type_params(cond, tps)
                || block_mentions_type_params(then_block, tps)
                || else_branch
                    .as_ref()
                    .is_some_and(|e| expr_mentions_type_params(e, tps))
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            expr_mentions_type_params(iter, tps) || block_mentions_type_params(body, tps)
        }
        _ => false,
    }
}

pub(super) fn hygienize_pattern(
    pat: &mut Pattern,
    param_set: &BTreeSet<String>,
    renames: &mut BTreeMap<String, String>,
    hyg_id: usize,
) {
    match pat {
        Pattern::Ident(name, _) => {
            if name != "_" && !param_set.contains(name) {
                let fresh = format!("__hyg_{}_{}", hyg_id, name);
                renames.insert(name.clone(), fresh.clone());
                *name = fresh;
            }
        }
        Pattern::Variant {
            binding: Some(bn), ..
        } => {
            if bn != "_" && !param_set.contains(bn) {
                let fresh = format!("__hyg_{}_{}", hyg_id, bn);
                renames.insert(bn.clone(), fresh.clone());
                *bn = fresh;
            }
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                hygienize_pattern(p, param_set, renames, hyg_id);
            }
        }
        _ => {}
    }
}

pub(super) fn hygienize_block(
    blk: &mut Block,
    param_set: &BTreeSet<String>,
    renames: &mut BTreeMap<String, String>,
    hyg_id: usize,
) {
    let saved = renames.clone();
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                hygienize_expr(value, param_set, renames, hyg_id);
                if name != "_" && !param_set.contains(name) {
                    let fresh = format!("__hyg_{}_{}", hyg_id, name);
                    renames.insert(name.clone(), fresh.clone());
                    *name = fresh;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                hygienize_expr(value, param_set, renames, hyg_id);
                for nm in names {
                    if nm != "_" && !param_set.contains(nm) {
                        let fresh = format!("__hyg_{}_{}", hyg_id, nm);
                        renames.insert(nm.clone(), fresh.clone());
                        *nm = fresh;
                    }
                }
            }
            Stmt::Assign { target, value, .. } => {
                hygienize_expr(target, param_set, renames, hyg_id);
                hygienize_expr(value, param_set, renames, hyg_id);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => hygienize_expr(e, param_set, renames, hyg_id),
            Stmt::While { cond, body, .. } => {
                hygienize_expr(cond, param_set, renames, hyg_id);
                hygienize_block(body, param_set, renames, hyg_id);
            }
            Stmt::For {
                binding,
                iter,
                body,
                ..
            } => {
                hygienize_expr(iter, param_set, renames, hyg_id);
                let mut inner_renames = renames.clone();
                match binding {
                    ForBinding::Ident(nm) => {
                        if nm != "_" && !param_set.contains(nm) {
                            let fresh = format!("__hyg_{}_{}", hyg_id, nm);
                            inner_renames.insert(nm.clone(), fresh.clone());
                            *nm = fresh;
                        }
                    }
                    ForBinding::Tuple(nms) => {
                        for nm in nms {
                            if nm != "_" && !param_set.contains(nm) {
                                let fresh = format!("__hyg_{}_{}", hyg_id, nm);
                                inner_renames.insert(nm.clone(), fresh.clone());
                                *nm = fresh;
                            }
                        }
                    }
                }
                hygienize_block(body, param_set, &mut inner_renames, hyg_id);
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                if let Some(fresh) = renames.get(target) {
                    *target = fresh.clone();
                }
                hygienize_block(body, param_set, renames, hyg_id);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                hygienize_block(body, param_set, renames, hyg_id);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        hygienize_expr(t, param_set, renames, hyg_id);
    }
    *renames = saved;
}

pub(super) fn hygienize_expr(
    expr: &mut Expr,
    param_set: &BTreeSet<String>,
    renames: &mut BTreeMap<String, String>,
    hyg_id: usize,
) {
    // Never hygienize inside `unquote(...)` — its operand refers to a macro parameter / spliced AST.
    if let ExprKind::Call { callee, .. } = &expr.kind {
        if matches!(&callee.kind, ExprKind::Ident(s) if s == "unquote") {
            return;
        }
    }
    match &mut expr.kind {
        ExprKind::Ident(s) => {
            if let Some(fresh) = renames.get(s) {
                *s = fresh.clone();
            }
        }
        ExprKind::Binary { left, right, .. } => {
            hygienize_expr(left, param_set, renames, hyg_id);
            hygienize_expr(right, param_set, renames, hyg_id);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Try(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            hygienize_expr(inner, param_set, renames, hyg_id);
        }
        ExprKind::Call { callee, args } => {
            hygienize_expr(callee, param_set, renames, hyg_id);
            for a in args {
                hygienize_expr(&mut a.value, param_set, renames, hyg_id);
            }
        }
        ExprKind::MacroCall { args, .. } => {
            for a in args {
                hygienize_expr(a, param_set, renames, hyg_id);
            }
        }
        ExprKind::Range { start, end } => {
            hygienize_expr(start, param_set, renames, hyg_id);
            hygienize_expr(end, param_set, renames, hyg_id);
        }
        ExprKind::Index { target, index } => {
            hygienize_expr(target, param_set, renames, hyg_id);
            hygienize_expr(index, param_set, renames, hyg_id);
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                hygienize_expr(e, param_set, renames, hyg_id);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                hygienize_expr(v, param_set, renames, hyg_id);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            let mut inner = renames.clone();
            for p in params {
                if p.name != "_" && !param_set.contains(&p.name) {
                    let fresh = format!("__hyg_{}_{}", hyg_id, p.name);
                    inner.insert(p.name.clone(), fresh.clone());
                    p.name = fresh;
                }
            }
            hygienize_expr(body, param_set, &mut inner, hyg_id);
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
            hygienize_expr(cond, param_set, renames, hyg_id);
            hygienize_block(then_block, param_set, renames, hyg_id);
            if let Some(eb) = else_branch {
                hygienize_expr(eb, param_set, renames, hyg_id);
            }
        }
        ExprKind::ComptimeFor {
            binding,
            iter,
            body,
        } => {
            hygienize_expr(iter, param_set, renames, hyg_id);
            let mut inner = renames.clone();
            if binding != "_" && !param_set.contains(binding) {
                let fresh = format!("__hyg_{}_{}", hyg_id, binding);
                inner.insert(binding.clone(), fresh.clone());
                *binding = fresh;
            }
            hygienize_block(body, param_set, &mut inner, hyg_id);
        }
        ExprKind::Match { scrutinee, arms } => {
            hygienize_expr(scrutinee, param_set, renames, hyg_id);
            for a in arms {
                let mut inner = renames.clone();
                for p in &mut a.patterns {
                    hygienize_pattern(p, param_set, &mut inner, hyg_id);
                }
                if let Some(g) = &mut a.guard {
                    hygienize_expr(g, param_set, &mut inner, hyg_id);
                }
                hygienize_expr(&mut a.body, param_set, &mut inner, hyg_id);
            }
        }
        ExprKind::Block(b)
        | ExprKind::Unsafe(b)
        | ExprKind::Comptime(b)
        | ExprKind::QuoteExpr(b) => {
            hygienize_block(b, param_set, renames, hyg_id);
        }
        _ => {}
    }
}

pub(super) fn subst_expr_params(expr: &mut Expr, subst: &BTreeMap<String, Expr>) {
    // Splice `unquote(param)` directly to the caller's AST fragment (preserving caller bindings!).
    if let ExprKind::Call { callee, args } = &expr.kind {
        if matches!(&callee.kind, ExprKind::Ident(s) if s == "unquote") && args.len() == 1 {
            let mut spliced = args[0].value.clone();
            subst_expr_params(&mut spliced, subst);
            *expr = spliced;
            return;
        }
    }
    if let ExprKind::Ident(s) = &expr.kind {
        if let Some(rep) = subst.get(s) {
            *expr = rep.clone();
            return;
        }
    }
    match &mut expr.kind {
        ExprKind::Binary { left, right, .. } => {
            subst_expr_params(left, subst);
            subst_expr_params(right, subst);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Try(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => subst_expr_params(inner, subst),
        ExprKind::Call { callee, args } => {
            subst_expr_params(callee, subst);
            for a in args {
                subst_expr_params(&mut a.value, subst);
            }
        }
        ExprKind::MacroCall { args, .. } => {
            for a in args {
                subst_expr_params(a, subst);
            }
        }
        ExprKind::Range { start, end } => {
            subst_expr_params(start, subst);
            subst_expr_params(end, subst);
        }
        ExprKind::Index { target, index } => {
            subst_expr_params(target, subst);
            subst_expr_params(index, subst);
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                subst_expr_params(e, subst);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                subst_expr_params(v, subst);
            }
        }
        ExprKind::Lambda { body, .. } => subst_expr_params(body, subst),
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            subst_expr_params(cond, subst);
            subst_block_params(then_block, subst);
            if let Some(eb) = else_branch {
                subst_expr_params(eb, subst);
            }
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            subst_expr_params(iter, subst);
            subst_block_params(body, subst);
        }
        ExprKind::Match { scrutinee, arms } => {
            subst_expr_params(scrutinee, subst);
            for a in arms {
                if let Some(g) = &mut a.guard {
                    subst_expr_params(g, subst);
                }
                subst_expr_params(&mut a.body, subst);
            }
        }
        ExprKind::Block(b)
        | ExprKind::Unsafe(b)
        | ExprKind::Comptime(b)
        | ExprKind::QuoteExpr(b) => {
            subst_block_params(b, subst);
        }
        _ => {}
    }
}

pub(super) fn subst_block_params(blk: &mut Block, subst: &BTreeMap<String, Expr>) {
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => subst_expr_params(value, subst),
            Stmt::Assign { target, value, .. } => {
                subst_expr_params(target, subst);
                subst_expr_params(value, subst);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => subst_expr_params(e, subst),
            Stmt::While { cond, body, .. } => {
                subst_expr_params(cond, subst);
                subst_block_params(body, subst);
            }
            Stmt::For { iter, body, .. } => {
                subst_expr_params(iter, subst);
                subst_block_params(body, subst);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                subst_block_params(body, subst)
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        subst_expr_params(t, subst);
    }
}

pub(super) fn subst_ctval_in_block(blk: &mut Block, binding: &str, val: &CtVal) {
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                subst_ctval_in_expr(value, binding, val)
            }
            Stmt::Assign { target, value, .. } => {
                subst_ctval_in_expr(target, binding, val);
                subst_ctval_in_expr(value, binding, val);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => subst_ctval_in_expr(e, binding, val),
            Stmt::While { cond, body, .. } => {
                subst_ctval_in_expr(cond, binding, val);
                subst_ctval_in_block(body, binding, val);
            }
            Stmt::For { iter, body, .. } => {
                subst_ctval_in_expr(iter, binding, val);
                subst_ctval_in_block(body, binding, val);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                subst_ctval_in_block(body, binding, val)
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        subst_ctval_in_expr(t, binding, val);
    }
}

pub(super) fn subst_ctval_in_expr(expr: &mut Expr, binding: &str, val: &CtVal) {
    // Support `get_field(obj, f)` -> `obj.<f.name>` inside `comptime for f in fields_of[T]()`!
    if let ExprKind::Call { callee, args } = &expr.kind {
        if let ExprKind::Ident(fname) = &callee.kind {
            if fname == "get_field" && args.len() == 2 {
                if let ExprKind::Ident(b) = &args[1].value.kind {
                    if b == binding {
                        if let CtVal::Record { fields, .. } = val {
                            if let Some(CtVal::Text(field_name)) = fields.get("name") {
                                let mut obj = args[0].value.clone();
                                subst_ctval_in_expr(&mut obj, binding, val);
                                expr.kind = ExprKind::Field {
                                    target: Box::new(obj),
                                    field: field_name.clone(),
                                };
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    // Support `f.name`, `f.ty`, `f.index`, `f.has_refinement` -> direct constant literal!
    if let ExprKind::Field { target, field } = &expr.kind {
        if let ExprKind::Ident(b) = &target.kind {
            if b == binding {
                if let CtVal::Record { fields, .. } = val {
                    if let Some(fv) = fields.get(field) {
                        if let Ok(lit) = ctval_to_ast_expr(fv, expr.span) {
                            *expr = lit;
                            return;
                        }
                    }
                }
            }
        }
    }
    if let ExprKind::Ident(b) = &expr.kind {
        if b == binding {
            if let Ok(lit) = ctval_to_ast_expr(val, expr.span) {
                *expr = lit;
                return;
            }
        }
    }
    match &mut expr.kind {
        ExprKind::Binary { left, right, .. } => {
            subst_ctval_in_expr(left, binding, val);
            subst_ctval_in_expr(right, binding, val);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Try(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => subst_ctval_in_expr(inner, binding, val),
        ExprKind::Call { callee, args } => {
            subst_ctval_in_expr(callee, binding, val);
            for a in args {
                subst_ctval_in_expr(&mut a.value, binding, val);
            }
        }
        ExprKind::MacroCall { args, .. } => {
            for a in args {
                subst_ctval_in_expr(a, binding, val);
            }
        }
        ExprKind::Index { target, index } => {
            subst_ctval_in_expr(target, binding, val);
            subst_ctval_in_expr(index, binding, val);
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                subst_ctval_in_expr(e, binding, val);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                subst_ctval_in_expr(v, binding, val);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            subst_ctval_in_expr(cond, binding, val);
            subst_ctval_in_block(then_block, binding, val);
            if let Some(eb) = else_branch {
                subst_ctval_in_expr(eb, binding, val);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            subst_ctval_in_block(b, binding, val)
        }
        ExprKind::Match { scrutinee, arms } => {
            subst_ctval_in_expr(scrutinee, binding, val);
            for a in arms {
                if let Some(g) = &mut a.guard {
                    subst_ctval_in_expr(g, binding, val);
                }
                subst_ctval_in_expr(&mut a.body, binding, val);
            }
        }
        _ => {}
    }
}

pub(super) fn quick_infer_expr_ty(
    ctx: &ComptimeContext,
    expr: &Expr,
    var_types: &BTreeMap<String, TypeExpr>,
) -> TypeExpr {
    let mk = |n: &str| TypeExpr::Named {
        name: n.into(),
        version: None,
        args: Vec::new(),
        span: expr.span,
    };
    match &expr.kind {
        ExprKind::Int(_) => mk("Int"),
        ExprKind::Float(_) => mk("Float"),
        ExprKind::Bool(_) => mk("Bool"),
        ExprKind::Str(_) => mk("Text"),
        ExprKind::Ident(s) => {
            if let Some(t) = var_types.get(s) {
                return t.clone();
            }
            if ctx.records.contains_key(s)
                || ctx.enums.contains_key(s)
                || ctx.aliases.contains_key(s)
            {
                return mk(s);
            }
            mk("Int")
        }
        ExprKind::RecordLit { name, .. } => mk(name),
        ExprKind::Cast { ty, .. } => ty.clone(),
        ExprKind::TryCast { ty, .. } => TypeExpr::Named {
            name: "Result".into(),
            version: None,
            args: vec![ty.clone(), mk("Text")],
            span: expr.span,
        },
        ExprKind::List(es) => {
            let et = es
                .first()
                .map(|e| quick_infer_expr_ty(ctx, e, var_types))
                .unwrap_or_else(|| mk("Any"));
            TypeExpr::Named {
                name: "List".into(),
                version: None,
                args: vec![et],
                span: expr.span,
            }
        }
        ExprKind::Tuple(es) => TypeExpr::Tuple(
            es.iter()
                .map(|e| quick_infer_expr_ty(ctx, e, var_types))
                .collect(),
            expr.span,
        ),
        ExprKind::Call { callee, .. } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if let Some(f) = ctx.fns.get(fname) {
                    if let Some(rt) = &f.ret_ty {
                        return rt.clone();
                    }
                }
            }
            mk("Any")
        }
        _ => mk("Any"),
    }
}

pub(super) fn extract_simple_int_bounds(pred: &Expr) -> Option<(i128, i128)> {
    let mut lo = i128::MIN / 2;
    let mut hi = i128::MAX / 2;
    pub(super) fn visit(e: &Expr, lo: &mut i128, hi: &mut i128) -> bool {
        match &e.kind {
            ExprKind::Binary { op: BinOp::And, left, right } => {
                visit(left, lo, hi) && visit(right, lo, hi)
            }
            ExprKind::Binary { op, left, right } => {
                let const_val = |x: &Expr| -> Option<i128> {
                    match &x.kind {
                        ExprKind::Int(n) => Some(*n as i128),
                        ExprKind::Unary { op: UnOp::Neg, expr } => match &expr.kind {
                            ExprKind::Int(n) => Some(-(*n as i128)),
                            _ => None,
                        },
                        _ => None,
                    }
                };
                let is_self = |x: &Expr| matches!(&x.kind, ExprKind::Ident(s) if s == "self");
                if is_self(left) {
                    if let Some(c) = const_val(right) {
                        match op {
                            BinOp::Ge => *lo = (*lo).max(c),
                            BinOp::Gt => *lo = (*lo).max(c + 1),
                            BinOp::Le => *hi = (*hi).min(c),
                            BinOp::Lt => *hi = (*hi).min(c - 1),
                            BinOp::Eq => {
                                *lo = (*lo).max(c);
                                *hi = (*hi).min(c);
                            }
                            _ => return false,
                        }
                        return true;
                    }
                } else if is_self(right) {
                    if let Some(c) = const_val(left) {
                        match op {
                            BinOp::Le => *lo = (*lo).max(c),
                            BinOp::Lt => *lo = (*lo).max(c + 1),
                            BinOp::Ge => *hi = (*hi).min(c),
                            BinOp::Gt => *hi = (*hi).min(c - 1),
                            BinOp::Eq => {
                                *lo = (*lo).max(c);
                                *hi = (*hi).min(c);
                            }
                            _ => return false,
                        }
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }
    if visit(pred, &mut lo, &mut hi) && lo <= hi {
        Some((lo, hi))
    } else {
        None
    }
}

pub(super) fn format_expr_src(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Int(n) => n.to_string(),
        ExprKind::UnitValue { value, unit } => format!("{} {}", value, unit),
        ExprKind::Float(x) => {
            let s = format!("{}", x);
            if s.contains('.') { s } else { format!("{}.0", s) }
        }
        ExprKind::Bool(b) => if *b { "true".into() } else { "false".into() },
        ExprKind::Str(s) => format!("{:?}", s),
        ExprKind::Ident(s) => s.clone(),
        ExprKind::Field { target, field } => format!("{}.{}", format_expr_src(target), field),
        ExprKind::TupleIndex { target, index } => format!("{}.{}", format_expr_src(target), index),
        ExprKind::Index { target, index } => {
            format!("{}[{}]", format_expr_src(target), format_expr_src(index))
        }
        ExprKind::Unary { op, expr: inner } => {
            let sym = match op {
                UnOp::Neg => "-",
                UnOp::Not => "!",
                UnOp::BitNot => "~",
            };
            format!("({}{})", sym, format_expr_src(inner))
        }
        ExprKind::Binary { op, left, right } => {
            format!(
                "({} {} {})",
                format_expr_src(left),
                op.symbol(),
                format_expr_src(right)
            )
        }
        ExprKind::Call { callee, args } => {
            let a: Vec<String> = args
                .iter()
                .map(|ca| match &ca.name {
                    Some(k) => format!("{} = {}", k, format_expr_src(&ca.value)),
                    None => format_expr_src(&ca.value),
                })
                .collect();
            format!("{}({})", format_expr_src(callee), a.join(", "))
        }
        ExprKind::List(es) => {
            let parts: Vec<String> = es.iter().map(format_expr_src).collect();
            format!("[{}]", parts.join(", "))
        }
        ExprKind::Tuple(es) => {
            let parts: Vec<String> = es.iter().map(format_expr_src).collect();
            format!("({})", parts.join(", "))
        }
        ExprKind::Cast { expr: inner, ty } => {
            format!("({} as {})", format_expr_src(inner), ty.display_name())
        }
        ExprKind::TryCast { expr: inner, ty } => {
            format!("({} as? {})", format_expr_src(inner), ty.display_name())
        }
        ExprKind::RecordLit { name, fields, .. } => {
            let fs: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{} = {}", k, format_expr_src(v)))
                .collect();
            format!("{} {{ {} }}", name, fs.join(", "))
        }
        _ => "0".into(),
    }
}

pub(super) fn flatten_attr_id_expr(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let mut base = flatten_attr_id_expr(target)?;
            base.push('.');
            base.push_str(field);
            Some(base)
        }
        _ => None,
    }
}

pub(super) fn ctval_to_span(val: &CtVal) -> Span {
    if let CtVal::Record { fields, .. } = val {
        let get_u = |k: &str| -> usize {
            match fields.get(k) {
                Some(CtVal::Int(n)) if *n >= 0 => *n as usize,
                _ => 0,
            }
        };
        return Span {
            start: get_u("start"),
            end: get_u("end"),
            line: get_u("line").max(1),
            col: get_u("col").max(1),
            file_id: get_u("file_id") as u32,
        };
    }
    Span::default()
}

pub(super) fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn merge_comptime_artifact(map: &mut BTreeMap<String, String>, key: String, payload: String) {
    if let Some(existing) = map.get(&key) {
        let et = existing.trim();
        let pt = payload.trim();
        if et.starts_with('[') && et.ends_with(']') && pt.starts_with('[') && pt.ends_with(']') {
            let ei = et[1..et.len() - 1].trim();
            let pi = pt[1..pt.len() - 1].trim();
            let merged = match (ei.is_empty(), pi.is_empty()) {
                (true, _) => pt.to_string(),
                (_, true) => et.to_string(),
                (false, false) => format!("[{},{}]", ei, pi),
            };
            map.insert(key, merged);
            return;
        }
    }
    map.insert(key, payload);
}

pub(super) fn collect_direct_callees(blk: &Block) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    collect_callees_block(blk, &mut out, &mut seen);
    out
}

pub(super) fn push_callee(name: String, out: &mut Vec<String>, seen: &mut BTreeSet<String>) {
    if !name.is_empty() && seen.insert(name.clone()) {
        out.push(name);
    }
}

pub(super) fn collect_callees_block(blk: &Block, out: &mut Vec<String>, seen: &mut BTreeSet<String>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { value, .. }
            | Stmt::LetTuple { value, .. }
            | Stmt::Assert { cond: value, .. }
            | Stmt::Expr { expr: value, .. } => collect_callees_expr(value, out, seen),
            Stmt::Assign { target, value, .. } => {
                collect_callees_expr(target, out, seen);
                collect_callees_expr(value, out, seen);
            }
            Stmt::Return { value: Some(v), .. } => collect_callees_expr(v, out, seen),
            Stmt::While { cond, body, .. } => {
                collect_callees_expr(cond, out, seen);
                collect_callees_block(body, out, seen);
            }
            Stmt::For { iter, body, .. } => {
                collect_callees_expr(iter, out, seen);
                collect_callees_block(body, out, seen);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => collect_callees_block(body, out, seen),
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_callees_expr(tail, out, seen);
    }
}

pub(super) fn collect_callees_expr(expr: &Expr, out: &mut Vec<String>, seen: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            if let Some(name) = flatten_attr_id_expr(callee) {
                push_callee(name.clone(), out, seen);
                if let Some((_, tail)) = name.rsplit_once('.') {
                    push_callee(tail.to_string(), out, seen);
                }
            } else {
                if let ExprKind::Field { target, field } = &callee.kind {
                    collect_callees_expr(target, out, seen);
                    push_callee(field.clone(), out, seen);
                } else {
                    collect_callees_expr(callee, out, seen);
                }
            }
            for a in args {
                collect_callees_expr(&a.value, out, seen);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_callees_expr(left, out, seen);
            collect_callees_expr(right, out, seen);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Try(inner)
        | ExprKind::Old(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => collect_callees_expr(inner, out, seen),
        ExprKind::Index { target, index } => {
            collect_callees_expr(target, out, seen);
            collect_callees_expr(index, out, seen);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_callees_expr(e, out, seen);
            }
        }
        ExprKind::ArrayRepeat { value, .. } => collect_callees_expr(value, out, seen),
        ExprKind::Range { start, end } => {
            collect_callees_expr(start, out, seen);
            collect_callees_expr(end, out, seen);
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_callees_expr(v, out, seen);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_callees_expr(cond, out, seen);
            collect_callees_block(then_block, out, seen);
            if let Some(eb) = else_branch {
                collect_callees_expr(eb, out, seen);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_callees_expr(scrutinee, out, seen);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_callees_expr(g, out, seen);
                }
                collect_callees_expr(&arm.body, out, seen);
            }
        }
        ExprKind::Block(blk) | ExprKind::Unsafe(blk) | ExprKind::Comptime(blk) => {
            collect_callees_block(blk, out, seen);
        }
        ExprKind::Lambda { body, .. } => collect_callees_expr(body, out, seen),
        _ => {}
    }
}
