use super::*;

pub(super) fn paths_overlap(a: &str, b: &str) -> bool {
    crate::l0::key_matches_var(a, b) || crate::l0::key_matches_var(b, a)
}

pub(super) fn rename_ident_in_premises(
    premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    old_name: &str,
    new_name: &str,
) {
    premises.retain_mut(|(p, subst)| {
        let mut subst_has_key = false;
        for (k, v) in subst.iter_mut() {
            if k == old_name {
                subst_has_key = true;
            }
            if v == old_name {
                *v = new_name.to_string();
            } else if let Some(nv) = crate::l0::rename_key_var(v, old_name, new_name) {
                *v = nv;
            }
        }
        let ok = if subst_has_key {
            true
        } else {
            rename_ident_in_expr_checked(p, old_name, new_name)
        };
        if !ok {
            return false;
        }
        // Fail-Closed: if the premise still references `old_name` after rewriting, drop it!
        !premise_mentions_target(p, subst, old_name)
    });
}

pub(super) fn rename_ident_in_expr(expr: &mut Expr, old_name: &str, new_name: &str) {
    let _ = rename_ident_in_expr_checked(expr, old_name, new_name);
}

pub(super) fn rename_ident_in_block_checked(blk: &mut Block, old_name: &str, new_name: &str) -> bool {
    let mut shadowed = false;
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                if !shadowed && !rename_ident_in_expr_checked(value, old_name, new_name) {
                    return false;
                }
                if name == new_name {
                    return false;
                }
                if crate::l0::key_matches_var(old_name, name) {
                    shadowed = true;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                if !shadowed && !rename_ident_in_expr_checked(value, old_name, new_name) {
                    return false;
                }
                if names.iter().any(|n| n == new_name) {
                    return false;
                }
                if names
                    .iter()
                    .any(|n| crate::l0::key_matches_var(old_name, n))
                {
                    shadowed = true;
                }
            }
            Stmt::Expr { expr: e, .. }
            | Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. } => {
                if !shadowed && !rename_ident_in_expr_checked(e, old_name, new_name) {
                    return false;
                }
            }
            Stmt::Return { value: None, .. }
            | Stmt::Break { .. }
            | Stmt::Continue { .. } => {}
            Stmt::Assign { .. }
            | Stmt::Mutate { .. }
            | Stmt::Phase { .. }
            | Stmt::While { .. }
            | Stmt::For { .. }
            | Stmt::Defer { .. }
            | Stmt::Ghost { .. } => return false,
        }
    }
    if let Some(tail) = &mut blk.tail {
        if !shadowed && !rename_ident_in_expr_checked(tail, old_name, new_name) {
            return false;
        }
    }
    true
}

pub(super) fn rename_ident_in_expr_checked(expr: &mut Expr, old_name: &str, new_name: &str) -> bool {
    match &mut expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::UnitValue { .. } => true,
        ExprKind::Ident(s) => {
            if s == old_name {
                *s = new_name.to_string();
            } else if !old_name.contains('.')
                && !old_name.starts_with("__len__")
                && !old_name.starts_with("__arr__")
                && !old_name.starts_with("__set__")
            {
                if let Some(nv) = crate::l0::rename_key_var(s, old_name, new_name) {
                    *s = nv;
                }
            }
            true
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                if format!("{}.{}", base, field) == old_name {
                    expr.kind = ExprKind::Ident(new_name.to_string());
                    return true;
                }
            }
            rename_ident_in_expr_checked(target, old_name, new_name)
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        } => {
            rename_ident_in_expr_checked(left, old_name, new_name)
                && rename_ident_in_expr_checked(right, old_name, new_name)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            rename_ident_in_expr_checked(inner, old_name, new_name)
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => es
            .iter_mut()
            .all(|e| rename_ident_in_expr_checked(e, old_name, new_name)),
        ExprKind::RecordLit { fields, .. } => fields
            .iter_mut()
            .all(|(_, e)| rename_ident_in_expr_checked(e, old_name, new_name)),
        // Do NOT rename inside `old(...)` — `old(x)` stays pinned to `old__x`!
        ExprKind::Old(_) => true,
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "len" && args.len() == 1 {
                    if let Some(lpath) = expr_simple_path(&args[0].value) {
                        if format!("__len__{}", lpath.replace('.', "__")) == old_name {
                            expr.kind = ExprKind::Ident(new_name.to_string());
                            return true;
                        }
                    }
                }
            } else if !rename_ident_in_expr_checked(callee, old_name, new_name) {
                return false;
            }
            args.iter_mut()
                .all(|a| rename_ident_in_expr_checked(&mut a.value, old_name, new_name))
        }
        ExprKind::Index { target, index } => {
            if !rename_ident_in_expr_checked(index, old_name, new_name) {
                return false;
            }
            if let Some(lpath) = expr_simple_path(target) {
                let ak = if lpath.starts_with("__arr__") {
                    lpath.clone()
                } else {
                    format!("__arr__{}", lpath.replace('.', "__"))
                };
                if ak == old_name {
                    if lpath.starts_with("__arr__") {
                        target.kind = ExprKind::Ident(new_name.to_string());
                    } else {
                        // Preserve runtime OOB bounds check (`0 <= idx < __len__<lpath>`) explicitly
                        // via `__smt_list_get(prev_arr, __len__<lpath>, idx)` across array SSA steps!
                        let lk = format!("__len__{}", lpath.replace('.', "__"));
                        let idx_val = (**index).clone();
                        let sp = expr.span;
                        expr.kind = ExprKind::Call {
                            callee: Box::new(Expr {
                                kind: ExprKind::Ident("__smt_list_get".into()),
                                span: sp,
                            }),
                            args: vec![
                                CallArg {
                                    name: None,
                                    value: Expr {
                                        kind: ExprKind::Ident(new_name.to_string()),
                                        span: sp,
                                    },
                                },
                                CallArg {
                                    name: None,
                                    value: Expr {
                                        kind: ExprKind::Ident(lk),
                                        span: sp,
                                    },
                                },
                                CallArg {
                                    name: None,
                                    value: idx_val,
                                },
                            ],
                        };
                    }
                    return true;
                }
            }
            rename_ident_in_expr_checked(target, old_name, new_name)
        }
        ExprKind::Quantifier {
            var,
            lo,
            hi,
            body,
            ..
        } => {
            if !rename_ident_in_expr_checked(lo, old_name, new_name)
                || !rename_ident_in_expr_checked(hi, old_name, new_name)
            {
                return false;
            }
            if var == new_name {
                return false;
            }
            if !crate::l0::key_matches_var(old_name, var) {
                rename_ident_in_expr_checked(body, old_name, new_name)
            } else {
                true
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if !rename_ident_in_expr_checked(cond, old_name, new_name) {
                return false;
            }
            if !rename_ident_in_block_checked(then_block, old_name, new_name) {
                return false;
            }
            if let Some(eb) = else_branch {
                if !rename_ident_in_expr_checked(eb, old_name, new_name) {
                    return false;
                }
            }
            true
        }
        ExprKind::Block(blk) => rename_ident_in_block_checked(blk, old_name, new_name),
        ExprKind::Match { scrutinee, arms } => {
            if !rename_ident_in_expr_checked(scrutinee, old_name, new_name) {
                return false;
            }
            for arm in arms {
                let mut bound = BTreeSet::new();
                for p in &arm.patterns {
                    collect_pattern_bindings(p, &mut bound);
                }
                if bound.contains(new_name) {
                    return false;
                }
                if !bound
                    .iter()
                    .any(|b| crate::l0::key_matches_var(old_name, b))
                {
                    if let Some(g) = &mut arm.guard {
                        if !rename_ident_in_expr_checked(g, old_name, new_name) {
                            return false;
                        }
                    }
                    if !rename_ident_in_expr_checked(&mut arm.body, old_name, new_name) {
                        return false;
                    }
                }
            }
            true
        }
        ExprKind::Lambda { .. }
        | ExprKind::Unsafe(_)
        | ExprKind::Comptime(_)
        | ExprKind::ComptimeIf { .. }
        | ExprKind::ComptimeFor { .. }
        | ExprKind::MacroCall { .. }
        | ExprKind::QuoteExpr(_)
        | ExprKind::QuoteItems(_) => false,
    }
}

pub(super) fn rewrite_old_to_prev_in_block(blk: &mut Block, old_map: &BTreeMap<String, String>) {
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                rewrite_old_to_prev_in_expr(value, old_map);
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_old_to_prev_in_expr(target, old_map);
                rewrite_old_to_prev_in_expr(value, old_map);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => rewrite_old_to_prev_in_expr(e, old_map),
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        rewrite_old_to_prev_in_expr(t, old_map);
    }
}

pub(super) fn rewrite_old_to_prev_in_expr(expr: &mut Expr, old_map: &BTreeMap<String, String>) {
    match &mut expr.kind {
        ExprKind::Old(inner) => {
            if let Some(p) = expr_simple_path(inner) {
                if let Some(prev) = old_map.get(&p) {
                    expr.kind = ExprKind::Ident(prev.clone());
                }
            }
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index {
            target: left,
            index: right,
        }
        | ExprKind::Range {
            start: left,
            end: right,
        } => {
            rewrite_old_to_prev_in_expr(left, old_map);
            rewrite_old_to_prev_in_expr(right, old_map);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            rewrite_old_to_prev_in_expr(inner, old_map);
        }
        ExprKind::Call { callee, args } => {
            rewrite_old_to_prev_in_expr(callee, old_map);
            for a in args {
                rewrite_old_to_prev_in_expr(&mut a.value, old_map);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                rewrite_old_to_prev_in_expr(e, old_map);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, e) in fields {
                rewrite_old_to_prev_in_expr(e, old_map);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            rewrite_old_to_prev_in_expr(cond, old_map);
            rewrite_old_to_prev_in_block(then_block, old_map);
            if let Some(eb) = else_branch {
                rewrite_old_to_prev_in_expr(eb, old_map);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_old_to_prev_in_expr(scrutinee, old_map);
            for a in arms {
                if let Some(g) = &mut a.guard {
                    rewrite_old_to_prev_in_expr(g, old_map);
                }
                rewrite_old_to_prev_in_expr(&mut a.body, old_map);
            }
        }
        ExprKind::Block(b) => rewrite_old_to_prev_in_block(b, old_map),
        ExprKind::Quantifier { lo, hi, body, .. } => {
            rewrite_old_to_prev_in_expr(lo, old_map);
            rewrite_old_to_prev_in_expr(hi, old_map);
            rewrite_old_to_prev_in_expr(body, old_map);
        }
        _ => {}
    }
}

pub(super) fn block_contains_old(blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => expr_contains_old(value),
        Stmt::Assign { target, value, .. } => {
            expr_contains_old(target) || expr_contains_old(value)
        }
        Stmt::Return { value: Some(e), .. }
        | Stmt::Assert { cond: e, .. }
        | Stmt::Expr { expr: e, .. } => expr_contains_old(e),
        Stmt::While { cond, body, .. } => expr_contains_old(cond) || block_contains_old(body),
        Stmt::For { iter, body, .. } => expr_contains_old(iter) || block_contains_old(body),
        Stmt::Mutate { body, .. }
        | Stmt::Phase { body, .. }
        | Stmt::Defer { body, .. }
        | Stmt::Ghost { body, .. } => {
            block_contains_old(body)
        }
        _ => false,
    }) || blk.tail.as_deref().is_some_and(expr_contains_old)
}

pub(super) fn expr_contains_old(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Old(_) => true,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index {
            target: left,
            index: right,
        }
        | ExprKind::Range {
            start: left,
            end: right,
        } => expr_contains_old(left) || expr_contains_old(right),
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => expr_contains_old(inner),
        ExprKind::Call { callee, args } => {
            expr_contains_old(callee) || args.iter().any(|a| expr_contains_old(&a.value))
        }
        ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
            es.iter().any(expr_contains_old)
        }
        ExprKind::RecordLit { fields, .. } => fields.iter().any(|(_, e)| expr_contains_old(e)),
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
            expr_contains_old(cond)
                || block_contains_old(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_old)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_old(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_contains_old)
                        || expr_contains_old(&a.body)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => block_contains_old(b),
        ExprKind::ComptimeFor { iter, body, .. } => {
            expr_contains_old(iter) || block_contains_old(body)
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            expr_contains_old(lo) || expr_contains_old(hi) || expr_contains_old(body)
        }
        ExprKind::Lambda { body, .. } => expr_contains_old(body),
        _ => false,
    }
}

pub(super) fn block_contains_break(blk: &Block) -> bool {
    for s in &blk.stmts {
        match s {
            Stmt::Break { .. } => return true,
            Stmt::Expr { expr, .. } => {
                if expr_contains_break(expr) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(expr_contains_break)
}

pub(super) fn expr_contains_break(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { then_block, else_branch, .. } => {
            block_contains_break(then_block)
                || else_branch.as_deref().is_some_and(expr_contains_break)
        }
        ExprKind::Match { arms, .. } => arms.iter().any(|a| expr_contains_break(&a.body)),
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_contains_break(b),
        _ => false,
    }
}

pub(super) fn assign_op_to_binop(op: AssignOp) -> Option<BinOp> {
    match op {
        AssignOp::Set => None,
        AssignOp::AddSet => Some(BinOp::Add),
        AssignOp::SubSet => Some(BinOp::Sub),
        AssignOp::MulSet => Some(BinOp::Mul),
        AssignOp::DivSet => Some(BinOp::Div),
        AssignOp::BitAndSet => Some(BinOp::BitAnd),
        AssignOp::BitOrSet => Some(BinOp::BitOr),
        AssignOp::BitXorSet => Some(BinOp::BitXor),
        AssignOp::ShlSet => Some(BinOp::Shl),
        AssignOp::ShrSet => Some(BinOp::Shr),
    }
}

pub(super) fn pattern_is_irrefutable(pat: &Pattern) -> bool {
    match pat {
        Pattern::Wildcard(_) | Pattern::Ident(_, _) => true,
        Pattern::Tuple(pats, _) => pats.iter().all(pattern_is_irrefutable),
        _ => false,
    }
}

pub(super) fn collect_pattern_bindings(pat: &Pattern, out: &mut BTreeSet<String>) {
    crate::l0::collect_pattern_bindings(pat, out);
}

pub(super) fn block_always_diverges(blk: &Block) -> bool {
    if blk.stmts.iter().any(|s| {
        matches!(
            s,
            Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. }
        )
    }) {
        return true;
    }
    if let Some(tail) = &blk.tail {
        if let ExprKind::If {
            then_block,
            else_branch: Some(eb),
            ..
        } = &tail.kind
        {
            return block_always_diverges(then_block) && expr_always_diverges(eb);
        }
    }
    false
}

pub(super) fn expr_always_diverges(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Block(b) => block_always_diverges(b),
        ExprKind::If {
            then_block,
            else_branch: Some(eb),
            ..
        } => block_always_diverges(then_block) && expr_always_diverges(eb),
        _ => false,
    }
}

pub(super) fn expr_mentions_ident(expr: &Expr, ident: &str) -> bool {
    let prefix = format!("{}.", ident);
    match &expr.kind {
        ExprKind::Ident(s) => s == ident || s.starts_with(&prefix),
        ExprKind::Field { target, .. } => expr_mentions_ident(target, ident),
        ExprKind::Index { target, index } => {
            let arr_match = matches!(&target.kind, ExprKind::Ident(s) if format!("__arr__{}", s) == ident || s == ident);
            arr_match || expr_mentions_ident(target, ident) || expr_mentions_ident(index, ident)
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            expr_mentions_ident(lo, ident)
                || expr_mentions_ident(hi, ident)
                || (var != ident && expr_mentions_ident(body, ident))
        }
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_ident(left, ident) || expr_mentions_ident(right, ident)
        }
        ExprKind::Unary { expr: inner, .. } => expr_mentions_ident(inner, ident),
        ExprKind::Call { args, .. } => args.iter().any(|a| expr_mentions_ident(&a.value, ident)),
        _ => false,
    }
}

pub(super) fn substitute_expr_idents(expr: &Expr, map: &BTreeMap<String, Expr>) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Ident(s) => {
            if let Some(repl) = map.get(s) {
                return repl.clone();
            }
            expr.kind.clone()
        }
        ExprKind::Field { target, field } => ExprKind::Field {
            target: Box::new(substitute_expr_idents(target, map)),
            field: field.clone(),
        },
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(substitute_expr_idents(left, map)),
            right: Box::new(substitute_expr_idents(right, map)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_expr_idents(inner, map)),
        },
        ExprKind::Old(inner) => ExprKind::Old(Box::new(substitute_expr_idents(inner, map))),
        ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
            expr: Box::new(substitute_expr_idents(inner, map)),
            ty: ty.clone(),
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(substitute_expr_idents(target, map)),
            index: Box::new(substitute_expr_idents(index, map)),
        },
        ExprKind::Quantifier {
            is_forall,
            var,
            lo,
            hi,
            body,
        } => {
            let mut inner_map = map.clone();
            inner_map.remove(var);
            ExprKind::Quantifier {
                is_forall: *is_forall,
                var: var.clone(),
                lo: Box::new(substitute_expr_idents(lo, map)),
                hi: Box::new(substitute_expr_idents(hi, map)),
                body: Box::new(substitute_expr_idents(body, &inner_map)),
            }
        }
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: callee.clone(),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: substitute_expr_idents(&a.value, map),
                })
                .collect(),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

pub(super) fn substitute_field_idents(expr: &Expr, fields: &[FieldDecl], prefix: &str) -> Expr {
    let field_set: BTreeSet<&str> = fields.iter().map(|f| f.name.as_str()).collect();
    fn rewrite(e: &Expr, fields: &BTreeSet<&str>, prefix: &str) -> Expr {
        let kind = match &e.kind {
            ExprKind::Ident(s) if fields.contains(s.as_str()) => ExprKind::Field {
                target: Box::new(Expr {
                    kind: ExprKind::Ident(prefix.to_string()),
                    span: e.span,
                }),
                field: s.clone(),
            },
            ExprKind::Field { target, field } => {
                if matches!(&target.kind, ExprKind::Ident(b) if b == "self") {
                    ExprKind::Field {
                        target: Box::new(Expr {
                            kind: ExprKind::Ident(prefix.to_string()),
                            span: target.span,
                        }),
                        field: field.clone(),
                    }
                } else {
                    ExprKind::Field {
                        target: Box::new(rewrite(target, fields, prefix)),
                        field: field.clone(),
                    }
                }
            }
            ExprKind::Binary { op, left, right } => ExprKind::Binary {
                op: *op,
                left: Box::new(rewrite(left, fields, prefix)),
                right: Box::new(rewrite(right, fields, prefix)),
            },
            ExprKind::Unary { op, expr } => ExprKind::Unary {
                op: *op,
                expr: Box::new(rewrite(expr, fields, prefix)),
            },
            ExprKind::Index { target, index } => ExprKind::Index {
                target: Box::new(rewrite(target, fields, prefix)),
                index: Box::new(rewrite(index, fields, prefix)),
            },
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => ExprKind::If {
                cond: Box::new(rewrite(cond, fields, prefix)),
                then_block: Block {
                    stmts: then_block.stmts.clone(),
                    tail: then_block
                        .tail
                        .as_ref()
                        .map(|t| Box::new(rewrite(t, fields, prefix))),
                    span: then_block.span,
                },
                else_branch: else_branch
                    .as_ref()
                    .map(|eb| Box::new(rewrite(eb, fields, prefix))),
            },
            ExprKind::Quantifier {
                is_forall,
                var,
                lo,
                hi,
                body,
            } => {
                let mut inner_fields = fields.clone();
                inner_fields.remove(var.as_str());
                ExprKind::Quantifier {
                    is_forall: *is_forall,
                    var: var.clone(),
                    lo: Box::new(rewrite(lo, fields, prefix)),
                    hi: Box::new(rewrite(hi, fields, prefix)),
                    body: Box::new(rewrite(body, &inner_fields, prefix)),
                }
            }
            ExprKind::Call { callee, args } => ExprKind::Call {
                callee: callee.clone(),
                args: args
                    .iter()
                    .map(|a| CallArg {
                        name: a.name.clone(),
                        value: rewrite(&a.value, fields, prefix),
                    })
                    .collect(),
            },
            other => other.clone(),
        };
        Expr { kind, span: e.span }
    }
    rewrite(expr, &field_set, prefix)
}

pub(super) fn substitute_self_fields(expr: &Expr) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(s) = &target.kind {
                if s == "self" {
                    return Expr {
                        kind: ExprKind::Ident(field.clone()),
                        span: expr.span,
                    };
                }
            }
            expr.kind.clone()
        }
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(substitute_self_fields(left)),
            right: Box::new(substitute_self_fields(right)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_self_fields(inner)),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

pub(super) fn collect_expr_float_refs(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                out.insert(format!("{}.{}", base, field));
            }
        }
        ExprKind::Old(inner) => collect_expr_float_refs(inner, out),
        ExprKind::Unary { expr: inner, .. } | ExprKind::Cast { expr: inner, .. } => {
            collect_expr_float_refs(inner, out);
        }
        ExprKind::Binary { left, right, .. } => {
            collect_expr_float_refs(left, out);
            collect_expr_float_refs(right, out);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                collect_expr_float_refs(&a.value, out);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            collect_expr_float_refs(cond, out);
            if let Some(t) = &then_block.tail {
                collect_expr_float_refs(t, out);
            }
            if let Some(e) = else_branch {
                collect_expr_float_refs(e, out);
            }
        }
        ExprKind::Block(b) => {
            if let Some(t) = &b.tail {
                collect_expr_float_refs(t, out);
            }
        }
        _ => {}
    }
}

pub(super) fn expr_contains_quantifier(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Quantifier { .. } => true,
        ExprKind::Binary { left, right, .. } => {
            expr_contains_quantifier(left) || expr_contains_quantifier(right)
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::Old(inner) => expr_contains_quantifier(inner),
        ExprKind::Field { target, .. } => expr_contains_quantifier(target),
        ExprKind::Index { target, index } => {
            expr_contains_quantifier(target) || expr_contains_quantifier(index)
        }
        ExprKind::Call { callee, args } => {
            expr_contains_quantifier(callee)
                || args.iter().any(|a| expr_contains_quantifier(&a.value))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_contains_quantifier(cond)
                || block_contains_quantifier(then_block)
                || else_branch
                    .as_deref()
                    .is_some_and(expr_contains_quantifier)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_quantifier(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_contains_quantifier)
                        || expr_contains_quantifier(&a.body)
                })
        }
        ExprKind::Block(b) => block_contains_quantifier(b),
        _ => false,
    }
}

pub(super) fn block_contains_quantifier(blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } => expr_contains_quantifier(value),
        Stmt::Return { value: Some(e), .. } | Stmt::Expr { expr: e, .. } => {
            expr_contains_quantifier(e)
        }
        _ => false,
    }) || blk.tail.as_deref().is_some_and(expr_contains_quantifier)
}

pub(super) fn apply_mutate_block_symbolic(
    var: &str,
    blk: &Block,
    sym_fields: &mut BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    mutated_any: &mut bool,
) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Assign {
                target, op, value, ..
            } => {
                if let ExprKind::Field { target: obj, field } = &target.kind {
                    if matches!(&obj.kind, ExprKind::Ident(s) if s == var) {
                        let mut subst = BTreeMap::new();
                        for (k, v) in sym_fields.iter() {
                            subst.insert(format!("{}.{}", var, k), v.clone());
                            subst.insert(k.clone(), v.clone());
                        }
                        if let Ok(rhs) = crate::smt::encode_expr_with_reals(value, &subst, real_vars) {
                            let cur = sym_fields
                                .get(field)
                                .cloned()
                                .unwrap_or_else(|| crate::smt::smt_ident(&format!("{}.{}", var, field)));
                            let is_real_field = real_vars.contains(&format!("{}.{}", var, field))
                                || real_vars.contains(&crate::smt::smt_ident(&format!("{}.{}", var, field)));
                            let updated = match op {
                                AssignOp::Set => rhs,
                                AssignOp::AddSet => format!("(+ {} {})", cur, rhs),
                                AssignOp::SubSet => format!("(- {} {})", cur, rhs),
                                AssignOp::MulSet => format!("(* {} {})", cur, rhs),
                                AssignOp::DivSet => {
                                    if is_real_field {
                                        format!("(/ {} {})", cur, rhs)
                                    } else {
                                        crate::smt::encode_smt_tdiv(&cur, &rhs)
                                    }
                                }
                                AssignOp::BitAndSet
                                | AssignOp::BitOrSet
                                | AssignOp::BitXorSet
                                | AssignOp::ShlSet
                                | AssignOp::ShrSet => cur,
                            };
                            sym_fields.insert(field.clone(), updated);
                            *mutated_any = true;
                        }
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                apply_mutate_expr_symbolic(var, expr, sym_fields, real_vars, mutated_any);
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        apply_mutate_expr_symbolic(var, tail, sym_fields, real_vars, mutated_any);
    }
}

pub(super) fn apply_mutate_expr_symbolic(
    var: &str,
    expr: &Expr,
    sym_fields: &mut BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    mutated_any: &mut bool,
) {
    match &expr.kind {
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let mut subst = BTreeMap::new();
            for (k, v) in sym_fields.iter() {
                subst.insert(format!("{}.{}", var, k), v.clone());
                subst.insert(k.clone(), v.clone());
            }
            let Ok(cond_smt) = crate::smt::encode_expr_with_reals(cond, &subst, real_vars) else {
                return;
            };
            let mut then_fields = sym_fields.clone();
            let mut else_fields = sym_fields.clone();
            let mut m1 = false;
            let mut m2 = false;
            apply_mutate_block_symbolic(var, then_block, &mut then_fields, real_vars, &mut m1);
            if let Some(eb) = else_branch {
                apply_mutate_expr_symbolic(var, eb, &mut else_fields, real_vars, &mut m2);
            }
            if m1 || m2 {
                *mutated_any = true;
                let keys: Vec<String> = sym_fields.keys().cloned().collect();
                for k in keys {
                    let t = &then_fields[&k];
                    let e = &else_fields[&k];
                    if t != e {
                        sym_fields.insert(k, format!("(ite {} {} {})", cond_smt, t, e));
                    }
                }
            }
        }
        ExprKind::Block(b) => {
            apply_mutate_block_symbolic(var, b, sym_fields, real_vars, mutated_any)
        }
        _ => {}
    }
}

pub(super) fn eval_const_int(
    expr: &Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    layout: &LayoutEngine,
) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Ident(s) => consts.get(s).and_then(|(_, iv, _)| *iv),
        ExprKind::Cast { expr: inner, ty } => {
            let v = eval_const_int(inner, consts, layout)?;
            if let TypeExpr::Named { name, .. } = layout.resolve_alias(ty) {
                if let Some(sk) = ScalarKind::from_name(&name) {
                    return Some(match sk {
                        ScalarKind::I8 => (v as i8) as i64,
                        ScalarKind::I16 => (v as i16) as i64,
                        ScalarKind::I32 => (v as i32) as i64,
                        ScalarKind::U8 => (v as u8) as i64,
                        ScalarKind::U16 => (v as u16) as i64,
                        ScalarKind::U32 => (v as u32) as i64,
                        _ => v,
                    });
                }
            }
            Some(v)
        }
        ExprKind::Unary { op, expr: inner } => {
            let v = eval_const_int(inner, consts, layout)?;
            match op {
                UnOp::Neg => Some(v.wrapping_neg()),
                UnOp::BitNot => Some(!v),
                UnOp::Not => None,
            }
        }
        ExprKind::Binary { op, left, right } => {
            let l = eval_const_int(left, consts, layout)?;
            let r = eval_const_int(right, consts, layout)?;
            match op {
                BinOp::Add => Some(l.wrapping_add(r)),
                BinOp::Sub => Some(l.wrapping_sub(r)),
                BinOp::Mul => Some(l.wrapping_mul(r)),
                BinOp::Div if r != 0 => Some(l.wrapping_div(r)),
                BinOp::Mod if r != 0 => Some(l.wrapping_rem(r)),
                BinOp::BitAnd => Some(l & r),
                BinOp::BitOr => Some(l | r),
                BinOp::BitXor => Some(l ^ r),
                BinOp::Shl => Some(l.wrapping_shl(r as u32)),
                BinOp::Shr => Some(l.wrapping_shr(r as u32)),
                _ => None,
            }
        }
        ExprKind::Call { callee, args } => match &callee.kind {
            ExprKind::GenericInst { expr: inner, type_args } if args.is_empty() => {
                if let ExprKind::Ident(fn_name) = &inner.kind {
                    if let Some(ta) = type_args.first() {
                        if fn_name == "size_of" {
                            return Some(layout.size_and_align(ta).0 as i64);
                        }
                        if fn_name == "align_of" {
                            return Some(layout.size_and_align(ta).1 as i64);
                        }
                    }
                }
                None
            }
            ExprKind::Ident(fn_name) if fn_name == "offset_of" && args.len() == 2 => {
                if let (ExprKind::Ident(tname), ExprKind::Str(fname)) =
                    (&args[0].value.kind, &args[1].value.kind)
                {
                    return layout.offset_of(tname, fname).map(|o| o as i64);
                }
                None
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn eval_const_float(
    expr: &Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
) -> Option<f64> {
    let no_shadow = BTreeSet::new();
    eval_const_float_for_scalar(expr, consts, &no_shadow, Some(ScalarKind::F64))
}

pub(super) fn eval_const_float_for_scalar(
    expr: &Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    shadowed_consts: &BTreeSet<String>,
    scalar: Option<ScalarKind>,
) -> Option<f64> {
    match scalar {
        Some(ScalarKind::F64) | None => match &expr.kind {
            ExprKind::Float(f) => Some(*f),
            ExprKind::Ident(s) => {
                if shadowed_consts.contains(s) {
                    None
                } else {
                    consts.get(s).and_then(|(_, _, fv)| *fv)
                }
            }
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                eval_const_float_for_scalar(inner, consts, shadowed_consts, Some(ScalarKind::F64))
                    .map(|v| -v)
            }
            ExprKind::Binary { op, left, right } => {
                let l = eval_const_float_for_scalar(
                    left,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F64),
                )?;
                let r = eval_const_float_for_scalar(
                    right,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F64),
                )?;
                match op {
                    BinOp::Add => Some(l + r),
                    BinOp::Sub => Some(l - r),
                    BinOp::Mul => Some(l * r),
                    BinOp::Div => Some(l / r),
                    _ => None,
                }
            }
            _ => None,
        },
        Some(ScalarKind::F32) => match &expr.kind {
            ExprKind::Float(f) => Some((*f as f32) as f64),
            ExprKind::Ident(s) => {
                if shadowed_consts.contains(s) {
                    None
                } else {
                    consts
                        .get(s)
                        .and_then(|(_, _, fv)| fv.map(|v| (v as f32) as f64))
                }
            }
            ExprKind::Unary { op: UnOp::Neg, expr: inner } => {
                eval_const_float_for_scalar(inner, consts, shadowed_consts, Some(ScalarKind::F32))
                    .map(|v| (-(v as f32)) as f64)
            }
            ExprKind::Binary { op, left, right } => {
                let l = eval_const_float_for_scalar(
                    left,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F32),
                )? as f32;
                let r = eval_const_float_for_scalar(
                    right,
                    consts,
                    shadowed_consts,
                    Some(ScalarKind::F32),
                )? as f32;
                let res = match op {
                    BinOp::Add => l + r,
                    BinOp::Sub => l - r,
                    BinOp::Mul => l * r,
                    BinOp::Div => l / r,
                    _ => return None,
                };
                Some(res as f64)
            }
            _ => None,
        },
        // `Float16` / `BFloat16`: never fabricate an `f64` constant result!
        _ => None,
    }
}

pub(super) fn eval_float_term(expr: &Expr, self_val: f64) -> Option<f64> {
    match &expr.kind {
        ExprKind::Float(f) => Some(*f),
        ExprKind::Int(n) => Some(*n as f64),
        ExprKind::Ident(s) if s == "self" => Some(self_val),
        ExprKind::Unary { op: UnOp::Neg, expr: inner } => eval_float_term(inner, self_val).map(|v| -v),
        ExprKind::Binary { op, left, right } => {
            let l = eval_float_term(left, self_val)?;
            let r = eval_float_term(right, self_val)?;
            match op {
                BinOp::Add => Some(l + r),
                BinOp::Sub => Some(l - r),
                BinOp::Mul => Some(l * r),
                BinOp::Div => Some(l / r),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn check_float_refinement_l0(pred: &Expr, self_val: f64) -> Option<bool> {
    match &pred.kind {
        ExprKind::Binary { op, left, right } => match op {
            BinOp::And => Some(
                check_float_refinement_l0(left, self_val)?
                    && check_float_refinement_l0(right, self_val)?,
            ),
            BinOp::Or => Some(
                check_float_refinement_l0(left, self_val)?
                    || check_float_refinement_l0(right, self_val)?,
            ),
            BinOp::Lt => Some(eval_float_term(left, self_val)? < eval_float_term(right, self_val)?),
            BinOp::Le => Some(eval_float_term(left, self_val)? <= eval_float_term(right, self_val)?),
            BinOp::Gt => Some(eval_float_term(left, self_val)? > eval_float_term(right, self_val)?),
            BinOp::Ge => Some(eval_float_term(left, self_val)? >= eval_float_term(right, self_val)?),
            BinOp::Eq => Some(eval_float_term(left, self_val)? == eval_float_term(right, self_val)?),
            BinOp::Ne => Some(eval_float_term(left, self_val)? != eval_float_term(right, self_val)?),
            _ => None,
        },
        ExprKind::Unary { op: UnOp::Not, expr: inner } => {
            check_float_refinement_l0(inner, self_val).map(|b| !b)
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite") && args.len() == 1 =>
        {
            Some(eval_float_term(&args[0].value, self_val)?.is_finite())
        }
        _ => None,
    }
}

/// Strictly sound float interval predicate check for `self in [lo, hi]` (with finite `lo <= hi`).
/// Unlike naive endpoint evaluation (which is unsound for non-convex predicates like `self != 0.0`
/// on `[-1.0, 1.0]`), this only returns `Some(true)` when EVERY `x in [lo, hi]` satisfies `pred`.
pub(super) fn check_float_interval_l0(pred: &Expr, lo: f64, hi: f64) -> Option<bool> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return None;
    }
    fn const_float(e: &Expr) -> Option<f64> {
        match &e.kind {
            ExprKind::Float(x) if x.is_finite() => Some(*x),
            ExprKind::Int(n) => Some(*n as f64),
            ExprKind::Unary { op: UnOp::Neg, expr } => const_float(expr).map(|v| -v),
            _ => None,
        }
    }
    let is_self = |e: &Expr| matches!(&e.kind, ExprKind::Ident(s) if s == "self");
    match &pred.kind {
        ExprKind::Binary { op: BinOp::And, left, right } => Some(
            check_float_interval_l0(left, lo, hi)? && check_float_interval_l0(right, lo, hi)?,
        ),
        ExprKind::Binary { op: BinOp::Or, left, right } => {
            if check_float_interval_l0(left, lo, hi) == Some(true)
                || check_float_interval_l0(right, lo, hi) == Some(true)
            {
                Some(true)
            } else {
                None
            }
        }
        ExprKind::Binary { op, left, right } => {
            let (norm_op, c) = if is_self(left) {
                (*op, const_float(right)?)
            } else if is_self(right) {
                let flipped = match op {
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Le => BinOp::Ge,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::Ge => BinOp::Le,
                    BinOp::Eq => BinOp::Eq,
                    BinOp::Ne => BinOp::Ne,
                    _ => return None,
                };
                (flipped, const_float(left)?)
            } else {
                return None;
            };
            match norm_op {
                BinOp::Ge => Some(lo >= c),
                BinOp::Gt => Some(lo > c),
                BinOp::Le => Some(hi <= c),
                BinOp::Lt => Some(hi < c),
                BinOp::Eq => Some(lo == c && hi == c),
                BinOp::Ne => Some(hi < c || lo > c),
                _ => None,
            }
        }
        ExprKind::Call { callee, args }
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite")
                && args.len() == 1
                && is_self(&args[0].value) =>
        {
            Some(true)
        }
        _ => None,
    }
}

pub(super) fn is_reserved_verifier_local(name: &str) -> bool {
    matches!(name, "result" | "self") || name.contains("__")
}

pub(super) fn collect_all_idents_pattern(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            out.insert(s.clone());
        }
        Pattern::Variant { binding: Some(b), .. } => {
            out.insert(b.clone());
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_all_idents_pattern(p, out);
            }
        }
        _ => {}
    }
}

pub(super) fn collect_all_idents_block(blk: &Block, out: &mut BTreeSet<String>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                out.insert(name.clone());
                collect_all_idents_expr(value, out);
            }
            Stmt::LetTuple { names, value, .. } => {
                for n in names {
                    out.insert(n.clone());
                }
                collect_all_idents_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_all_idents_expr(target, out);
                collect_all_idents_expr(value, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => {
                collect_all_idents_expr(e, out);
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                out.insert(target.clone());
                collect_all_idents_block(body, out);
            }
            Stmt::While {
                cond,
                invariants,
                decreases,
                body,
                ..
            } => {
                collect_all_idents_expr(cond, out);
                for inv in invariants {
                    collect_all_idents_expr(inv, out);
                }
                if let Some(dec) = decreases {
                    collect_all_idents_expr(dec, out);
                }
                collect_all_idents_block(body, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                match binding {
                    ForBinding::Ident(v) => {
                        out.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            out.insert(v.clone());
                        }
                    }
                }
                collect_all_idents_expr(iter, out);
                collect_all_idents_block(body, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_all_idents_block(body, out);
            }
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_all_idents_expr(tail, out);
    }
}

pub(super) fn collect_all_idents_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            collect_all_idents_expr(left, out);
            collect_all_idents_expr(right, out);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            collect_all_idents_expr(inner, out);
        }
        ExprKind::Call { callee, args } => {
            collect_all_idents_expr(callee, out);
            for a in args {
                collect_all_idents_expr(&a.value, out);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            for p in params {
                out.insert(p.name.clone());
            }
            collect_all_idents_expr(body, out);
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, e) in fields {
                collect_all_idents_expr(e, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
            for e in es {
                collect_all_idents_expr(e, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_all_idents_expr(cond, out);
            collect_all_idents_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_all_idents_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_all_idents_expr(scrutinee, out);
            for a in arms {
                for p in &a.patterns {
                    collect_all_idents_pattern(p, out);
                }
                if let Some(g) = &a.guard {
                    collect_all_idents_expr(g, out);
                }
                collect_all_idents_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_all_idents_block(b, out);
        }
        ExprKind::ComptimeFor { binding, iter, body } => {
            out.insert(binding.clone());
            collect_all_idents_expr(iter, out);
            collect_all_idents_block(body, out);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            out.insert(var.clone());
            collect_all_idents_expr(lo, out);
            collect_all_idents_expr(hi, out);
            collect_all_idents_expr(body, out);
        }
        _ => {}
    }
}

pub(super) fn premise_mentions_target(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    target: &str,
) -> bool {
    let mut pvars = BTreeSet::new();
    collect_expr_var_refs(expr, subst, &mut pvars);
    pvars.iter().any(|k| crate::l0::key_matches_var(k, target))
}

pub(super) fn insert_var_and_root(v: &str, out: &mut BTreeSet<String>) {
    out.insert(v.to_string());
    if let Some((root, _)) = v.split_once('.') {
        out.insert(root.to_string());
    }
    for pfx in ["__len__", "__arr__", "__set__"] {
        if let Some(rest) = v.strip_prefix(pfx) {
            out.insert(rest.to_string());
            if let Some((root, _)) = rest.split_once("__") {
                if !root.is_empty() {
                    out.insert(root.to_string());
                }
            }
        }
    }
}

pub(super) fn collect_expr_var_refs_block(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    out: &mut BTreeSet<String>,
) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_expr_var_refs(value, subst, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_expr_var_refs(target, subst, out);
                collect_expr_var_refs(value, subst, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => {
                collect_expr_var_refs(e, subst, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_var_refs(cond, subst, out);
                collect_expr_var_refs_block(body, subst, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_expr_var_refs(iter, subst, out);
                collect_expr_var_refs_block(body, subst, out);
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                insert_var_and_root(target, out);
                collect_expr_var_refs_block(body, subst, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_expr_var_refs_block(body, subst, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_expr_var_refs(t, subst, out);
    }
}

pub(super) fn collect_expr_var_refs(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if let Some(rep) = subst.get(s) {
                insert_var_and_root(rep, out);
            } else {
                insert_var_and_root(s, out);
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(b) = &target.kind {
                let base = subst.get(b).map(|s| s.as_str()).unwrap_or(b.as_str());
                insert_var_and_root(&format!("{}.{}", base, field), out);
                insert_var_and_root(base, out);
            } else {
                collect_expr_var_refs(target, subst, out);
            }
        }
        ExprKind::Old(inner) => {
            if let Some(p) = expr_simple_path(inner) {
                out.insert(format!("old__{}", p.replace('.', "__")));
            }
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::Await(inner)
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. } => {
            collect_expr_var_refs(inner, subst, out);
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Range {
            start: left,
            end: right,
        } => {
            collect_expr_var_refs(left, subst, out);
            collect_expr_var_refs(right, subst, out);
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, fexpr) in fields {
                collect_expr_var_refs(fexpr, subst, out);
            }
        }
        ExprKind::Tuple(elems) | ExprKind::List(elems) | ExprKind::MacroCall { args: elems, .. } => {
            for e in elems {
                collect_expr_var_refs(e, subst, out);
            }
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len") && args.len() == 1 {
                if let Some(lp) = expr_simple_path(&args[0].value) {
                    out.insert(format!("__len__{}", lp.replace('.', "__")));
                }
            } else if !matches!(&callee.kind, ExprKind::Ident(_)) {
                collect_expr_var_refs(callee, subst, out);
            }
            for a in args {
                collect_expr_var_refs(&a.value, subst, out);
            }
        }
        ExprKind::Index { target, index } => {
            if let Some(lp) = expr_simple_path(target) {
                let ak = if lp.starts_with("__arr__") {
                    lp
                } else {
                    format!("__arr__{}", lp.replace('.', "__"))
                };
                out.insert(ak);
            }
            collect_expr_var_refs(target, subst, out);
            collect_expr_var_refs(index, subst, out);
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
            collect_expr_var_refs(cond, subst, out);
            collect_expr_var_refs_block(then_block, subst, out);
            if let Some(eb) = else_branch {
                collect_expr_var_refs(eb, subst, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_var_refs(scrutinee, subst, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_expr_var_refs(g, subst, out);
                }
                collect_expr_var_refs(&a.body, subst, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_expr_var_refs_block(b, subst, out);
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            collect_expr_var_refs(iter, subst, out);
            collect_expr_var_refs_block(body, subst, out);
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            collect_expr_var_refs(lo, subst, out);
            collect_expr_var_refs(hi, subst, out);
            collect_expr_var_refs(body, subst, out);
        }
        ExprKind::Lambda { body, .. } => {
            collect_expr_var_refs(body, subst, out);
        }
        _ => {}
    }
}

pub(super) fn is_untyped_int_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_) => true,
        ExprKind::Unary {
            op: UnOp::Neg | UnOp::BitNot,
            expr: inner,
        } => is_untyped_int_expr(inner),
        ExprKind::Binary { op, left, right }
            if matches!(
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
            ) =>
        {
            is_untyped_int_expr(left) && is_untyped_int_expr(right)
        }
        _ => false,
    }
}

pub(super) fn is_untyped_float_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Float(_) => true,
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => is_untyped_float_expr(inner),
        _ => false,
    }
}

pub(super) fn strip_pkg_prefix(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("__p") {
        if let Some(idx) = rest.find("__") {
            if idx > 0 && rest[..idx].bytes().all(|b| b.is_ascii_digit()) {
                return &rest[idx + 2..];
            }
        }
    }
    name
}

pub(super) fn root_assign_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, .. }
        | ExprKind::Index { target, .. }
        | ExprKind::TupleIndex { target, .. } => root_assign_ident(target),
        _ => None,
    }
}

pub(super) fn collect_mutated_captured_idents_expr(
    expr: &Expr,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Binary { left, right, .. } => {
            collect_mutated_captured_idents_expr(left, bound, out);
            collect_mutated_captured_idents_expr(right, bound, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => collect_mutated_captured_idents_expr(e, bound, out),
        ExprKind::Call { callee, args } => {
            collect_mutated_captured_idents_expr(callee, bound, out);
            for a in args {
                collect_mutated_captured_idents_expr(&a.value, bound, out);
            }
        }
        ExprKind::Index { target, index } => {
            collect_mutated_captured_idents_expr(target, bound, out);
            collect_mutated_captured_idents_expr(index, bound, out);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_mutated_captured_idents_expr(e, bound, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_mutated_captured_idents_expr(v, bound, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_mutated_captured_idents_expr(cond, bound, out);
            collect_mutated_captured_idents_block(then_block, bound, out);
            if let Some(eb) = else_branch {
                collect_mutated_captured_idents_expr(eb, bound, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            collect_mutated_captured_idents_block(b, bound, out);
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_mutated_captured_idents_expr(scrutinee, bound, out);
            for arm in arms {
                let mut arm_bound = bound.clone();
                for p in &arm.patterns {
                    collect_pattern_bindings(p, &mut arm_bound);
                }
                if let Some(g) = &arm.guard {
                    collect_mutated_captured_idents_expr(g, &mut arm_bound, out);
                }
                collect_mutated_captured_idents_expr(&arm.body, &mut arm_bound, out);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            let mut inner_bound = bound.clone();
            for p in params {
                inner_bound.insert(p.name.clone());
            }
            collect_mutated_captured_idents_expr(body, &mut inner_bound, out);
        }
        _ => {}
    }
}

pub(super) fn collect_mutated_captured_idents_block(
    blk: &Block,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let saved = bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_mutated_captured_idents_expr(value, bound, out);
                bound.insert(name.clone());
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_mutated_captured_idents_expr(value, bound, out);
                for n in names {
                    bound.insert(n.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                if let Some(root) = root_assign_ident(target) {
                    if !bound.contains(&root) {
                        out.insert(root);
                    }
                }
                collect_mutated_captured_idents_expr(target, bound, out);
                collect_mutated_captured_idents_expr(value, bound, out);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Assert { cond: expr, .. }
            | Stmt::Return { value: Some(expr), .. } => {
                collect_mutated_captured_idents_expr(expr, bound, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_mutated_captured_idents_expr(cond, bound, out);
                collect_mutated_captured_idents_block(body, bound, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_mutated_captured_idents_expr(iter, bound, out);
                let mut fb = bound.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        fb.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            fb.insert(v.clone());
                        }
                    }
                }
                collect_mutated_captured_idents_block(body, &mut fb, out);
            }
            Stmt::Defer { body, .. }
            | Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_mutated_captured_idents_block(body, bound, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_mutated_captured_idents_expr(t, bound, out);
    }
    *bound = saved;
}

pub(super) fn collect_captured_idents_expr(
    expr: &Expr,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            if !bound.contains(s) {
                out.insert(s.clone());
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_captured_idents_expr(left, bound, out);
            collect_captured_idents_expr(right, bound, out);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => collect_captured_idents_expr(e, bound, out),
        ExprKind::Call { callee, args } => {
            collect_captured_idents_expr(callee, bound, out);
            for a in args {
                collect_captured_idents_expr(&a.value, bound, out);
            }
        }
        ExprKind::Index { target, index } => {
            collect_captured_idents_expr(target, bound, out);
            collect_captured_idents_expr(index, bound, out);
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_captured_idents_expr(e, bound, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_captured_idents_expr(v, bound, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_captured_idents_expr(cond, bound, out);
            collect_captured_idents_block(then_block, bound, out);
            if let Some(eb) = else_branch {
                collect_captured_idents_expr(eb, bound, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_captured_idents_block(b, bound, out),
        ExprKind::Match { scrutinee, arms } => {
            collect_captured_idents_expr(scrutinee, bound, out);
            for arm in arms {
                let mut arm_bound = bound.clone();
                for p in &arm.patterns {
                    collect_pattern_bindings(p, &mut arm_bound);
                }
                if let Some(g) = &arm.guard {
                    collect_captured_idents_expr(g, &mut arm_bound, out);
                }
                collect_captured_idents_expr(&arm.body, &mut arm_bound, out);
            }
        }
        _ => {}
    }
}

pub(super) fn collect_captured_idents_block(
    blk: &Block,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let saved = bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_captured_idents_expr(value, bound, out);
                bound.insert(name.clone());
            }
            Stmt::Assign { target, value, .. } => {
                collect_captured_idents_expr(target, bound, out);
                collect_captured_idents_expr(value, bound, out);
            }
            Stmt::Expr { expr, .. }
            | Stmt::Assert { cond: expr, .. }
            | Stmt::Return { value: Some(expr), .. } => {
                collect_captured_idents_expr(expr, bound, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_captured_idents_expr(cond, bound, out);
                collect_captured_idents_block(body, bound, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_captured_idents_expr(iter, bound, out);
                collect_captured_idents_block(body, bound, out);
            }
            Stmt::Defer { body, .. }
            | Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_captured_idents_block(body, bound, out);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_captured_idents_expr(t, bound, out);
    }
    *bound = saved;
}

pub(super) fn inline_int_consts_in_block(
    blk: &mut Block,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    bound: &BTreeSet<String>,
) {
    let mut local_bound = bound.clone();
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                inline_int_consts_in_expr(value, consts, &local_bound);
                if name != "_" {
                    local_bound.insert(name.clone());
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                inline_int_consts_in_expr(value, consts, &local_bound);
                for n in names {
                    if n != "_" {
                        local_bound.insert(n.clone());
                    }
                }
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Expr { expr: e, .. }
            | Stmt::Assert { cond: e, .. } => {
                inline_int_consts_in_expr(e, consts, &local_bound);
            }
            Stmt::Assign { value, .. } => {
                inline_int_consts_in_expr(value, consts, &local_bound);
            }
            Stmt::While {
                cond,
                invariants,
                decreases,
                body,
                ..
            } => {
                inline_int_consts_in_expr(cond, consts, &local_bound);
                for inv in invariants {
                    inline_int_consts_in_expr(inv, consts, &local_bound);
                }
                if let Some(dec) = decreases {
                    inline_int_consts_in_expr(dec, consts, &local_bound);
                }
                inline_int_consts_in_block(body, consts, &local_bound);
            }
            Stmt::For { binding, iter, body, .. } => {
                inline_int_consts_in_expr(iter, consts, &local_bound);
                let mut loop_bound = local_bound.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        if v != "_" {
                            loop_bound.insert(v.clone());
                        }
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            if v != "_" {
                                loop_bound.insert(v.clone());
                            }
                        }
                    }
                }
                inline_int_consts_in_block(body, consts, &loop_bound);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        inline_int_consts_in_expr(t, consts, &local_bound);
    }
}

pub(super) fn inline_int_consts_in_expr(
    expr: &mut Expr,
    consts: &BTreeMap<String, (ConstDecl, Option<i64>, Option<f64>)>,
    bound: &BTreeSet<String>,
) {
    if let ExprKind::Ident(name) = &expr.kind {
        if !bound.contains(name) {
            if let Some((_, Some(iv), _)) = consts.get(name) {
                expr.kind = ExprKind::Int(*iv);
                return;
            }
        }
    }
    match &mut expr.kind {
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            inline_int_consts_in_expr(left, consts, bound);
            inline_int_consts_in_expr(right, consts, bound);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e) => inline_int_consts_in_expr(e, consts, bound),
        ExprKind::Call { args, .. } => {
            for a in args {
                inline_int_consts_in_expr(&mut a.value, consts, bound);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            inline_int_consts_in_expr(cond, consts, bound);
            inline_int_consts_in_block(then_block, consts, bound);
            if let Some(eb) = else_branch {
                inline_int_consts_in_expr(eb, consts, bound);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            inline_int_consts_in_expr(scrutinee, consts, bound);
            for a in arms {
                let mut arm_bound = bound.clone();
                for p in &a.patterns {
                    collect_pattern_bindings(p, &mut arm_bound);
                }
                if let Some(g) = &mut a.guard {
                    inline_int_consts_in_expr(g, consts, &arm_bound);
                }
                inline_int_consts_in_expr(&mut a.body, consts, &arm_bound);
            }
        }
        ExprKind::Block(b) => inline_int_consts_in_block(b, consts, bound),
        ExprKind::Lambda { params, body, .. } => {
            let mut lam_bound = bound.clone();
            for p in params {
                if p.name != "_" {
                    lam_bound.insert(p.name.clone());
                }
            }
            inline_int_consts_in_expr(body, consts, &lam_bound);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            inline_int_consts_in_expr(lo, consts, bound);
            inline_int_consts_in_expr(hi, consts, bound);
            let mut q_bound = bound.clone();
            q_bound.insert(var.clone());
            inline_int_consts_in_expr(body, consts, &q_bound);
        }
        _ => {}
    }
}

pub(super) fn expr_simple_path(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let base = expr_simple_path(target)?;
            Some(format!("{}.{}", base, field))
        }
        _ => None,
    }
}

pub(super) fn expr_mentions_self_field(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Field { target, .. } => {
            matches!(&target.kind, ExprKind::Ident(s) if s == "self") || expr_mentions_self_field(target)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_self_field(left) || expr_mentions_self_field(right)
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::Cast { expr: inner, .. } => {
            expr_mentions_self_field(inner)
        }
        ExprKind::Call { callee, args } => {
            expr_mentions_self_field(callee) || args.iter().any(|a| expr_mentions_self_field(&a.value))
        }
        ExprKind::Index { target, index } => {
            expr_mentions_self_field(target) || expr_mentions_self_field(index)
        }
        _ => false,
    }
}

pub(super) fn substitute_self_fields_from_lit(expr: &Expr, fields: &[(String, Expr)]) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Field { target, field } => {
            if matches!(&target.kind, ExprKind::Ident(s) if s == "self") {
                if let Some((_, fval)) = fields.iter().find(|(k, _)| k == field) {
                    return fval.clone();
                }
            }
            ExprKind::Field {
                target: Box::new(substitute_self_fields_from_lit(target, fields)),
                field: field.clone(),
            }
        }
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(substitute_self_fields_from_lit(left, fields)),
            right: Box::new(substitute_self_fields_from_lit(right, fields)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_self_fields_from_lit(inner, fields)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(substitute_self_fields_from_lit(callee, fields)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: substitute_self_fields_from_lit(&a.value, fields),
                })
                .collect(),
        },
        _ => expr.kind.clone(),
    };
    Expr { kind, span: expr.span }
}

impl CheckerCtx {
    /// Soundly synthesizes canonical counting loop invariants (`0 <= i`, `i <= bound`)
    /// for loops like `var i = 0; while i < bound { ...; i += 1 }` when `i` is only incremented
    /// once per iteration by `+ 1` and never mutated via `inout`.
    pub(super) fn synthesize_canonical_loop_invariants(
        &self,
        cond: &Expr,
        body: &Block,
        mutated: &BTreeSet<String>,
        pre_env: &L0Env,
    ) -> Vec<Expr> {
        let mut out = Vec::new();
        let mut pairs: Vec<(String, Expr, Span)> = Vec::new();
        collect_lt_loop_bounds(cond, &mut pairs);
        for (iv, bound_expr, sp) in pairs {
            if !mutated.contains(&iv) {
                continue;
            }
            if mutated.iter().any(|m| expr_mentions_ident(&bound_expr, m)) {
                continue;
            }
            let Some((inc_count, max_step)) = self.analyze_loop_counter_updates(body, &iv) else {
                continue;
            };
            if inc_count == 0 {
                continue;
            }
            let iv_expr = Expr {
                kind: ExprKind::Ident(iv.clone()),
                span: sp,
            };
            let init_abs = pre_env.eval_abs_int(&iv_expr, None);
            if init_abs.interval.min >= 0 && inc_count == 1 && max_step == 1 {
                out.push(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Ge,
                        left: Box::new(iv_expr.clone()),
                        right: Box::new(Expr {
                            kind: ExprKind::Int(0),
                            span: sp,
                        }),
                    },
                    span: sp,
                });
                let le_bound = Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Le,
                        left: Box::new(iv_expr.clone()),
                        right: Box::new(bound_expr),
                    },
                    span: sp,
                };
                if pre_env.check_predicate(&le_bound, None) == L0Result::Proved {
                    out.push(le_bound);
                }
                // H3 Auto-Invariant Synthesis for Accumulators:
                // For `var sum = s0; while i < bound { sum = sum + xs[i]; i += 1 }` where `xs` has
                // refined element bounds `[lo, hi]` (e.g. `List[Percentage]` -> `[0, 100]`), soundly
                // synthesize `s0 + lo * i <= sum` and `sum <= s0 + hi * i`!
                self.synthesize_accumulator_invariants(body, &iv, mutated, pre_env, sp, &mut out);
                // Sound Lockstep Push-Length Auto-Invariant:
                // For `var xs = []; var i = 0; while i < n { ...; xs = push(xs, v); i += 1 }` with no
                // early loop exit and a single unconditional `xs = push(xs, _)` per iteration, soundly
                // synthesize `len(xs) == i` (or `len(xs) == i + (l0 - i0)`), enabling full post-loop
                // bounds-check elimination on `xs[j]` for `j < n`!
                self.synthesize_push_length_invariants(body, &iv, pre_env, sp, &mut out);
            }
        }
        // Masked ring-buffer / hash-probe loop invariant synthesis:
        // If every mutation of `v` inside `body` has the form `v = _ & mask` (with `mask`
        // unmodified in `body` and `mask >= 0` on entry) and `0 <= v <= mask` already holds on
        // entry, then `0 <= v && v <= mask` is a sound inductive loop invariant!
        for v in mutated {
            let mut found_mask: Option<Option<String>> = None;
            collect_masked_loop_var_updates(body, v, &mut found_mask);
            let Some(Some(mask_var)) = found_mask else {
                continue;
            };
            if mutated.contains(&mask_var) || mask_var == *v {
                continue;
            }
            let sp = cond.span;
            let v_expr = Expr {
                kind: ExprKind::Ident(v.clone()),
                span: sp,
            };
            let m_expr = Expr {
                kind: ExprKind::Ident(mask_var.clone()),
                span: sp,
            };
            let m_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(m_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span: sp }),
                },
                span: sp,
            };
            let v_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(v_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span: sp }),
                },
                span: sp,
            };
            let v_le_m = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(v_expr),
                    right: Box::new(m_expr),
                },
                span: sp,
            };
            if pre_env.check_predicate(&m_ge0, None) == L0Result::Proved
                && pre_env.check_predicate(&v_ge0, None) == L0Result::Proved
                && pre_env.check_predicate(&v_le_m, None) == L0Result::Proved
            {
                out.push(v_ge0);
                out.push(v_le_m);
            }
        }
        // Monotonic non-negative step loop invariant synthesis:
        // For any mutated variable `v` starting at `v >= lo >= 0` whose ONLY updates inside `body`
        // are `v += step` (or `v = v + step`) with loop-invariant non-negative `step >= 0` and no
        // `inout` escape, soundly synthesize `v >= lo` (e.g. `var p = 2; while p*p <= limit { ...; p += 1 }`
        // -> `p >= 2`, and `var m = p*p; while m <= limit { flags[m] = 0; m += p }` -> `m >= 0`)!
        self.synthesize_monotonic_step_invariants(body, mutated, pre_env, cond.span, &mut out);
        // Monotonic countdown loop invariant synthesis (zero-annotation reverse loops):
        // For any mutated variable `v` whose ONLY updates inside `body` are `v -= step` (or
        // `v = v - step`) with loop-invariant non-negative `step >= 0` and no `inout` escape,
        // soundly preserve every entry upper bound (`v <= hi`, `v < n`, `v < len(xs)`, `v <= len(xs)`).
        self.synthesize_monotonic_dec_invariants(body, mutated, pre_env, cond.span, &mut out);
        out
    }

    fn synthesize_monotonic_step_invariants(
        &self,
        body: &Block,
        mutated: &BTreeSet<String>,
        pre_env: &L0Env,
        sp: Span,
        out: &mut Vec<Expr>,
    ) {
        fn check_block_monotonic(
            blk: &Block,
            v: &str,
            mutated: &BTreeSet<String>,
            pre_env: &L0Env,
            saw_inc: &mut bool,
        ) -> bool {
            for s in &blk.stmts {
                match s {
                    Stmt::Assign { target, op, value, .. } => {
                        if let ExprKind::Ident(lhs) = &target.kind {
                            if lhs == v {
                                match op {
                                    AssignOp::AddSet => {
                                        if mutated.iter().any(|m| expr_mentions_ident(value, m)) {
                                            return false;
                                        }
                                        if pre_env.eval_abs_int(value, None).interval.min < 0 {
                                            return false;
                                        }
                                        *saw_inc = true;
                                    }
                                    AssignOp::Set => {
                                        if let ExprKind::Binary { op: BinOp::Add, left, right } = &value.kind {
                                            let step = if matches!(&left.kind, ExprKind::Ident(s) if s == v) {
                                                Some(right.as_ref())
                                            } else if matches!(&right.kind, ExprKind::Ident(s) if s == v) {
                                                Some(left.as_ref())
                                            } else {
                                                None
                                            };
                                            let Some(step_expr) = step else { return false };
                                            if mutated.iter().any(|m| expr_mentions_ident(step_expr, m)) {
                                                return false;
                                            }
                                            if pre_env.eval_abs_int(step_expr, None).interval.min < 0 {
                                                return false;
                                            }
                                            *saw_inc = true;
                                        } else {
                                            return false;
                                        }
                                    }
                                    _ => return false,
                                }
                            }
                        }
                        if !check_expr_no_escape_v(value, v, mutated, pre_env, saw_inc) {
                            return false;
                        }
                    }
                    Stmt::Let { value, .. } => {
                        if !check_expr_no_escape_v(value, v, mutated, pre_env, saw_inc) {
                            return false;
                        }
                    }
                    Stmt::Expr { expr, .. } => {
                        if !check_expr_no_escape_v(expr, v, mutated, pre_env, saw_inc) {
                            return false;
                        }
                    }
                    Stmt::While { cond, body: wb, .. } => {
                        if !check_expr_no_escape_v(cond, v, mutated, pre_env, saw_inc)
                            || !check_block_monotonic(wb, v, mutated, pre_env, saw_inc)
                        {
                            return false;
                        }
                    }
                    Stmt::For { iter, body: fb, .. } => {
                        if !check_expr_no_escape_v(iter, v, mutated, pre_env, saw_inc)
                            || !check_block_monotonic(fb, v, mutated, pre_env, saw_inc)
                        {
                            return false;
                        }
                    }
                    Stmt::Mutate { target, body: mb, .. } => {
                        if target == v || !check_block_monotonic(mb, v, mutated, pre_env, saw_inc) {
                            return false;
                        }
                    }
                    Stmt::Phase { body: pb, .. } => {
                        if !check_block_monotonic(pb, v, mutated, pre_env, saw_inc) {
                            return false;
                        }
                    }
                    Stmt::Return { value: Some(e), .. } => {
                        if !check_expr_no_escape_v(e, v, mutated, pre_env, saw_inc) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(tail) = &blk.tail {
                if !check_expr_no_escape_v(tail, v, mutated, pre_env, saw_inc) {
                    return false;
                }
            }
            true
        }

        fn check_expr_no_escape_v(
            e: &Expr,
            v: &str,
            mutated: &BTreeSet<String>,
            pre_env: &L0Env,
            saw_inc: &mut bool,
        ) -> bool {
            match &e.kind {
                ExprKind::If { cond, then_block, else_branch } => {
                    check_expr_no_escape_v(cond, v, mutated, pre_env, saw_inc)
                        && check_block_monotonic(then_block, v, mutated, pre_env, saw_inc)
                        && else_branch
                            .as_deref()
                            .is_none_or(|eb| check_expr_no_escape_v(eb, v, mutated, pre_env, saw_inc))
                }
                ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                    check_block_monotonic(b, v, mutated, pre_env, saw_inc)
                }
                ExprKind::Match { scrutinee, arms } => {
                    check_expr_no_escape_v(scrutinee, v, mutated, pre_env, saw_inc)
                        && arms
                            .iter()
                            .all(|a| check_expr_no_escape_v(&a.body, v, mutated, pre_env, saw_inc))
                }
                ExprKind::Call { callee, args } => {
                    // Reject if `v` could be passed directly as an `inout` argument to a callee.
                    if args.iter().any(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == v)) {
                        // Safe for pure read-only builtins (`len`, `print`, etc.), conservative reject otherwise.
                        let safe_builtin = matches!(
                            &callee.kind,
                            ExprKind::Ident(fnm)
                                if matches!(fnm.as_str(), "len" | "print" | "wrapping_add" | "wrapping_sub" | "wrapping_mul")
                        );
                        if !safe_builtin {
                            return false;
                        }
                    }
                    check_expr_no_escape_v(callee, v, mutated, pre_env, saw_inc)
                        && args
                            .iter()
                            .all(|a| check_expr_no_escape_v(&a.value, v, mutated, pre_env, saw_inc))
                }
                _ => true,
            }
        }

        for v in mutated {
            if v.contains('.') || v.starts_with("__") {
                continue;
            }
            let v_expr = Expr {
                kind: ExprKind::Ident(v.clone()),
                span: sp,
            };
            let init_min = pre_env.eval_abs_int(&v_expr, None).interval.min;
            if !(0..=(i64::MAX as i128)).contains(&init_min) {
                continue;
            }
            let mut saw_inc = false;
            if !check_block_monotonic(body, v, mutated, pre_env, &mut saw_inc) || !saw_inc {
                continue;
            }
            let lo = init_min as i64;
            let inv_ge = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(v_expr),
                    right: Box::new(Expr { kind: ExprKind::Int(lo), span: sp }),
                },
                span: sp,
            };
            out.push(inv_ge);
        }
    }

    fn synthesize_monotonic_dec_invariants(
        &self,
        body: &Block,
        mutated: &BTreeSet<String>,
        pre_env: &L0Env,
        sp: Span,
        out: &mut Vec<Expr>,
    ) {
        fn check_block_dec(
            blk: &Block,
            v: &str,
            mutated: &BTreeSet<String>,
            pre_env: &L0Env,
            saw_dec: &mut bool,
        ) -> bool {
            for s in &blk.stmts {
                match s {
                    Stmt::Assign { target, op, value, .. } => {
                        if let ExprKind::Ident(lhs) = &target.kind {
                            if lhs == v {
                                match op {
                                    AssignOp::SubSet => {
                                        if mutated.iter().any(|m| expr_mentions_ident(value, m)) {
                                            return false;
                                        }
                                        if pre_env.eval_abs_int(value, None).interval.min < 0 {
                                            return false;
                                        }
                                        *saw_dec = true;
                                    }
                                    AssignOp::Set => {
                                        if let ExprKind::Binary { op: BinOp::Sub, left, right } = &value.kind {
                                            if !matches!(&left.kind, ExprKind::Ident(s) if s == v) {
                                                return false;
                                            }
                                            if mutated.iter().any(|m| expr_mentions_ident(right, m)) {
                                                return false;
                                            }
                                            if pre_env.eval_abs_int(right, None).interval.min < 0 {
                                                return false;
                                            }
                                            *saw_dec = true;
                                        } else {
                                            return false;
                                        }
                                    }
                                    _ => return false,
                                }
                            }
                        }
                        if !check_expr_no_escape_dec(value, v, mutated, pre_env, saw_dec) {
                            return false;
                        }
                    }
                    Stmt::Let { value, .. } => {
                        if !check_expr_no_escape_dec(value, v, mutated, pre_env, saw_dec) {
                            return false;
                        }
                    }
                    Stmt::Expr { expr, .. } => {
                        if !check_expr_no_escape_dec(expr, v, mutated, pre_env, saw_dec) {
                            return false;
                        }
                    }
                    Stmt::While { cond, body: wb, .. } => {
                        if !check_expr_no_escape_dec(cond, v, mutated, pre_env, saw_dec)
                            || !check_block_dec(wb, v, mutated, pre_env, saw_dec)
                        {
                            return false;
                        }
                    }
                    Stmt::For { iter, body: fb, .. } => {
                        if !check_expr_no_escape_dec(iter, v, mutated, pre_env, saw_dec)
                            || !check_block_dec(fb, v, mutated, pre_env, saw_dec)
                        {
                            return false;
                        }
                    }
                    Stmt::Mutate { target, body: mb, .. } => {
                        if target == v || !check_block_dec(mb, v, mutated, pre_env, saw_dec) {
                            return false;
                        }
                    }
                    Stmt::Phase { body: pb, .. } => {
                        if !check_block_dec(pb, v, mutated, pre_env, saw_dec) {
                            return false;
                        }
                    }
                    Stmt::Return { value: Some(e), .. } => {
                        if !check_expr_no_escape_dec(e, v, mutated, pre_env, saw_dec) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(tail) = &blk.tail {
                if !check_expr_no_escape_dec(tail, v, mutated, pre_env, saw_dec) {
                    return false;
                }
            }
            true
        }

        fn check_expr_no_escape_dec(
            e: &Expr,
            v: &str,
            mutated: &BTreeSet<String>,
            pre_env: &L0Env,
            saw_dec: &mut bool,
        ) -> bool {
            match &e.kind {
                ExprKind::If { cond, then_block, else_branch } => {
                    check_expr_no_escape_dec(cond, v, mutated, pre_env, saw_dec)
                        && check_block_dec(then_block, v, mutated, pre_env, saw_dec)
                        && else_branch
                            .as_deref()
                            .is_none_or(|eb| check_expr_no_escape_dec(eb, v, mutated, pre_env, saw_dec))
                }
                ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                    check_block_dec(b, v, mutated, pre_env, saw_dec)
                }
                ExprKind::Match { scrutinee, arms } => {
                    check_expr_no_escape_dec(scrutinee, v, mutated, pre_env, saw_dec)
                        && arms
                            .iter()
                            .all(|a| check_expr_no_escape_dec(&a.body, v, mutated, pre_env, saw_dec))
                }
                ExprKind::Call { callee, args } => {
                    if args.iter().any(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == v)) {
                        let safe_builtin = matches!(
                            &callee.kind,
                            ExprKind::Ident(fnm)
                                if matches!(fnm.as_str(), "len" | "print" | "wrapping_add" | "wrapping_sub" | "wrapping_mul")
                        );
                        if !safe_builtin {
                            return false;
                        }
                    }
                    check_expr_no_escape_dec(callee, v, mutated, pre_env, saw_dec)
                        && args
                            .iter()
                            .all(|a| check_expr_no_escape_dec(&a.value, v, mutated, pre_env, saw_dec))
                }
                _ => true,
            }
        }

        for v in mutated {
            if v.contains('.') || v.starts_with("__") {
                continue;
            }
            let mut saw_dec = false;
            if !check_block_dec(body, v, mutated, pre_env, &mut saw_dec) || !saw_dec {
                continue;
            }
            let v_expr = Expr {
                kind: ExprKind::Ident(v.clone()),
                span: sp,
            };
            let init_max = pre_env.eval_abs_int(&v_expr, None).interval.max;
            if (i64::MIN as i128..=i64::MAX as i128).contains(&init_max) && init_max < i64::MAX as i128 {
                out.push(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Le,
                        left: Box::new(v_expr.clone()),
                        right: Box::new(Expr { kind: ExprKind::Int(init_max as i64), span: sp }),
                    },
                    span: sp,
                });
            }
            for ((a, b), &d) in &pre_env.diffs {
                if a != v || d > 0 {
                    continue;
                }
                let upper_opt: Option<Expr> = if let Some(arr) = b.strip_prefix("__len__") {
                    if !arr.contains("__") && !mutated.contains(arr) {
                        Some(Expr {
                            kind: ExprKind::Call {
                                callee: Box::new(Expr { kind: ExprKind::Ident("len".into()), span: sp }),
                                args: vec![CallArg {
                                    name: None,
                                    value: Expr { kind: ExprKind::Ident(arr.to_string()), span: sp },
                                }],
                            },
                            span: sp,
                        })
                    } else {
                        None
                    }
                } else if !b.starts_with("__") && !b.contains('.') && !mutated.contains(b) {
                    Some(Expr { kind: ExprKind::Ident(b.clone()), span: sp })
                } else {
                    None
                };
                if let Some(ub) = upper_opt {
                    let inv = if d == 0 {
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Le,
                                left: Box::new(v_expr.clone()),
                                right: Box::new(ub),
                            },
                            span: sp,
                        }
                    } else if d == -1 {
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Lt,
                                left: Box::new(v_expr.clone()),
                                right: Box::new(ub),
                            },
                            span: sp,
                        }
                    } else if d > -(1_000_000_i128) {
                        Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Le,
                                left: Box::new(v_expr.clone()),
                                right: Box::new(Expr {
                                    kind: ExprKind::Binary {
                                        op: BinOp::Sub,
                                        left: Box::new(ub),
                                        right: Box::new(Expr { kind: ExprKind::Int((-d) as i64), span: sp }),
                                    },
                                    span: sp,
                                }),
                            },
                            span: sp,
                        }
                    } else {
                        continue;
                    };
                    out.push(inv);
                }
            }
        }
    }

    /// For `v = a & m` (or `m & a`) where `m >= 0` is provable in L0, soundly records
    /// `0 <= v && v <= m` in both `L0Env` and linear `smt_premises`.
    pub(super) fn record_bitand_mask_bounds(
        &self,
        var_name: &str,
        rhs: &Expr,
        span: Span,
        env: &mut L0Env,
        smt_premises: &mut Vec<(Expr, BTreeMap<String, String>)>,
    ) {
        let ExprKind::Binary {
            op: BinOp::BitAnd,
            left,
            right,
        } = &rhs.kind
        else {
            return;
        };
        let mut try_mask = |mask_expr: &Expr| -> bool {
            let m_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(mask_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span }),
                },
                span,
            };
            let m_nonneg = env.eval_abs_int(mask_expr, None).interval.min >= 0
                || env.check_predicate(&m_ge0, None) == L0Result::Proved;
            if !m_nonneg {
                return false;
            }
            let v_expr = Expr {
                kind: ExprKind::Ident(var_name.to_string()),
                span,
            };
            let v_ge0 = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Ge,
                    left: Box::new(v_expr.clone()),
                    right: Box::new(Expr { kind: ExprKind::Int(0), span }),
                },
                span,
            };
            let v_le_m = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(v_expr),
                    right: Box::new(mask_expr.clone()),
                },
                span,
            };
            env.assume_expr(&v_ge0, None);
            env.assume_expr(&v_le_m, None);
            smt_premises.push((v_ge0, BTreeMap::new()));
            if self.expr_smt_encodable(mask_expr) {
                smt_premises.push((v_le_m, BTreeMap::new()));
            }
            true
        };
        if !try_mask(right) {
            let _ = try_mask(left);
        }
    }

    fn synthesize_accumulator_invariants(
        &self,
        body: &Block,
        iv: &str,
        mutated: &BTreeSet<String>,
        pre_env: &L0Env,
        sp: Span,
        out: &mut Vec<Expr>,
    ) {
        let mut updates: BTreeMap<String, Vec<Expr>> = BTreeMap::new();
        for s in &body.stmts {
            if let Stmt::Assign { target, op, value, .. } = s {
                if let ExprKind::Ident(v) = &target.kind {
                    if v == iv {
                        continue;
                    }
                    let delta = match op {
                        AssignOp::AddSet => Some(value.clone()),
                        AssignOp::Set => match &value.kind {
                            ExprKind::Binary { op: BinOp::Add, left, right } => {
                                if matches!(&left.kind, ExprKind::Ident(a) if a == v) {
                                    Some((**right).clone())
                                } else if matches!(&right.kind, ExprKind::Ident(a) if a == v) {
                                    Some((**left).clone())
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(d) = delta {
                        updates.entry(v.clone()).or_default().push(d);
                    } else {
                        // Non-additive mutation disqualifies `v` as a simple accumulator
                        updates.insert(v.clone(), vec![]);
                    }
                }
            }
        }
        for (acc, deltas) in updates {
            if deltas.len() != 1 {
                continue;
            }
            // Ensure `acc` is not mutated elsewhere inside nested blocks/if/while
            if self.count_var_assignments_in_block(body, &acc) != 1 {
                continue;
            }
            let init_abs = pre_env.get_int(&acc);
            if init_abs.interval.min != init_abs.interval.max {
                continue;
            }
            let Ok(s0) = i64::try_from(init_abs.interval.min) else { continue };
            let delta = &deltas[0];
            // Determine sound per-iteration bounds `[lo, hi]` for `delta`
            let bounds: Option<(i64, i64)> = if let ExprKind::Index { target, index } = &delta.kind {
                if let ExprKind::Ident(arr) = &target.kind {
                    if !mutated.contains(arr) && matches!(&index.kind, ExprKind::Ident(idx) if idx == iv) {
                        pre_env.elem_ints.get(arr).and_then(|eabs| {
                            let lo = i64::try_from(eabs.interval.min).ok()?;
                            let hi = i64::try_from(eabs.interval.max).ok()?;
                            if lo > i64::MIN / 2 && hi < i64::MAX / 2 { Some((lo, hi)) } else { None }
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if !mutated.iter().any(|m| expr_mentions_ident(delta, m)) {
                let dabs = pre_env.eval_abs_int(delta, None);
                let lo = i64::try_from(dabs.interval.min).ok();
                let hi = i64::try_from(dabs.interval.max).ok();
                match (lo, hi) {
                    (Some(l), Some(h)) if l > i64::MIN / 2 && h < i64::MAX / 2 => Some((l, h)),
                    _ => None,
                }
            } else {
                None
            };
            let Some((lo, hi)) = bounds else { continue };
            let acc_e = Expr { kind: ExprKind::Ident(acc.clone()), span: sp };
            let iv_e = Expr { kind: ExprKind::Ident(iv.to_string()), span: sp };
            let make_lin = |base: i64, coeff: i64| -> Expr {
                let mul = if coeff == 0 {
                    Expr { kind: ExprKind::Int(0), span: sp }
                } else if coeff == 1 {
                    iv_e.clone()
                } else {
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Mul,
                            left: Box::new(Expr { kind: ExprKind::Int(coeff), span: sp }),
                            right: Box::new(iv_e.clone()),
                        },
                        span: sp,
                    }
                };
                if base == 0 {
                    mul
                } else if coeff == 0 {
                    Expr { kind: ExprKind::Int(base), span: sp }
                } else {
                    Expr {
                        kind: ExprKind::Binary {
                            op: BinOp::Add,
                            left: Box::new(Expr { kind: ExprKind::Int(base), span: sp }),
                            right: Box::new(mul),
                        },
                        span: sp,
                    }
                }
            };
            out.push(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(make_lin(s0, lo)),
                    right: Box::new(acc_e.clone()),
                },
                span: sp,
            });
            out.push(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Le,
                    left: Box::new(acc_e),
                    right: Box::new(make_lin(s0, hi)),
                },
                span: sp,
            });
        }
    }

    fn synthesize_push_length_invariants(
        &self,
        body: &Block,
        iv: &str,
        pre_env: &L0Env,
        sp: Span,
        out: &mut Vec<Expr>,
    ) {
        fn block_has_early_exit(blk: &Block, in_inner_loop: bool) -> bool {
            for s in &blk.stmts {
                match s {
                    Stmt::Return { .. } => return true,
                    Stmt::Break { .. } | Stmt::Continue { .. } if !in_inner_loop => return true,
                    Stmt::While { cond, body, .. } => {
                        if expr_has_early_exit(cond, in_inner_loop)
                            || block_has_early_exit(body, true)
                        {
                            return true;
                        }
                    }
                    Stmt::For { iter, body, .. } => {
                        if expr_has_early_exit(iter, in_inner_loop)
                            || block_has_early_exit(body, true)
                        {
                            return true;
                        }
                    }
                    Stmt::Mutate { body, .. }
                    | Stmt::Phase { body, .. }
                    | Stmt::Defer { body, .. } => {
                        if block_has_early_exit(body, in_inner_loop) {
                            return true;
                        }
                    }
                    Stmt::Let { value, .. }
                    | Stmt::LetTuple { value, .. }
                    | Stmt::Assign { value, .. }
                    | Stmt::Expr { expr: value, .. }
                    | Stmt::Assert { cond: value, .. } => {
                        if expr_has_early_exit(value, in_inner_loop) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            blk.tail
                .as_deref()
                .is_some_and(|t| expr_has_early_exit(t, in_inner_loop))
        }
        fn expr_has_early_exit(e: &Expr, in_inner_loop: bool) -> bool {
            match &e.kind {
                ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } => {
                    expr_has_early_exit(cond, in_inner_loop)
                        || block_has_early_exit(then_block, in_inner_loop)
                        || else_branch
                            .as_deref()
                            .is_some_and(|eb| expr_has_early_exit(eb, in_inner_loop))
                }
                ExprKind::Match { scrutinee, arms } => {
                    expr_has_early_exit(scrutinee, in_inner_loop)
                        || arms
                            .iter()
                            .any(|a| expr_has_early_exit(&a.body, in_inner_loop))
                }
                ExprKind::Block(b) | ExprKind::Unsafe(b) => block_has_early_exit(b, in_inner_loop),
                ExprKind::Try(_) => true,
                _ => false,
            }
        }
        fn stmt_mutates_or_calls_list(s: &Stmt, xs: &str) -> bool {
            match s {
                Stmt::Let { name, value, .. } => name == xs || expr_mutates_or_calls_list(value, xs),
                Stmt::LetTuple { names, value, .. } => {
                    names.iter().any(|n| n == xs) || expr_mutates_or_calls_list(value, xs)
                }
                Stmt::Assign { target, value, .. } => {
                    matches!(&target.kind, ExprKind::Ident(v) if v == xs)
                        || expr_mutates_or_calls_list(target, xs)
                        || expr_mutates_or_calls_list(value, xs)
                }
                Stmt::Expr { expr, .. } | Stmt::Assert { cond: expr, .. } => {
                    expr_mutates_or_calls_list(expr, xs)
                }
                Stmt::Return { value: Some(v), .. } => expr_mutates_or_calls_list(v, xs),
                Stmt::While { cond, body, .. } => {
                    expr_mutates_or_calls_list(cond, xs)
                        || body.stmts.iter().any(|st| stmt_mutates_or_calls_list(st, xs))
                        || body
                            .tail
                            .as_deref()
                            .is_some_and(|t| expr_mutates_or_calls_list(t, xs))
                }
                Stmt::For { iter, body, .. } => {
                    expr_mutates_or_calls_list(iter, xs)
                        || body.stmts.iter().any(|st| stmt_mutates_or_calls_list(st, xs))
                        || body
                            .tail
                            .as_deref()
                            .is_some_and(|t| expr_mutates_or_calls_list(t, xs))
                }
                Stmt::Mutate { body, .. }
                | Stmt::Phase { body, .. }
                | Stmt::Defer { body, .. } => {
                    body.stmts.iter().any(|st| stmt_mutates_or_calls_list(st, xs))
                        || body
                            .tail
                            .as_deref()
                            .is_some_and(|t| expr_mutates_or_calls_list(t, xs))
                }
                _ => false,
            }
        }
        fn expr_mutates_or_calls_list(e: &Expr, xs: &str) -> bool {
            match &e.kind {
                ExprKind::Call { callee, args } => {
                    if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                        && args.len() == 1
                        && matches!(&args[0].value.kind, ExprKind::Ident(v) if v == xs)
                    {
                        return false;
                    }
                    let receiver_is_xs = matches!(
                        &callee.kind,
                        ExprKind::Field { target, .. } if matches!(&target.kind, ExprKind::Ident(v) if v == xs)
                    );
                    receiver_is_xs
                        || expr_mutates_or_calls_list(callee, xs)
                        || args.iter().any(|a| {
                            matches!(&a.value.kind, ExprKind::Ident(v) if v == xs)
                                || expr_mutates_or_calls_list(&a.value, xs)
                        })
                }
                ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } => {
                    expr_mutates_or_calls_list(cond, xs)
                        || then_block
                            .stmts
                            .iter()
                            .any(|st| stmt_mutates_or_calls_list(st, xs))
                        || then_block
                            .tail
                            .as_deref()
                            .is_some_and(|t| expr_mutates_or_calls_list(t, xs))
                        || else_branch
                            .as_deref()
                            .is_some_and(|eb| expr_mutates_or_calls_list(eb, xs))
                }
                ExprKind::Match { scrutinee, arms } => {
                    expr_mutates_or_calls_list(scrutinee, xs)
                        || arms
                            .iter()
                            .any(|a| expr_mutates_or_calls_list(&a.body, xs))
                }
                ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                    b.stmts.iter().any(|st| stmt_mutates_or_calls_list(st, xs))
                        || b.tail
                            .as_deref()
                            .is_some_and(|t| expr_mutates_or_calls_list(t, xs))
                }
                ExprKind::Binary { left, right, .. } => {
                    expr_mutates_or_calls_list(left, xs) || expr_mutates_or_calls_list(right, xs)
                }
                ExprKind::Unary { expr: inner, .. }
                | ExprKind::Cast { expr: inner, .. }
                | ExprKind::Try(inner) => expr_mutates_or_calls_list(inner, xs),
                ExprKind::Index { target, index } => {
                    expr_mutates_or_calls_list(target, xs) || expr_mutates_or_calls_list(index, xs)
                }
                ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
                    expr_mutates_or_calls_list(target, xs)
                }
                ExprKind::RecordLit { fields, .. } => {
                    fields.iter().any(|(_, v)| expr_mutates_or_calls_list(v, xs))
                }
                ExprKind::List(es) | ExprKind::Tuple(es) => {
                    es.iter().any(|v| expr_mutates_or_calls_list(v, xs))
                }
                _ => false,
            }
        }

        if block_has_early_exit(body, false) {
            return;
        }
        // Require `iv` to have an exact non-negative entry constant AND an unconditional top-level `+1` update.
        let iv_abs = pre_env.get_int(iv);
        if iv_abs.interval.min != iv_abs.interval.max || iv_abs.interval.min < 0 {
            return;
        }
        let Ok(i0) = i64::try_from(iv_abs.interval.min) else {
            return;
        };
        let has_top_level_iv_step = body.stmts.iter().any(|s| match s {
            Stmt::Assign { target, op, value, .. }
                if matches!(&target.kind, ExprKind::Ident(v) if v == iv) =>
            {
                match op {
                    AssignOp::AddSet => matches!(&value.kind, ExprKind::Int(1)),
                    AssignOp::Set => matches!(
                        &value.kind,
                        ExprKind::Binary { op: BinOp::Add, left, right }
                        if (matches!(&left.kind, ExprKind::Ident(a) if a == iv) && matches!(&right.kind, ExprKind::Int(1)))
                            || (matches!(&right.kind, ExprKind::Ident(a) if a == iv) && matches!(&left.kind, ExprKind::Int(1)))
                    ),
                    _ => false,
                }
            }
            _ => false,
        });
        if !has_top_level_iv_step {
            return;
        }

        let mut push_sites: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, s) in body.stmts.iter().enumerate() {
            if let Stmt::Assign {
                target,
                op: AssignOp::Set,
                value,
                ..
            } = s
            {
                if let ExprKind::Ident(xs) = &target.kind {
                    if xs == iv {
                        continue;
                    }
                    if let ExprKind::Call { callee, args } = &value.kind {
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                            && args.len() == 2
                            && matches!(&args[0].value.kind, ExprKind::Ident(s0) if s0 == xs)
                        {
                            push_sites.entry(xs.clone()).or_default().push(idx);
                        }
                    }
                }
            }
        }

        for (xs, sites) in push_sites {
            if sites.len() != 1 {
                continue;
            }
            let push_idx = sites[0];
            // Ensure NO other statement in `body` mutates or passes `xs` to any call, and the pushed
            // value itself doesn't mutate/call `xs`!
            let mut safe = true;
            for (idx, s) in body.stmts.iter().enumerate() {
                if idx == push_idx {
                    if let Stmt::Assign { value, .. } = s {
                        if let ExprKind::Call { args, .. } = &value.kind {
                            if expr_mutates_or_calls_list(&args[1].value, &xs) {
                                safe = false;
                                break;
                            }
                        }
                    }
                } else if stmt_mutates_or_calls_list(s, &xs) {
                    safe = false;
                    break;
                }
            }
            if !safe
                || body
                    .tail
                    .as_deref()
                    .is_some_and(|t| expr_mutates_or_calls_list(t, &xs))
            {
                continue;
            }
            let lk = format!("__len__{}", xs);
            let len_abs = pre_env.get_int(&lk);
            if len_abs.interval.min != len_abs.interval.max || len_abs.interval.min < 0 {
                continue;
            }
            let Ok(l0) = i64::try_from(len_abs.interval.min) else {
                continue;
            };
            let len_e = Expr {
                kind: ExprKind::Call {
                    callee: Box::new(Expr {
                        kind: ExprKind::Ident("len".into()),
                        span: sp,
                    }),
                    args: vec![CallArg {
                        name: None,
                        value: Expr {
                            kind: ExprKind::Ident(xs.clone()),
                            span: sp,
                        },
                    }],
                },
                span: sp,
            };
            let iv_e = Expr {
                kind: ExprKind::Ident(iv.to_string()),
                span: sp,
            };
            let inv = if l0 == i0 {
                Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        left: Box::new(len_e),
                        right: Box::new(iv_e),
                    },
                    span: sp,
                }
            } else if let Some(diff) = l0.checked_sub(i0).filter(|&d| d > 0) {
                Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        left: Box::new(len_e),
                        right: Box::new(Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Add,
                                left: Box::new(iv_e),
                                right: Box::new(Expr {
                                    kind: ExprKind::Int(diff),
                                    span: sp,
                                }),
                            },
                            span: sp,
                        }),
                    },
                    span: sp,
                }
            } else if let Some(diff) = i0.checked_sub(l0).filter(|&d| d > 0) {
                Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::Eq,
                        left: Box::new(Expr {
                            kind: ExprKind::Binary {
                                op: BinOp::Add,
                                left: Box::new(len_e),
                                right: Box::new(Expr {
                                    kind: ExprKind::Int(diff),
                                    span: sp,
                                }),
                            },
                            span: sp,
                        }),
                        right: Box::new(iv_e),
                    },
                    span: sp,
                }
            } else {
                continue;
            };
            out.push(inv);
        }
    }

    fn count_var_assignments_in_block(&self, blk: &Block, var: &str) -> usize {
        let mut n = 0;
        for s in &blk.stmts {
            match s {
                Stmt::Assign { target, .. } => {
                    if matches!(&target.kind, ExprKind::Ident(v) if v == var) {
                        n += 1;
                    }
                }
                Stmt::While { body, .. }
                | Stmt::For { body, .. }
                | Stmt::Mutate { body, .. }
                | Stmt::Phase { body, .. }
                | Stmt::Defer { body, .. } => {
                    n += self.count_var_assignments_in_block(body, var);
                }
                Stmt::Expr { expr, .. } => {
                    if let ExprKind::If { then_block, else_branch, .. } = &expr.kind {
                        n += self.count_var_assignments_in_block(then_block, var);
                        if let Some(eb) = else_branch {
                            if let ExprKind::Block(b) = &eb.kind {
                                n += self.count_var_assignments_in_block(b, var);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        n
    }

    fn analyze_loop_counter_updates(&self, blk: &Block, iv: &str) -> Option<(usize, i64)> {
        let mut count = 0usize;
        let mut max_step = 0i64;
        for s in &blk.stmts {
            match s {
                Stmt::Assign { target, op, value, .. } => {
                    if let ExprKind::Ident(v) = &target.kind {
                        if v == iv {
                            let step = match op {
                                AssignOp::AddSet => match &value.kind {
                                    ExprKind::Int(k) if *k >= 1 => Some(*k),
                                    _ => None,
                                },
                                AssignOp::Set => match &value.kind {
                                    ExprKind::Binary {
                                        op: BinOp::Add,
                                        left,
                                        right,
                                    } => match (&left.kind, &right.kind) {
                                        (ExprKind::Ident(a), ExprKind::Int(k))
                                            if a == iv && *k >= 1 =>
                                        {
                                            Some(*k)
                                        }
                                        (ExprKind::Int(k), ExprKind::Ident(a))
                                            if a == iv && *k >= 1 =>
                                        {
                                            Some(*k)
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                },
                                _ => None,
                            }?;
                            count += 1;
                            max_step = max_step.max(step);
                        }
                    }
                    if self.expr_mutates_via_inout(value, iv) {
                        return None;
                    }
                }
                Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                    if target == iv {
                        return None;
                    }
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::Let { value, .. }
                | Stmt::LetTuple { value, .. }
                | Stmt::Expr { expr: value, .. }
                | Stmt::Assert { cond: value, .. }
                | Stmt::Return { value: Some(value), .. } => {
                    let (c, m) = self.analyze_loop_counter_updates_expr(value, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::While { cond, body, .. } => {
                    if self.expr_mutates_via_inout(cond, iv) {
                        return None;
                    }
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::For { iter, body, .. } => {
                    if self.expr_mutates_via_inout(iter, iv) {
                        return None;
                    }
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                Stmt::Defer { body, .. } => {
                    let (c, m) = self.analyze_loop_counter_updates(body, iv)?;
                    count += c;
                    max_step = max_step.max(m);
                }
                _ => {}
            }
        }
        if let Some(t) = &blk.tail {
            let (c, m) = self.analyze_loop_counter_updates_expr(t, iv)?;
            count += c;
            max_step = max_step.max(m);
        }
        Some((count, max_step))
    }

    fn analyze_loop_counter_updates_expr(&self, expr: &Expr, iv: &str) -> Option<(usize, i64)> {
        if self.expr_mutates_via_inout(expr, iv) {
            return None;
        }
        match &expr.kind {
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                let (ct, mt) = self.analyze_loop_counter_updates(then_block, iv)?;
                let (ce, me) = if let Some(eb) = else_branch {
                    self.analyze_loop_counter_updates_expr(eb, iv)?
                } else {
                    (0, 0)
                };
                // Sound upper bound: at most max(then, else) updates execute along any path.
                Some((ct.max(ce), mt.max(me)))
            }
            ExprKind::Match { arms, .. } => {
                let mut mc = 0usize;
                let mut ms = 0i64;
                for a in arms {
                    let (c, s) = self.analyze_loop_counter_updates_expr(&a.body, iv)?;
                    mc = mc.max(c);
                    ms = ms.max(s);
                }
                Some((mc, ms))
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => self.analyze_loop_counter_updates(b, iv),
            _ => Some((0, 0)),
        }
    }

    fn expr_mutates_via_inout(&self, expr: &Expr, iv: &str) -> bool {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fnm) = &callee.kind {
                    if let Some(fd) = self.all_fns.get(fnm) {
                        for (i, a) in args.iter().enumerate() {
                            if fd.params.get(i).is_some_and(|p| p.is_inout)
                                && matches!(&a.value.kind, ExprKind::Ident(v) if v == iv)
                            {
                                return true;
                            }
                        }
                    }
                }
                self.expr_mutates_via_inout(callee, iv)
                    || args.iter().any(|a| self.expr_mutates_via_inout(&a.value, iv))
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr_mutates_via_inout(left, iv) || self.expr_mutates_via_inout(right, iv)
            }
            ExprKind::Unary { expr: e, .. }
            | ExprKind::Try(e)
            | ExprKind::Await(e)
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::TryCast { expr: e, .. }
            | ExprKind::Field { target: e, .. }
            | ExprKind::TupleIndex { target: e, .. } => self.expr_mutates_via_inout(e, iv),
            ExprKind::Index { target, index } => {
                self.expr_mutates_via_inout(target, iv) || self.expr_mutates_via_inout(index, iv)
            }
            ExprKind::List(es) | ExprKind::Tuple(es) => {
                es.iter().any(|e| self.expr_mutates_via_inout(e, iv))
            }
            ExprKind::RecordLit { fields, .. } => {
                fields.iter().any(|(_, e)| self.expr_mutates_via_inout(e, iv))
            }
            _ => false,
        }
    }
}

pub(super) fn collect_lt_loop_bounds(expr: &Expr, out: &mut Vec<(String, Expr, Span)>) {
    match &expr.kind {
        ExprKind::Binary {
            op: BinOp::And,
            left,
            right,
        } => {
            collect_lt_loop_bounds(left, out);
            collect_lt_loop_bounds(right, out);
        }
        ExprKind::Binary {
            op: BinOp::Lt,
            left,
            right,
        } => {
            if let ExprKind::Ident(iv) = &left.kind {
                out.push((iv.clone(), (**right).clone(), expr.span));
            }
        }
        ExprKind::Binary {
            op: BinOp::Gt,
            left,
            right,
        } => {
            if let ExprKind::Ident(iv) = &right.kind {
                out.push((iv.clone(), (**left).clone(), expr.span));
            }
        }
        _ => {}
    }
}

/// Branch-sensitive L0 integer interval evaluator used by I4 interprocedural pure summary inference:
/// refines `if cond { t } else { e }` with branch-assumed environments so `clamp(x)` infers `[0, 100]`!
pub(super) fn eval_abs_int_branch_sensitive(env: &L0Env, expr: &Expr) -> AbsInt {
    match &expr.kind {
        ExprKind::If {
            cond,
            then_block,
            else_branch: Some(eb),
        } => {
            if then_block.stmts.is_empty() {
                if let Some(then_e) = &then_block.tail {
                    let mut then_env = env.clone();
                    then_env.assume_expr(cond, None);
                    let t_abs = eval_abs_int_branch_sensitive(&then_env, then_e);

                    let mut else_env = env.clone();
                    let neg_cond = Expr {
                        kind: ExprKind::Unary {
                            op: UnOp::Not,
                            expr: cond.clone(),
                        },
                        span: cond.span,
                    };
                    else_env.assume_expr(&neg_cond, None);
                    let e_abs = eval_abs_int_branch_sensitive(&else_env, eb);
                    return t_abs.join(e_abs);
                }
            }
            env.eval_abs_int(expr, None)
        }
        ExprKind::Block(b) if b.stmts.is_empty() => {
            if let Some(t) = &b.tail {
                eval_abs_int_branch_sensitive(env, t)
            } else {
                AbsInt::top()
            }
        }
        _ => env.eval_abs_int(expr, None),
    }
}

/// Removes `is_finite(...)` conjuncts from a float predicate once finiteness is already proved in L0,
/// so Z3's `Real` theory (where all reals are finite) can cleanly prove inequalities like `self > 0.0`.
pub(super) fn strip_is_finite_conjuncts(expr: &Expr) -> Option<Expr> {
    fn is_finite_call(e: &Expr) -> bool {
        matches!(
            &e.kind,
            ExprKind::Call { callee, args }
                if args.len() == 1
                    && matches!(&callee.kind, ExprKind::Ident(f) if f == "is_finite")
        )
    }
    match &expr.kind {
        _ if is_finite_call(expr) => Some(Expr { kind: ExprKind::Bool(true), span: expr.span }),
        ExprKind::Binary { op: BinOp::And, left, right } => {
            let l = strip_is_finite_conjuncts(left);
            let r = strip_is_finite_conjuncts(right);
            if is_finite_call(left) {
                return Some(r.unwrap_or_else(|| (**right).clone()));
            }
            if is_finite_call(right) {
                return Some(l.unwrap_or_else(|| (**left).clone()));
            }
            if l.is_some() || r.is_some() {
                Some(Expr {
                    kind: ExprKind::Binary {
                        op: BinOp::And,
                        left: Box::new(l.unwrap_or_else(|| (**left).clone())),
                        right: Box::new(r.unwrap_or_else(|| (**right).clone())),
                    },
                    span: expr.span,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Inspects all mutations of `var_name` inside `blk`.
/// Sets `*found = Some(Some(mask_ident))` iff every assignment to `var_name` in `blk` has the
/// form `var_name = _ & mask_ident` (or `mask_ident & _`) with the same `mask_ident` and
/// `var_name` is never mutated via any other assignment or call.
pub(super) fn collect_masked_loop_var_updates(blk: &Block, var_name: &str, found: &mut Option<Option<String>>) {
    fn invalidate(found: &mut Option<Option<String>>) {
        *found = Some(None);
    }
    fn record_mask(found: &mut Option<Option<String>>, mask: String) {
        match found {
            None => *found = Some(Some(mask)),
            Some(Some(prev)) if *prev == mask => {}
            _ => *found = Some(None),
        }
    }
    fn visit_expr(e: &Expr, var_name: &str, found: &mut Option<Option<String>>) {
        if matches!(found, Some(None)) {
            return;
        }
        match &e.kind {
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                visit_expr(cond, var_name, found);
                collect_masked_loop_var_updates(then_block, var_name, found);
                if let Some(eb) = else_branch {
                    visit_expr(eb, var_name, found);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                visit_expr(scrutinee, var_name, found);
                for a in arms {
                    if let Some(g) = &a.guard {
                        visit_expr(g, var_name, found);
                    }
                    visit_expr(&a.body, var_name, found);
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                collect_masked_loop_var_updates(b, var_name, found);
            }
            ExprKind::Call { callee, args } => {
                visit_expr(callee, var_name, found);
                for a in args {
                    if matches!(&a.value.kind, ExprKind::Ident(s) if s == var_name) {
                        invalidate(found);
                        return;
                    }
                    visit_expr(&a.value, var_name, found);
                }
            }
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index {
                target: left,
                index: right,
            } => {
                visit_expr(left, var_name, found);
                visit_expr(right, var_name, found);
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. }
            | ExprKind::Cast { expr: inner, .. } => visit_expr(inner, var_name, found),
            ExprKind::List(es) | ExprKind::Tuple(es) => {
                for x in es {
                    visit_expr(x, var_name, found);
                }
            }
            ExprKind::RecordLit { fields, .. } => {
                for (_, x) in fields {
                    visit_expr(x, var_name, found);
                }
            }
            _ => {}
        }
    }
    for s in &blk.stmts {
        if matches!(found, Some(None)) {
            return;
        }
        match s {
            Stmt::Let { name, value, .. } => {
                visit_expr(value, var_name, found);
                if name == var_name {
                    invalidate(found);
                    return;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                visit_expr(value, var_name, found);
                if names.iter().any(|n| n == var_name) {
                    invalidate(found);
                    return;
                }
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                visit_expr(value, var_name, found);
                if matches!(&target.kind, ExprKind::Ident(s) if s == var_name) {
                    if *op == AssignOp::Set {
                        if let ExprKind::Binary {
                            op: BinOp::BitAnd,
                            left,
                            right,
                        } = &value.kind
                        {
                            if let ExprKind::Ident(m) = &right.kind {
                                record_mask(found, m.clone());
                            } else if let ExprKind::Ident(m) = &left.kind {
                                record_mask(found, m.clone());
                            } else {
                                invalidate(found);
                            }
                        } else {
                            invalidate(found);
                        }
                    } else if *op == AssignOp::BitAndSet {
                        if let ExprKind::Ident(m) = &value.kind {
                            record_mask(found, m.clone());
                        } else {
                            invalidate(found);
                        }
                    } else {
                        invalidate(found);
                    }
                } else {
                    visit_expr(target, var_name, found);
                }
            }
            Stmt::While { cond, body, .. } => {
                visit_expr(cond, var_name, found);
                collect_masked_loop_var_updates(body, var_name, found);
            }
            Stmt::For { .. } => {
                invalidate(found);
                return;
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_masked_loop_var_updates(body, var_name, found);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => visit_expr(e, var_name, found),
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        visit_expr(t, var_name, found);
    }
}

pub(super) fn assign_target_root_ident(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, .. }
        | ExprKind::TupleIndex { target, .. }
        | ExprKind::Index { target, .. } => assign_target_root_ident(target),
        _ => None,
    }
}

pub(super) fn collect_assigned_idents_block(blk: &Block, local_bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    let mut bound = local_bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                collect_assigned_idents_expr(value, &bound, out);
                bound.insert(name.clone());
            }
            Stmt::LetTuple { names, value, .. } => {
                collect_assigned_idents_expr(value, &bound, out);
                for n in names {
                    bound.insert(n.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                if let Some(root) = assign_target_root_ident(target) {
                    if !bound.contains(&root) {
                        out.insert(root);
                    }
                }
                collect_assigned_idents_expr(target, &bound, out);
                collect_assigned_idents_expr(value, &bound, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_assigned_idents_expr(cond, &bound, out);
                collect_assigned_idents_block(body, &bound, out);
            }
            Stmt::For { binding, iter, body, .. } => {
                collect_assigned_idents_expr(iter, &bound, out);
                let mut fb = bound.clone();
                match binding {
                    ForBinding::Ident(v) => { fb.insert(v.clone()); }
                    ForBinding::Tuple(vs) => { for v in vs { fb.insert(v.clone()); } }
                }
                collect_assigned_idents_block(body, &fb, out);
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                if !bound.contains(target) {
                    out.insert(target.clone());
                }
                collect_assigned_idents_block(body, &bound, out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_assigned_idents_block(body, &bound, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_assigned_idents_expr(e, &bound, out),
            Stmt::Return { value: None, .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_assigned_idents_expr(t, &bound, out);
    }
}

pub(super) fn collect_assigned_idents_expr(expr: &Expr, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_assigned_idents_block(b, bound, out);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_assigned_idents_expr(cond, bound, out);
            collect_assigned_idents_block(then_block, bound, out);
            if let Some(eb) = else_branch {
                collect_assigned_idents_expr(eb, bound, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_assigned_idents_expr(scrutinee, bound, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_assigned_idents_expr(g, bound, out);
                }
                collect_assigned_idents_expr(&a.body, bound, out);
            }
        }
        ExprKind::Lambda { params, body, .. } => {
            let mut lb = bound.clone();
            for p in params {
                lb.insert(p.name.clone());
            }
            collect_assigned_idents_expr(body, &lb, out);
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_assigned_idents_expr(left, bound, out);
            collect_assigned_idents_expr(right, bound, out);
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
        | ExprKind::ArrayRepeat { value: e, .. } => collect_assigned_idents_expr(e, bound, out),
        ExprKind::Index { target, index } => {
            collect_assigned_idents_expr(target, bound, out);
            collect_assigned_idents_expr(index, bound, out);
        }
        ExprKind::Call { callee, args } => {
            collect_assigned_idents_expr(callee, bound, out);
            for a in args {
                collect_assigned_idents_expr(&a.value, bound, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_assigned_idents_expr(v, bound, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_assigned_idents_expr(e, bound, out);
            }
        }
        _ => {}
    }
}

pub(super) fn collect_lambda_mutated_vars_block(blk: &Block, out: &mut BTreeSet<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => {
                collect_lambda_mutated_vars_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_lambda_mutated_vars_expr(target, out);
                collect_lambda_mutated_vars_expr(value, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_lambda_mutated_vars_expr(cond, out);
                collect_lambda_mutated_vars_block(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_lambda_mutated_vars_expr(iter, out);
                collect_lambda_mutated_vars_block(body, out);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                collect_lambda_mutated_vars_block(body, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_lambda_mutated_vars_expr(e, out),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_lambda_mutated_vars_expr(t, out);
    }
}

pub(super) fn collect_lambda_mutated_vars_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Lambda { params, body, .. } => {
            let bound: BTreeSet<String> = params.iter().map(|p| p.name.clone()).collect();
            collect_assigned_idents_expr(body, &bound, out);
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_lambda_mutated_vars_block(b, out);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            collect_lambda_mutated_vars_expr(cond, out);
            collect_lambda_mutated_vars_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_lambda_mutated_vars_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_lambda_mutated_vars_expr(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_lambda_mutated_vars_expr(g, out);
                }
                collect_lambda_mutated_vars_expr(&a.body, out);
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            collect_lambda_mutated_vars_expr(left, out);
            collect_lambda_mutated_vars_expr(right, out);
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
        | ExprKind::ArrayRepeat { value: e, .. } => collect_lambda_mutated_vars_expr(e, out),
        ExprKind::Index { target, index } => {
            collect_lambda_mutated_vars_expr(target, out);
            collect_lambda_mutated_vars_expr(index, out);
        }
        ExprKind::Call { callee, args } => {
            collect_lambda_mutated_vars_expr(callee, out);
            for a in args {
                collect_lambda_mutated_vars_expr(&a.value, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                collect_lambda_mutated_vars_expr(v, out);
            }
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                collect_lambda_mutated_vars_expr(e, out);
            }
        }
        _ => {}
    }
}
