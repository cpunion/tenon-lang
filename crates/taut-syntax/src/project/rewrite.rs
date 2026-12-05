use super::*;

// =========================================================================
// AST Namespace & Selective-Import Rewriter (with Strict Span Visibility)
// =========================================================================

pub(super) fn record_qualified_span(vis: &mut FileVisibility, span: crate::span::Span, pkgs: Vec<u32>) {
    if !pkgs.is_empty() {
        vis.qualified_spans.insert((span.start, span.end), pkgs);
    }
}

pub(super) fn resolve_qualified_symbol(
    full: &str,
    bindings: &LocalBindings,
) -> Option<(String, Vec<u32>)> {
    if let Some((direct, pkgs)) = bindings.direct_aliases.get(full) {
        return Some((direct.clone(), pkgs.clone()));
    }
    // Try longest matching namespace prefix (supports both `subpkg.Foo` and `pkg.subpkg.Foo`)
    if let Some(dot) = full.rfind('.') {
        let prefix = &full[..dot];
        let leaf = &full[dot + 1..];
        if let Some(exp) = bindings.namespaces.get(prefix) {
            if let Some(actual) = exp.pub_symbols.get(leaf) {
                return Some((actual.clone(), exp.pkgs_for_symbol(leaf)));
            }
            let prefixed = format!("{}_{}", exp.stem, leaf);
            if let Some(actual) = exp.pub_symbols.get(&prefixed) {
                return Some((actual.clone(), exp.pkgs_for_symbol(&prefixed)));
            }
            if exp.all_symbols.contains(leaf) {
                // Keep leaf so verifier emits E0105 on cross-package private access!
                return Some((leaf.to_string(), exp.included_pkgs_vec()));
            }
        }
    }
    // Check enum variant or static type-method prefix like `subpkg.Color.Red` -> `Color.Red`
    let parts: Vec<&str> = full.split('.').collect();
    if parts.len() >= 3 {
        for split in (1..parts.len() - 1).rev() {
            let ns = parts[..split].join(".");
            let ty_name = parts[split];
            if let Some(exp) = bindings.namespaces.get(&ns) {
                if let Some(actual_ty) = exp.pub_symbols.get(ty_name) {
                    let rest = parts[split + 1..].join(".");
                    return Some((format!("{}.{}", actual_ty, rest), exp.pkgs_for_symbol(ty_name)));
                }
            }
        }
    }
    None
}

pub(super) fn rewrite_type_bindings(
    ty: &mut TypeExpr,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
) {
    match ty {
        TypeExpr::Named { name, args, span, .. } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
            for a in args {
                rewrite_type_bindings(a, bindings, vis);
            }
        }
        TypeExpr::Dyn { interface, args, span } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(interface, bindings) {
                *interface = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
            for a in args {
                rewrite_type_bindings(a, bindings, vis);
            }
        }
        TypeExpr::Tuple(es, _) => {
            for e in es {
                rewrite_type_bindings(e, bindings, vis);
            }
        }
        TypeExpr::Fn { params, ret, .. } => {
            for p in params {
                rewrite_type_bindings(p, bindings, vis);
            }
            if let Some(r) = ret {
                rewrite_type_bindings(r, bindings, vis);
            }
        }
        TypeExpr::Array { elem, .. } => rewrite_type_bindings(elem, bindings, vis),
    }
}

pub(super) fn collect_pattern_bindings(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            out.insert(s.clone());
        }
        Pattern::Variant { binding: Some(b), .. } if b != "_" => {
            out.insert(b.clone());
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_pattern_bindings(p, out);
            }
        }
        _ => {}
    }
}

pub(super) fn rewrite_pattern_bindings(
    pat: &mut Pattern,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
) {
    match pat {
        Pattern::Variant { name, span, .. } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
        }
        Pattern::VariantMulti { name, patterns, span } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, *span, pkgs);
            }
            for p in patterns {
                rewrite_pattern_bindings(p, bindings, vis);
            }
        }
        Pattern::Tuple(ps, _) => {
            for p in ps {
                rewrite_pattern_bindings(p, bindings, vis);
            }
        }
        _ => {}
    }
}

pub(super) fn resolve_attr_name_only(raw: &str, bindings: &LocalBindings) -> Option<String> {
    if let Some((ns, member)) = raw.rsplit_once('.') {
        if let Some(dep_exp) = bindings.namespaces.get(ns) {
            if let Some(canon) = dep_exp.pub_attrs.get(member) {
                return Some(canon.clone());
            }
        }
    } else if let Some(canon) = bindings.direct_attrs.get(raw) {
        return Some(canon.clone());
    }
    None
}

pub(super) fn rewrite_attrs(
    attrs: &mut [Attr],
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    attr_diags: &mut Vec<ComptimeDiagnostic>,
) {
    for attr in attrs {
        let orig_name = attr.name.clone();
        if let Some((ns, member)) = orig_name.rsplit_once('.') {
            if let Some(dep_exp) = bindings.namespaces.get(ns) {
                if let Some(canon) = dep_exp.pub_attrs.get(member) {
                    if attr.source_name.is_none() {
                        attr.source_name = Some(orig_name.clone());
                    }
                    attr.name = canon.clone();
                    record_qualified_span(vis, attr.span, dep_exp.pkgs_for_symbol(member));
                } else if dep_exp.all_attrs.contains(member) {
                    attr_diags.push(ComptimeDiagnostic {
                        code: "E0105".into(),
                        message: format!(
                            "attribute `@{}` is private in module `{}` (mark it `pub attr` to export)",
                            orig_name, ns
                        ),
                        span: attr.span,
                        notes: vec![],
                    });
                } else if !crate::is_builtin_attr_name(&orig_name) {
                    let available: Vec<String> = dep_exp.pub_attrs.keys().cloned().collect();
                    let note = if available.is_empty() {
                        format!("module `{}` exports no attributes", ns)
                    } else {
                        format!("available attributes in `{}`: {}", ns, available.join(", "))
                    };
                    attr_diags.push(ComptimeDiagnostic {
                        code: "E0216".into(),
                        message: format!(
                            "unknown attribute `@{}`: module `{}` does not export attribute `{}`",
                            orig_name, ns, member
                        ),
                        span: attr.span,
                        notes: vec![note],
                    });
                }
            }
        } else if let Some(canon) = bindings.direct_attrs.get(&orig_name) {
            if attr.source_name.is_none() {
                attr.source_name = Some(orig_name);
            }
            attr.name = canon.clone();
        }
    }
}

pub(super) fn rewrite_item_bindings(
    item: &mut Item,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    attr_diags: &mut Vec<ComptimeDiagnostic>,
) {
    let empty_locals = BTreeSet::new();
    match item {
        Item::Fn(f) => rewrite_fn_bindings(f, bindings, vis, attr_diags),
        Item::ExternFn(ef) => {
            rewrite_attrs(&mut ef.attrs, bindings, vis, attr_diags);
            for p in &mut ef.params {
                rewrite_type_bindings(&mut p.ty, bindings, vis);
            }
            if let Some(rt) = &mut ef.ret_ty {
                rewrite_type_bindings(rt, bindings, vis);
            }
        }
        Item::TypeAlias(ta) => {
            rewrite_attrs(&mut ta.attrs, bindings, vis, attr_diags);
            rewrite_type_bindings(&mut ta.base, bindings, vis);
            if let Some(p) = &mut ta.predicate {
                let mut locals = BTreeSet::from(["self".to_string()]);
                for tp in &ta.type_params {
                    locals.insert(tp.clone());
                }
                rewrite_expr_bindings(p, bindings, vis, &locals);
            }
        }
        Item::Record(r) => {
            rewrite_attrs(&mut r.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut r.type_param_bounds, bindings);
            let mut field_locals = BTreeSet::from(["self".to_string()]);
            for f in &r.fields {
                field_locals.insert(f.name.clone());
            }
            for f in &mut r.fields {
                rewrite_attrs(&mut f.attrs, bindings, vis, attr_diags);
                rewrite_type_bindings(&mut f.ty, bindings, vis);
                if let Some(p) = &mut f.predicate {
                    rewrite_expr_bindings(p, bindings, vis, &field_locals);
                }
                if let Some(d) = &mut f.default {
                    rewrite_expr_bindings(d, bindings, vis, &empty_locals);
                }
            }
            for w in &mut r.where_clauses {
                rewrite_expr_bindings(w, bindings, vis, &field_locals);
            }
        }
        Item::Enum(e) => {
            rewrite_attrs(&mut e.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut e.type_param_bounds, bindings);
            for v in &mut e.variants {
                for p in &mut v.fields {
                    rewrite_type_bindings(&mut p.ty, bindings, vis);
                }
            }
        }
        Item::Union(u) => {
            rewrite_attrs(&mut u.attrs, bindings, vis, attr_diags);
            for f in &mut u.fields {
                rewrite_type_bindings(&mut f.ty, bindings, vis);
            }
        }
        Item::Bitfield(b) => {
            rewrite_attrs(&mut b.attrs, bindings, vis, attr_diags);
        }
        Item::Interface(iface) => {
            rewrite_attrs(&mut iface.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut iface.type_param_bounds, bindings);
            for m in &mut iface.methods {
                rewrite_attrs(&mut m.attrs, bindings, vis, attr_diags);
                rewrite_type_param_bounds(&mut m.type_param_bounds, bindings);
                let mut locals = BTreeSet::new();
                for p in &mut m.params {
                    rewrite_type_bindings(&mut p.ty, bindings, vis);
                    if let Some(def) = &mut p.default {
                        rewrite_expr_bindings(def, bindings, vis, &empty_locals);
                    }
                    locals.insert(p.name.clone());
                }
                if let Some(rt) = &mut m.ret_ty {
                    rewrite_type_bindings(rt, bindings, vis);
                }
                if let Some(b) = &mut m.default_body {
                    rewrite_block_bindings(b, bindings, vis, &locals);
                }
            }
        }
        Item::Impl(imp) => {
            rewrite_attrs(&mut imp.attrs, bindings, vis, attr_diags);
            rewrite_type_param_bounds(&mut imp.type_param_bounds, bindings);
            if let Some(i) = &mut imp.interface {
                rewrite_type_bindings(i, bindings, vis);
            }
            rewrite_type_bindings(&mut imp.target_ty, bindings, vis);
            for (_, ty) in &mut imp.assoc_bindings {
                rewrite_type_bindings(ty, bindings, vis);
            }
            for m in &mut imp.methods {
                rewrite_fn_bindings(m, bindings, vis, attr_diags);
            }
        }
        Item::Const(c) => {
            rewrite_attrs(&mut c.attrs, bindings, vis, attr_diags);
            rewrite_type_bindings(&mut c.ty, bindings, vis);
            rewrite_expr_bindings(&mut c.value, bindings, vis, &empty_locals);
        }
        Item::ComptimeBlock(b) => rewrite_block_bindings(b, bindings, vis, &empty_locals),
        Item::Macro(m) => {
            rewrite_attrs(&mut m.attrs, bindings, vis, attr_diags);
            let locals: BTreeSet<String> = m.params.iter().cloned().collect();
            rewrite_expr_bindings(&mut m.body, bindings, vis, &locals);
        }
        Item::AttrDecl(a) => {
            rewrite_attrs(&mut a.attrs, bindings, vis, attr_diags);
        }
        Item::MacroCall { args, .. } => {
            for a in args {
                rewrite_expr_bindings(a, bindings, vis, &empty_locals);
            }
        }
        _ => {}
    }
}

pub(super) fn rewrite_type_param_bounds(
    bounds: &mut BTreeMap<String, Vec<String>>,
    bindings: &LocalBindings,
) {
    for blist in bounds.values_mut() {
        for b in blist.iter_mut() {
            if let Some((resolved, _)) = resolve_qualified_symbol(b, bindings) {
                *b = resolved;
            }
        }
    }
}

pub(super) fn rewrite_fn_bindings(
    f: &mut FnDecl,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    attr_diags: &mut Vec<ComptimeDiagnostic>,
) {
    rewrite_attrs(&mut f.attrs, bindings, vis, attr_diags);
    rewrite_type_param_bounds(&mut f.type_param_bounds, bindings);
    let mut locals = BTreeSet::new();
    for p in &mut f.params {
        rewrite_type_bindings(&mut p.ty, bindings, vis);
        if let Some(pr) = &mut p.predicate {
            let mut pl = locals.clone();
            pl.insert("self".into());
            pl.insert(p.name.clone());
            rewrite_expr_bindings(pr, bindings, vis, &pl);
        }
        if let Some(def) = &mut p.default {
            rewrite_expr_bindings(def, bindings, vis, &locals);
        }
        locals.insert(p.name.clone());
    }
    if let Some(rt) = &mut f.ret_ty {
        rewrite_type_bindings(rt, bindings, vis);
    }
    for r in &mut f.requires {
        rewrite_expr_bindings(r, bindings, vis, &locals);
    }
    let mut ensures_locals = locals.clone();
    ensures_locals.insert("result".into());
    for e in &mut f.ensures {
        rewrite_expr_bindings(e, bindings, vis, &ensures_locals);
    }
    rewrite_block_bindings(&mut f.body, bindings, vis, &locals);
}

pub(super) fn rewrite_block_bindings(
    blk: &mut Block,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    outer_locals: &BTreeSet<String>,
) {
    let mut locals = outer_locals.clone();
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { name, ty, value, .. } => {
                if let Some(t) = ty {
                    rewrite_type_bindings(t, bindings, vis);
                }
                rewrite_expr_bindings(value, bindings, vis, &locals);
                locals.insert(name.clone());
            }
            Stmt::LetTuple { names, ty, value, .. } => {
                if let Some(t) = ty {
                    rewrite_type_bindings(t, bindings, vis);
                }
                rewrite_expr_bindings(value, bindings, vis, &locals);
                for n in names {
                    locals.insert(n.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_expr_bindings(target, bindings, vis, &locals);
                rewrite_expr_bindings(value, bindings, vis, &locals);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => rewrite_expr_bindings(e, bindings, vis, &locals),
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                rewrite_block_bindings(body, bindings, vis, &locals)
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                rewrite_expr_bindings(cond, bindings, vis, &locals);
                for inv in invariants {
                    rewrite_expr_bindings(inv, bindings, vis, &locals);
                }
                if let Some(dec) = decreases {
                    rewrite_expr_bindings(dec, bindings, vis, &locals);
                }
                rewrite_block_bindings(body, bindings, vis, &locals);
            }
            Stmt::For { binding, iter, body, .. } => {
                rewrite_expr_bindings(iter, bindings, vis, &locals);
                let mut inner = locals.clone();
                match binding {
                    ForBinding::Ident(v) => {
                        inner.insert(v.clone());
                    }
                    ForBinding::Tuple(vs) => {
                        for v in vs {
                            inner.insert(v.clone());
                        }
                    }
                }
                rewrite_block_bindings(body, bindings, vis, &inner);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        rewrite_expr_bindings(t, bindings, vis, &locals);
    }
}

pub(super) fn flatten_field_chain(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let mut p = flatten_field_chain(target)?;
            p.push('.');
            p.push_str(field);
            Some(p)
        }
        _ => None,
    }
}

pub(super) fn rewrite_expr_bindings(
    expr: &mut Expr,
    bindings: &LocalBindings,
    vis: &mut FileVisibility,
    locals: &BTreeSet<String>,
) {
    // First try full dotted-chain namespace resolution (e.g. `subpkg.add` or `pkg.subpkg.add`),
    // UNLESS the root identifier is shadowed by a local variable/parameter (e.g. `text.trim()`).
    if matches!(&expr.kind, ExprKind::Field { .. }) {
        if let Some(full) = flatten_field_chain(expr) {
            let root_ident = full.split('.').next().unwrap_or("");
            if !locals.contains(root_ident) {
                if let Some((resolved, pkgs)) = resolve_qualified_symbol(&full, bindings) {
                    record_qualified_span(vis, expr.span, pkgs);
                    if let Some((head, tail)) = resolved.split_once('.') {
                        expr.kind = ExprKind::Field {
                            target: Box::new(Expr {
                                kind: ExprKind::Ident(head.to_string()),
                                span: expr.span,
                            }),
                            field: tail.to_string(),
                        };
                    } else {
                        expr.kind = ExprKind::Ident(resolved);
                    }
                    return;
                }
            }
        }
    }
    match &mut expr.kind {
        ExprKind::Ident(s) => {
            if !locals.contains(s.as_str()) {
                if let Some((mapped, pkgs)) = bindings.direct_aliases.get(s.as_str()) {
                    *s = mapped.clone();
                    record_qualified_span(vis, expr.span, pkgs.clone());
                }
            }
        }
        ExprKind::Field { target, .. } => {
            rewrite_expr_bindings(target, bindings, vis, locals);
        }
        ExprKind::GenericInst { expr: inner, type_args } => {
            rewrite_expr_bindings(inner, bindings, vis, locals);
            for ta in type_args {
                rewrite_type_bindings(ta, bindings, vis);
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "attr_id" && args.len() == 1 {
                    if let Some(raw) = flatten_field_chain(&args[0].value) {
                        if let Some(canon) = resolve_attr_name_only(&raw, bindings) {
                            expr.kind = ExprKind::Str(canon);
                            return;
                        }
                    }
                }
            }
            rewrite_expr_bindings(callee, bindings, vis, locals);
            for a in args {
                rewrite_expr_bindings(&mut a.value, bindings, vis, locals);
            }
        }
        ExprKind::MacroCall { name, args } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, expr.span, pkgs);
            }
            for a in args {
                rewrite_expr_bindings(a, bindings, vis, locals);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            rewrite_expr_bindings(left, bindings, vis, locals);
            rewrite_expr_bindings(right, bindings, vis, locals);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner)
        | ExprKind::Try(inner)
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. } => {
            rewrite_expr_bindings(inner, bindings, vis, locals);
        }
        ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
            rewrite_expr_bindings(inner, bindings, vis, locals);
            rewrite_type_bindings(ty, bindings, vis);
        }
        ExprKind::Range { start, end } => {
            rewrite_expr_bindings(start, bindings, vis, locals);
            rewrite_expr_bindings(end, bindings, vis, locals);
        }
        ExprKind::Lambda { params, ret_ty, body } => {
            let mut inner = locals.clone();
            for p in params {
                if let Some(t) = &mut p.ty {
                    rewrite_type_bindings(t, bindings, vis);
                }
                inner.insert(p.name.clone());
            }
            if let Some(rt) = ret_ty {
                rewrite_type_bindings(rt, bindings, vis);
            }
            rewrite_expr_bindings(body, bindings, vis, &inner);
        }
        ExprKind::Index { target, index } => {
            rewrite_expr_bindings(target, bindings, vis, locals);
            rewrite_expr_bindings(index, bindings, vis, locals);
        }
        ExprKind::RecordLit { name, fields, .. } => {
            if let Some((resolved, pkgs)) = resolve_qualified_symbol(name, bindings) {
                *name = resolved;
                record_qualified_span(vis, expr.span, pkgs);
            }
            for (_, v) in fields {
                rewrite_expr_bindings(v, bindings, vis, locals);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                rewrite_expr_bindings(e, bindings, vis, locals);
            }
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
            rewrite_expr_bindings(cond, bindings, vis, locals);
            rewrite_block_bindings(then_block, bindings, vis, locals);
            if let Some(eb) = else_branch {
                rewrite_expr_bindings(eb, bindings, vis, locals);
            }
        }
        ExprKind::ComptimeFor { binding, iter, body, .. } => {
            rewrite_expr_bindings(iter, bindings, vis, locals);
            let mut inner = locals.clone();
            inner.insert(binding.clone());
            rewrite_block_bindings(body, bindings, vis, &inner);
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_expr_bindings(scrutinee, bindings, vis, locals);
            for a in arms {
                let mut arm_locals = locals.clone();
                for p in &mut a.patterns {
                    rewrite_pattern_bindings(p, bindings, vis);
                    collect_pattern_bindings(p, &mut arm_locals);
                }
                if let Some(g) = &mut a.guard {
                    rewrite_expr_bindings(g, bindings, vis, &arm_locals);
                }
                rewrite_expr_bindings(&mut a.body, bindings, vis, &arm_locals);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            rewrite_block_bindings(b, bindings, vis, locals)
        }
        _ => {}
    }
}

