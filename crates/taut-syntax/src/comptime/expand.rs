use super::*;

/// Expand all top-level `comptime { ... }`, top-level `macro!(...)`, expression-level `comptime { ... }`,
/// `comptime if`, `comptime for`, and `name!(...)` macro calls across `program`.
/// Generic `comptime if` / `comptime for` depending on unresolved type parameters are safely
/// preserved for expansion during generic monomorphization (`eval_comptime_in_fn`).
pub fn expand_comptime_and_macros(program: &mut Program) -> Result<(), String> {
    // Pass 1: expand top-level `comptime { ... }` and top-level `name!(...)` (up to 4 rounds for generated items)
    for _round in 0..4 {
        let ctx = ComptimeContext::from_program(program);
        let has_top_ct = program.items.iter().any(|i| {
            matches!(i, Item::ComptimeBlock(_) | Item::MacroCall { .. })
        });
        if !has_top_ct {
            break;
        }
        let old_items = std::mem::take(&mut program.items);
        let mut new_items = Vec::with_capacity(old_items.len());
        for item in old_items {
            match item {
                Item::ComptimeBlock(blk) => {
                    let fid = blk.span.file_id;
                    let mut eval = Evaluator::new(&ctx);
                    let val = eval.eval_block(&blk)?;
                    let generated = splice_items_from_ctval(&val, fid)?;
                    new_items.extend(generated);
                }
                Item::MacroCall { name, args, span } => {
                    let generated = expand_top_level_macro(&ctx, &name, &args, span)?;
                    new_items.extend(generated);
                }
                other => new_items.push(other),
            }
        }
        program.items = new_items;
    }

    // Pass 1b: expand user-defined `@derive_impl(TraitName)` generators on records and enums (ADR-0005).
    // Manual `impl Trait for T` always takes precedence; `@derive_impl(Trait)` takes precedence over built-in `derive.rs`.
    {
        let ctx = ComptimeContext::from_program(program);
        if !ctx.derive_impls.is_empty() {
            let mut existing_explicit_impls: BTreeSet<(String, String)> = BTreeSet::new();
            for item in &program.items {
                if let Item::Impl(imp) = item {
                    if let Some(iface) = &imp.interface {
                        let iname = iface.display_name();
                        existing_explicit_impls
                            .insert((imp.target_ty.display_name(), iname.clone()));
                        if let TypeExpr::Named { name, .. } = &imp.target_ty {
                            existing_explicit_impls.insert((name.clone(), iname));
                        }
                    }
                }
            }
            let mut derived_items = Vec::new();
            for item in &program.items {
                let (tname, attrs, span) = match item {
                    Item::Record(r) => (&r.name, &r.attrs, r.span),
                    Item::Enum(e) => (&e.name, &e.attrs, e.span),
                    _ => continue,
                };
                for attr in attrs {
                    if attr.name != "derive" {
                        continue;
                    }
                    for arg in &attr.args {
                        let ExprKind::Ident(dname) = &arg.value.kind else {
                            continue;
                        };
                        let canonical = match dname.as_str() {
                            "Serialize" => "ToJson",
                            "Deserialize" => "FromJson",
                            other => other,
                        };
                        if existing_explicit_impls.contains(&(tname.clone(), dname.clone()))
                            || existing_explicit_impls.contains(&(tname.clone(), canonical.to_string()))
                        {
                            continue;
                        }
                        if let Some(gen_fn) = ctx.derive_impls.get(dname).or_else(|| ctx.derive_impls.get(canonical)) {
                            let info = ctx.type_info_val(&TypeExpr::Named {
                                name: tname.clone(),
                                version: None,
                                args: Vec::new(),
                                span,
                            });
                            let mut eval = Evaluator::new(&ctx);
                            let val = eval.call_fn(gen_fn, vec![info]).map_err(|e| {
                                format!(
                                    "@derive({}) generator `{}` failed on `{}` at {}: {}",
                                    dname, gen_fn.name, tname, span, e
                                )
                            })?;
                            let items = splice_items_from_ctval(&val, 0)?;
                            if !items.is_empty() {
                                existing_explicit_impls.insert((tname.clone(), dname.clone()));
                                existing_explicit_impls.insert((tname.clone(), canonical.to_string()));
                                for it in &items {
                                    if let Item::Impl(imp) = it {
                                        if let Some(iface) = &imp.interface {
                                            existing_explicit_impls.insert((tname.clone(), iface.display_name()));
                                        }
                                    }
                                }
                                derived_items.extend(items);
                            }
                        }
                    }
                }
            }
            program.items.extend(derived_items);
        }
    }

    // Pass 2: expand expressions/statements/predicates inside all items
    let ctx = ComptimeContext::from_program(program);
    for item in &mut program.items {
        expand_item(&ctx, item)?;
    }

    // Pass 3: run user/stdlib `@comptime.check` static verifier hooks and collect
    // structured diagnostics (`compile_error_at`) + named artifacts (`comptime_emit_artifact`).
    {
        let check_ctx = ComptimeContext::from_program(program);
        if !check_ctx.comptime_checks.is_empty() {
            let mut eval = Evaluator::new(&check_ctx);
            for check_fn in &check_ctx.comptime_checks {
                eval.call_fn(check_fn, Vec::new()).map_err(|e| {
                    format!(
                        "@comptime.check `{}` failed at {}: {}",
                        check_fn.name, check_fn.span, e
                    )
                })?;
            }
            program.comptime_diagnostics.extend(eval.diagnostics);
            for (k, v) in eval.artifacts {
                merge_comptime_artifact(&mut program.comptime_artifacts, k, v);
            }
        }
    }

    // Move declarative `Item::Macro` and compile-time-only `comptime fn` definitions out of
    // runtime `program.items` into `program.comptime_items` so codegen never emits them while
    // LSP / IDE navigation retains exact spans & signatures!
    let mut kept = Vec::with_capacity(program.items.len());
    for item in std::mem::take(&mut program.items) {
        match item {
            Item::Macro(_) => program.comptime_items.push(item),
            Item::Fn(ref f)
                if f.is_comptime
                    || f.attrs
                        .iter()
                        .any(|a| a.name == "derive_impl" || a.name == "comptime.check") =>
            {
                program.comptime_items.push(item)
            }
            other => kept.push(other),
        }
    }
    program.items = kept;
    Ok(())
}

/// Expand any remaining `comptime if` / `comptime for` / `comptime { ... }` / `name!(...)` inside
/// a freshly monomorphized function (called from `taut-codegen` after substituting generic `T`).
pub fn eval_comptime_in_fn(ctx: &ComptimeContext, f: &mut FnDecl) -> Result<(), String> {
    let type_params: BTreeSet<String> = f.type_params.iter().cloned().collect();
    let mut var_types = BTreeMap::new();
    for p in &f.params {
        var_types.insert(p.name.clone(), p.ty.clone());
    }
    for r in &mut f.requires {
        expand_expr(ctx, r, &type_params, &var_types, 0)?;
    }
    for e in &mut f.ensures {
        expand_expr(ctx, e, &type_params, &var_types, 0)?;
    }
    expand_block(ctx, &mut f.body, &type_params, &mut var_types, 0)
}

pub(super) fn splice_items_from_ctval(val: &CtVal, file_id: u32) -> Result<Vec<Item>, String> {
    match val {
        CtVal::QuoteItems(items) => Ok(items.clone()),
        CtVal::Text(src) => {
            if src.trim().is_empty() {
                return Ok(Vec::new());
            }
            let parsed = parse_with_file_id(src, file_id)
                .map_err(|e| format!("comptime generated invalid Taut items ({}):\n{}", e, src))?;
            Ok(parsed.items)
        }
        CtVal::List(elems) => {
            let mut out = Vec::new();
            for e in elems {
                out.extend(splice_items_from_ctval(e, file_id)?);
            }
            Ok(out)
        }
        CtVal::Unit => Ok(Vec::new()),
        other => Err(format!(
            "top-level `comptime` block must return `QuoteItems`, `Text`, or `List[...]` of generated code, got {:?}",
            other
        )),
    }
}

pub(super) fn unwrap_quote_fragment(mut expr: &Expr) -> &Expr {
    while let ExprKind::Block(b) = &expr.kind {
        if b.stmts.is_empty() {
            if let Some(t) = &b.tail {
                expr = t;
                continue;
            }
        }
        break;
    }
    expr
}

pub(super) fn expand_top_level_macro(
    ctx: &ComptimeContext,
    name: &str,
    args: &[Expr],
    span: Span,
) -> Result<Vec<Item>, String> {
    if let Some(fdecl) = ctx.fns.get(name) {
        let mut eval = Evaluator::new(ctx);
        let mut ct_args = Vec::new();
        for a in args {
            ct_args.push(eval.eval_expr(a)?);
        }
        let val = eval.call_fn(fdecl, ct_args)?;
        return splice_items_from_ctval(&val, 0);
    }
    if let Some(mdecl) = ctx.macros.get(name) {
        if mdecl.params.len() != args.len() {
            return Err(format!(
                "macro `{}` expects {} argument(s), got {}",
                name,
                mdecl.params.len(),
                args.len()
            ));
        }
        let mut subst = BTreeMap::new();
        for (p, a) in mdecl.params.iter().zip(args.iter()) {
            subst.insert(p.clone(), a.clone());
        }
        match &unwrap_quote_fragment(&mdecl.body).kind {
            ExprKind::QuoteExpr(_) => {
                return Err(format!(
                    "fragment kind mismatch: macro `{}!` returns `quote expr`, which cannot be expanded in declaration/item position (expected `quote items`) at {}",
                    name, span
                ));
            }
            ExprKind::QuoteItems(qitems) => {
                let mut out_items = qitems.clone();
                let hyg_id = HYGIENE_COUNTER.fetch_add(1, Ordering::Relaxed);
                let param_set: BTreeSet<String> = mdecl.params.iter().cloned().collect();
                for it in &mut out_items {
                    if let Item::Fn(f) = it {
                        let mut renames = BTreeMap::new();
                        hygienize_block(&mut f.body, &param_set, &mut renames, hyg_id);
                        subst_block_params(&mut f.body, &subst);
                    }
                }
                return Ok(out_items);
            }
            _ => {}
        }
        let mut body = mdecl.body.clone();
        subst_expr_params(&mut body, &subst);
        let mut eval = Evaluator::new(ctx);
        let val = eval.eval_expr(&body)?;
        return splice_items_from_ctval(&val, 0);
    }
    Err(format!("unknown top-level macro `{}!` at {}", name, span))
}

pub(super) fn expand_item(ctx: &ComptimeContext, item: &mut Item) -> Result<(), String> {
    let empty_tp = BTreeSet::new();
    match item {
        Item::Fn(f) => {
            let tp: BTreeSet<String> = f.type_params.iter().cloned().collect();
            let mut vt = BTreeMap::new();
            for p in &mut f.params {
                vt.insert(p.name.clone(), p.ty.clone());
                if let Some(pr) = &mut p.predicate {
                    expand_expr(ctx, pr, &tp, &vt, 0)?;
                }
            }
            for r in &mut f.requires {
                expand_expr(ctx, r, &tp, &vt, 0)?;
            }
            for e in &mut f.ensures {
                expand_expr(ctx, e, &tp, &vt, 0)?;
            }
            expand_block(ctx, &mut f.body, &tp, &mut vt, 0)?;
        }
        Item::TypeAlias(ta) => {
            let mut vt = BTreeMap::new();
            vt.insert("self".into(), ta.base.clone());
            if let Some(p) = &mut ta.predicate {
                expand_expr(ctx, p, &empty_tp, &vt, 0)?;
            }
        }
        Item::Record(r) => {
            let tp: BTreeSet<String> = r.type_params.iter().cloned().collect();
            let mut vt = BTreeMap::new();
            for f in &r.fields {
                vt.insert(f.name.clone(), f.ty.clone());
            }
            for f in &mut r.fields {
                let mut fvt = vt.clone();
                fvt.insert("self".into(), f.ty.clone());
                if let Some(p) = &mut f.predicate {
                    expand_expr(ctx, p, &tp, &fvt, 0)?;
                }
                if let Some(d) = &mut f.default {
                    expand_expr(ctx, d, &tp, &vt, 0)?;
                }
            }
            for w in &mut r.where_clauses {
                expand_expr(ctx, w, &tp, &vt, 0)?;
            }
        }
        Item::Impl(imp) => {
            let mut tp: BTreeSet<String> = imp.type_params.iter().cloned().collect();
            for m in &mut imp.methods {
                let mut mtp = tp.clone();
                mtp.extend(m.type_params.iter().cloned());
                let mut mvt = BTreeMap::new();
                mvt.insert("self".into(), imp.target_ty.clone());
                for p in &m.params {
                    mvt.insert(p.name.clone(), p.ty.clone());
                }
                for r in &mut m.requires {
                    expand_expr(ctx, r, &mtp, &mvt, 0)?;
                }
                for e in &mut m.ensures {
                    expand_expr(ctx, e, &mtp, &mvt, 0)?;
                }
                expand_block(ctx, &mut m.body, &mtp, &mut mvt, 0)?;
            }
            let _ = &mut tp;
        }
        Item::Const(c) => {
            let vt = BTreeMap::new();
            expand_expr(ctx, &mut c.value, &empty_tp, &vt, 0)?;
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn expand_block(
    ctx: &ComptimeContext,
    blk: &mut Block,
    type_params: &BTreeSet<String>,
    var_types: &mut BTreeMap<String, TypeExpr>,
    depth: usize,
) -> Result<(), String> {
    let saved = var_types.clone();
    let old_stmts = std::mem::take(&mut blk.stmts);
    let mut new_stmts = Vec::with_capacity(old_stmts.len());
    for mut s in old_stmts {
        match &mut s {
            Stmt::Let { name, ty, value, .. } => {
                expand_expr(ctx, value, type_params, var_types, depth)?;
                let eff = ty
                    .clone()
                    .unwrap_or_else(|| quick_infer_expr_ty(ctx, value, var_types));
                var_types.insert(name.clone(), eff);
                new_stmts.push(s);
            }
            Stmt::LetTuple { names, ty, value, .. } => {
                expand_expr(ctx, value, type_params, var_types, depth)?;
                if let Some(TypeExpr::Tuple(ts, _)) = ty {
                    for (n, t) in names.iter().zip(ts.iter()) {
                        var_types.insert(n.clone(), t.clone());
                    }
                }
                new_stmts.push(s);
            }
            Stmt::Assign { target, value, .. } => {
                expand_expr(ctx, target, type_params, var_types, depth)?;
                expand_expr(ctx, value, type_params, var_types, depth)?;
                new_stmts.push(s);
            }
            Stmt::Return { value: Some(e), .. } | Stmt::Assert { cond: e, .. } => {
                expand_expr(ctx, e, type_params, var_types, depth)?;
                new_stmts.push(s);
            }
            Stmt::Expr { expr, span, .. } => {
                // If `comptime for` is a statement, unroll into flat statements directly!
                if let ExprKind::ComptimeFor { binding, iter, body } = &expr.kind {
                    if !expr_mentions_type_params(iter, type_params) {
                        let unrolled =
                            expand_comptime_for_stmts(ctx, binding, iter, body, type_params, var_types, depth)?;
                        new_stmts.extend(unrolled);
                        continue;
                    }
                }
                expand_expr(ctx, expr, type_params, var_types, depth)?;
                // Flatten `Stmt::Expr(Block(stmts, None))` produced by `comptime if` / `comptime for`
                if let ExprKind::Block(inner) = &expr.kind {
                    if inner.tail.is_none() && inner.stmts.is_empty() {
                        continue;
                    }
                }
                let _ = span;
                new_stmts.push(s);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                expand_block(ctx, body, type_params, var_types, depth)?;
                new_stmts.push(s);
            }
            Stmt::While { cond, body, .. } => {
                expand_expr(ctx, cond, type_params, var_types, depth)?;
                expand_block(ctx, body, type_params, var_types, depth)?;
                new_stmts.push(s);
            }
            Stmt::For { iter, body, .. } => {
                expand_expr(ctx, iter, type_params, var_types, depth)?;
                expand_block(ctx, body, type_params, var_types, depth)?;
                new_stmts.push(s);
            }
            _ => new_stmts.push(s),
        }
    }
    blk.stmts = new_stmts;
    if let Some(tail) = &mut blk.tail {
        expand_expr(ctx, tail, type_params, var_types, depth)?;
    }
    *var_types = saved;
    Ok(())
}

pub(super) fn expand_expr(
    ctx: &ComptimeContext,
    expr: &mut Expr,
    type_params: &BTreeSet<String>,
    var_types: &BTreeMap<String, TypeExpr>,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_MACRO_DEPTH {
        return Err(format!("comptime/macro expansion depth limit ({}) exceeded", MAX_MACRO_DEPTH));
    }
    // Check direct compile-time reflection & build-config calls before mutably borrowing `expr.kind`
    let should_fold_call = match &expr.kind {
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::GenericInst {
                expr: inner,
                type_args,
            } => matches!(
                &inner.kind,
                ExprKind::Ident(fname)
                    if matches!(
                        fname.as_str(),
                        "type_name"
                            | "type_kind"
                            | "field_count"
                            | "field_names"
                            | "has_field"
                            | "size_of_c"
                            | "align_of_c"
                            | "offset_of_c"
                    )
            ) && !type_args.iter().any(|t| type_mentions_type_params(t, type_params)),
            ExprKind::Ident(fname) => {
                matches!(fname.as_str(), "config" | "target_os" | "target_arch")
            }
            _ => false,
        },
        _ => false,
    };
    if should_fold_call {
        let sp = expr.span;
        let mut eval = Evaluator::new(ctx);
        if let Ok(val) = eval.eval_expr(expr) {
            *expr = ctval_to_ast_expr(&val, sp)?;
            return Ok(());
        }
    }
    match &mut expr.kind {
        ExprKind::Comptime(blk) => {
            if block_mentions_type_params(blk, type_params) {
                return Ok(());
            }
            let sp = expr.span;
            let mut eval = Evaluator::new(ctx);
            let val = eval.eval_block(blk)?;
            *expr = ctval_to_ast_expr(&val, sp)?;
            return Ok(());
        }
        ExprKind::ComptimeIf {
            cond,
            then_block,
            else_branch,
        } => {
            if expr_mentions_type_params(cond, type_params) {
                // Defer to generic monomorphization! Do NOT expand unselected branches prematurely!
                return Ok(());
            }
            let sp = expr.span;
            let mut eval = Evaluator::new(ctx);
            let cond_val = eval.eval_expr(cond)?;
            let take_then = match cond_val {
                CtVal::Bool(b) => b,
                other => {
                    return Err(format!(
                        "`comptime if` condition must evaluate to `Bool`, got {:?} at {}",
                        other, cond.span
                    ));
                }
            };
            if take_then {
                let mut chosen = then_block.clone();
                let mut vt = var_types.clone();
                expand_block(ctx, &mut chosen, type_params, &mut vt, depth + 1)?;
                *expr = Expr {
                    kind: ExprKind::Block(chosen),
                    span: sp,
                };
            } else if let Some(eb) = else_branch.take() {
                let mut chosen = *eb;
                expand_expr(ctx, &mut chosen, type_params, var_types, depth + 1)?;
                *expr = chosen;
            } else {
                *expr = Expr {
                    kind: ExprKind::Block(Block {
                        stmts: Vec::new(),
                        tail: None,
                        span: sp,
                    }),
                    span: sp,
                };
            }
            return Ok(());
        }
        ExprKind::ComptimeFor {
            binding,
            iter,
            body,
        } => {
            if expr_mentions_type_params(iter, type_params) {
                return Ok(());
            }
            let sp = expr.span;
            let mut vt = var_types.clone();
            let stmts = expand_comptime_for_stmts(ctx, binding, iter, body, type_params, &mut vt, depth)?;
            *expr = Expr {
                kind: ExprKind::Block(Block {
                    stmts,
                    tail: None,
                    span: sp,
                }),
                span: sp,
            };
            return Ok(());
        }
        ExprKind::MacroCall { name, args } => {
            // First expand any nested macros/comptime inside args
            for a in args.iter_mut() {
                expand_expr(ctx, a, type_params, var_types, depth + 1)?;
            }
            if args.iter().any(|a| expr_mentions_type_params(a, type_params)) && ctx.fns.contains_key(name.as_str()) {
                // Typed generator macro invoked inside generic fn on type param `T`: defer until monomorphization!
                return Ok(());
            }
            let mname = name.clone();
            let margs = args.clone();
            let sp = expr.span;
            let mut expanded = expand_expr_macro(ctx, &mname, &margs, var_types, sp)?;
            expand_expr(ctx, &mut expanded, type_params, var_types, depth + 1)?;
            *expr = expanded;
            return Ok(());
        }
        ExprKind::Call { callee, args } => {
            expand_expr(ctx, callee, type_params, var_types, depth)?;
            for a in args {
                expand_expr(ctx, &mut a.value, type_params, var_types, depth)?;
            }
        }
        ExprKind::Binary { left, right, .. } => {
            expand_expr(ctx, left, type_params, var_types, depth)?;
            expand_expr(ctx, right, type_params, var_types, depth)?;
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
            expand_expr(ctx, inner, type_params, var_types, depth)?;
        }
        ExprKind::Range { start, end } => {
            expand_expr(ctx, start, type_params, var_types, depth)?;
            expand_expr(ctx, end, type_params, var_types, depth)?;
        }
        ExprKind::Lambda { body, .. } => {
            expand_expr(ctx, body, type_params, var_types, depth)?;
        }
        ExprKind::Index { target, index } => {
            expand_expr(ctx, target, type_params, var_types, depth)?;
            expand_expr(ctx, index, type_params, var_types, depth)?;
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                expand_expr(ctx, v, type_params, var_types, depth)?;
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) => {
            for e in es {
                expand_expr(ctx, e, type_params, var_types, depth)?;
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expand_expr(ctx, cond, type_params, var_types, depth)?;
            let mut vt = var_types.clone();
            expand_block(ctx, then_block, type_params, &mut vt, depth)?;
            if let Some(eb) = else_branch {
                expand_expr(ctx, eb, type_params, var_types, depth)?;
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            expand_expr(ctx, scrutinee, type_params, var_types, depth)?;
            for a in arms {
                if let Some(g) = &mut a.guard {
                    expand_expr(ctx, g, type_params, var_types, depth)?;
                }
                expand_expr(ctx, &mut a.body, type_params, var_types, depth)?;
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            let mut vt = var_types.clone();
            expand_block(ctx, b, type_params, &mut vt, depth)?;
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn expand_comptime_for_stmts(
    ctx: &ComptimeContext,
    binding: &str,
    iter: &Expr,
    body: &Block,
    type_params: &BTreeSet<String>,
    var_types: &mut BTreeMap<String, TypeExpr>,
    depth: usize,
) -> Result<Vec<Stmt>, String> {
    let mut eval = Evaluator::new(ctx);
    let iter_val = eval.eval_expr(iter)?;
    let items = match iter_val {
        CtVal::List(xs) => xs,
        other => {
            return Err(format!(
                "`comptime for` iterable must evaluate to a `List`, got {:?} at {}",
                other, iter.span
            ));
        }
    };
    let mut out = Vec::new();
    for item_val in items {
        let mut iter_blk = body.clone();
        subst_ctval_in_block(&mut iter_blk, binding, &item_val);
        expand_block(ctx, &mut iter_blk, type_params, var_types, depth + 1)?;
        out.extend(iter_blk.stmts);
        if let Some(tail) = iter_blk.tail {
            let sp = tail.span;
            out.push(Stmt::Expr {
                expr: *tail,
                is_discard: false,
                span: sp,
            });
        }
    }
    Ok(out)
}

pub(super) fn expand_expr_macro(
    ctx: &ComptimeContext,
    name: &str,
    args: &[Expr],
    var_types: &BTreeMap<String, TypeExpr>,
    span: Span,
) -> Result<Expr, String> {
    // 1. Declarative macro: `macro name(p1, p2) { body }` or `macro name(p1) { quote expr { ... } }`
    if let Some(mdecl) = ctx.macros.get(name) {
        if mdecl.params.len() != args.len() {
            return Err(format!(
                "macro `{}!` expects {} argument(s), got {} at {}",
                name,
                mdecl.params.len(),
                args.len(),
                span
            ));
        }
        let frag = unwrap_quote_fragment(&mdecl.body);
        if matches!(&frag.kind, ExprKind::QuoteItems(_)) {
            return Err(format!(
                "fragment kind mismatch: macro `{}!` returns `quote items`, which cannot be expanded in expression position (expected `quote expr`) at {}",
                name, span
            ));
        }
        let mut subst = BTreeMap::new();
        for (p, a) in mdecl.params.iter().zip(args.iter()) {
            subst.insert(p.clone(), a.clone());
        }
        let mut body = match &frag.kind {
            ExprKind::QuoteExpr(blk) => Expr {
                kind: ExprKind::Block(blk.clone()),
                span,
            },
            _ => mdecl.body.clone(),
        };
        // Hygienic alpha-renaming (ADR-0004): give every local binding introduced by the macro
        // template a fresh per-expansion identity BEFORE splicing caller arguments, so template
        // locals never capture caller variables and nested expansions never collide.
        let hyg_id = HYGIENE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let param_set: BTreeSet<String> = mdecl.params.iter().cloned().collect();
        let mut renames = BTreeMap::new();
        hygienize_expr(&mut body, &param_set, &mut renames, hyg_id);
        subst_expr_params(&mut body, &subst);
        return Ok(body);
    }
    // 2. Loom-style typed generator function macro:
    //    `fn twice(types List[TypeInfo]) Text { "$0 + $0" }` invoked as `twice!(x)`
    if let Some(fdecl) = ctx.fns.get(name) {
        let mut eval = Evaluator::new(ctx);
        let result_val = if fdecl.params.len() == 1
            && fdecl.params[0].ty.display_name().starts_with("List[")
        {
            let type_infos: Vec<CtVal> = args
                .iter()
                .map(|a| {
                    let ty = quick_infer_expr_ty(ctx, a, var_types);
                    ctx.type_info_val(&ty)
                })
                .collect();
            eval.call_fn(fdecl, vec![CtVal::List(type_infos)])?
        } else if fdecl.params.is_empty() && args.is_empty() {
            eval.call_fn(fdecl, Vec::new())?
        } else {
            let mut ct_args = Vec::with_capacity(args.len());
            for a in args {
                ct_args.push(eval.eval_expr(a)?);
            }
            eval.call_fn(fdecl, ct_args)?
        };
        let CtVal::Text(mut src) = result_val else {
            return ctval_to_ast_expr(&result_val, span);
        };
        // Splice `$0`, `$1`, ... placeholders with argument source strings (reverse order so `$10` precedes `$1`!)
        for idx in (0..args.len()).rev() {
            let placeholder = format!("${}", idx);
            if src.contains(&placeholder) {
                let arg_src = format_expr_src(&args[idx]);
                src = src.replace(&placeholder, &arg_src);
            }
        }
        return parse_expr_str(&src, span.file_id).map_err(|e| {
            format!(
                "macro `{}!` produced invalid Taut expression ({}):\n{}",
                name, e, src
            )
        });
    }
    Err(format!("unknown macro `{}!` at {}", name, span))
}

