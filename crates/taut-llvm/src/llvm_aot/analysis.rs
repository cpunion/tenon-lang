use super::*;

#[derive(Default)]
pub(super) struct InterprocUniqueness {
    /// Functions whose return value is ALWAYS a fresh heap Perceus object (`rc == 1`, non-null).
    pub fresh_unique_fns: BTreeSet<String>,
    /// For functions in `fresh_unique_fns` returning a record, RC fields initialized to fresh
    /// unique heap objects (`rc == 1`, non-null upon return).
    pub fresh_unique_fields: BTreeMap<String, BTreeSet<String>>,
    /// `(fn_name, param_idx)` where the function NEVER aliases/escapes `param_idx`.
    pub non_escaping_params: BTreeSet<(String, usize)>,
    /// `(fn_name, param_idx, field_name)` where the function NEVER aliases/escapes `param.field`
    /// and any reassignment of `param.field` installs a fresh unique object (`rc == 1`, non-null).
    pub non_escaping_record_fields: BTreeSet<(String, usize, String)>,
}

fn is_fresh_alloc_expr(
    e: &Expr,
    fresh_unique_fns: &BTreeSet<String>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> bool {
    match &e.kind {
        ExprKind::List(_) => true,
        ExprKind::RecordLit { name, .. } => records.contains_key(name),
        ExprKind::Call { callee, .. } => matches!(
            &callee.kind,
            ExprKind::Ident(f)
                if f == "list_filled"
                    || f == "bytes_filled"
                    || f == "bytes_new"
                    || fresh_unique_fns.contains(f)
        ),
        _ => false,
    }
}

pub(super) fn count_ident_occurrences_expr(e: &Expr, name: &str) -> usize {
    match &e.kind {
        ExprKind::Ident(s) => usize::from(s == name),
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => 0,
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. } => count_ident_occurrences_expr(inner, name),
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right } => {
            count_ident_occurrences_expr(left, name) + count_ident_occurrences_expr(right, name)
        }
        ExprKind::Call { callee, args } => {
            count_ident_occurrences_expr(callee, name)
                + args
                    .iter()
                    .map(|a| count_ident_occurrences_expr(&a.value, name))
                    .sum::<usize>()
        }
        ExprKind::RecordLit { fields, .. } => fields
            .iter()
            .map(|(_, v)| count_ident_occurrences_expr(v, name))
            .sum(),
        ExprKind::List(es) | ExprKind::Tuple(es) => es
            .iter()
            .map(|v| count_ident_occurrences_expr(v, name))
            .sum(),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            count_ident_occurrences_expr(cond, name)
                + count_ident_occurrences_block(then_block, name)
                + else_branch
                    .as_deref()
                    .map_or(0, |eb| count_ident_occurrences_expr(eb, name))
        }
        ExprKind::Match { scrutinee, arms } => {
            count_ident_occurrences_expr(scrutinee, name)
                + arms
                    .iter()
                    .map(|a| {
                        a.guard
                            .as_ref()
                            .map_or(0, |g| count_ident_occurrences_expr(g, name))
                            + count_ident_occurrences_expr(&a.body, name)
                    })
                    .sum::<usize>()
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => count_ident_occurrences_block(b, name),
        _ => 1,
    }
}

fn count_ident_occurrences_block(blk: &Block, name: &str) -> usize {
    let mut n = 0;
    for s in &blk.stmts {
        n += match s {
            Stmt::Let { value, .. }
            | Stmt::LetTuple { value, .. }
            | Stmt::Expr { expr: value, .. }
            | Stmt::Assert { cond: value, .. } => count_ident_occurrences_expr(value, name),
            Stmt::Assign { target, value, .. } => {
                count_ident_occurrences_expr(target, name) + count_ident_occurrences_expr(value, name)
            }
            Stmt::Return { value: Some(v), .. } => count_ident_occurrences_expr(v, name),
            Stmt::While { cond, body, .. } => {
                count_ident_occurrences_expr(cond, name) + count_ident_occurrences_block(body, name)
            }
            Stmt::For { iter, body, .. } => {
                count_ident_occurrences_expr(iter, name) + count_ident_occurrences_block(body, name)
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => count_ident_occurrences_block(body, name),
            _ => 0,
        };
    }
    if let Some(t) = &blk.tail {
        n += count_ident_occurrences_expr(t, name);
    }
    n
}

/// Collects local vars in `body` that are initialized to a fresh unique allocation and ONLY
/// mutated in place (never copied/aliased) before the single point where they are consumed
/// (either returned or stored into a record field).
fn collect_fresh_single_consume_locals(
    body: &Block,
    fresh_unique_fns: &BTreeSet<String>,
    non_escaping_params: &BTreeSet<(String, usize)>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (idx, s) in body.stmts.iter().enumerate() {
        if let Stmt::Let { name, value, .. } = s {
            if !is_fresh_alloc_expr(value, fresh_unique_fns, records) {
                continue;
            }
            // Allow `name` to be consumed once (by `return` / tail `RecordLit` / `self.field = name`),
            // while all other statements keep `name` strictly unique!
            let mut consumes = 0usize;
            let mut ok = true;
            for st in &body.stmts[(idx + 1)..] {
                if stmt_keeps_unique_with_callees(st, name, non_escaping_params) {
                    continue;
                }
                // Check if `st` is a single direct move into a record field (`x.f = name`),
                // including inside a `mutate x { x.f = name; ... }` block.
                let is_single_field_store = match st {
                    Stmt::Assign {
                        target,
                        op: AssignOp::Set,
                        value: rhs,
                        ..
                    } if matches!(&target.kind, ExprKind::Field { .. })
                        && matches!(&rhs.kind, ExprKind::Ident(v) if v == name) =>
                    {
                        true
                    }
                    Stmt::Mutate { body: mb, .. } => {
                        let mut m_consumes = 0usize;
                        let mut m_ok = true;
                        for ms in &mb.stmts {
                            if stmt_keeps_unique_with_callees(ms, name, non_escaping_params) {
                                continue;
                            }
                            if matches!(
                                ms,
                                Stmt::Assign {
                                    target,
                                    op: AssignOp::Set,
                                    value: rhs,
                                    ..
                                } if matches!(&target.kind, ExprKind::Field { .. })
                                    && matches!(&rhs.kind, ExprKind::Ident(v) if v == name)
                            ) {
                                m_consumes += 1;
                            } else {
                                m_ok = false;
                                break;
                            }
                        }
                        m_ok && m_consumes == 1 && mb.tail.is_none()
                    }
                    _ => false,
                };
                if is_single_field_store {
                    consumes += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                if let Some(tail) = &body.tail {
                    if !expr_keeps_unique_with_callees(tail, name, non_escaping_params) {
                        // Allow moving `name` ONCE as the direct tail return value or into a tail `RecordLit` field.
                        if matches!(&tail.kind, ExprKind::Ident(v) if v == name) {
                            consumes += 1;
                        } else if let ExprKind::RecordLit { fields, .. } = &tail.kind {
                            let direct_moves = fields
                                .iter()
                                .filter(|(_, fe)| matches!(&fe.kind, ExprKind::Ident(v) if v == name))
                                .count();
                            let total_refs = count_ident_occurrences_expr(tail, name);
                            if direct_moves == 1 && total_refs == 1 {
                                consumes += 1;
                            } else {
                                ok = false;
                            }
                        } else {
                            ok = false;
                        }
                    }
                }
            }
            if ok && consumes <= 1 {
                out.insert(name.clone());
            }
        }
    }
    out
}

fn collect_fn_return_exprs<'a>(blk: &'a Block, out: &mut Vec<Option<&'a Expr>>) {
    for s in &blk.stmts {
        match s {
            Stmt::Return { value, .. } => out.push(value.as_ref()),
            Stmt::While { body, .. }
            | Stmt::For { body, .. }
            | Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. } => collect_fn_return_exprs(body, out),
            Stmt::Expr { expr, .. } => collect_expr_return_exprs(expr, out),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_expr_return_exprs(t, out);
    }
}

fn collect_expr_return_exprs<'a>(e: &'a Expr, out: &mut Vec<Option<&'a Expr>>) {
    match &e.kind {
        ExprKind::If {
            then_block,
            else_branch,
            ..
        } => {
            collect_fn_return_exprs(then_block, out);
            if let Some(eb) = else_branch {
                collect_expr_return_exprs(eb, out);
            }
        }
        ExprKind::Match { arms, .. } => {
            for a in arms {
                collect_expr_return_exprs(&a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => collect_fn_return_exprs(b, out),
        _ => {}
    }
}

pub(super) fn fn_returns_only_record_lit_or_sret(
    f: &FnDecl,
    tag: i64,
    nfields: usize,
    sret_fns: &BTreeMap<String, LlvmRecordLayout>,
) -> bool {
    let mut rets: Vec<Option<&Expr>> = Vec::new();
    collect_fn_return_exprs(&f.body, &mut rets);
    if let Some(tail) = &f.body.tail {
        if !matches!(&tail.kind, ExprKind::If { .. } | ExprKind::Match { .. }) {
            rets.push(Some(tail));
        }
    }
    !rets.is_empty()
        && rets.iter().all(|r| {
            let Some(e) = r else {
                return false;
            };
            match &e.kind {
                ExprKind::RecordLit { .. } => true,
                ExprKind::Call { callee, .. } => matches!(
                    &callee.kind,
                    ExprKind::Ident(g)
                        if sret_fns.get(g).is_some_and(|l| l.tag == tag && l.fields.len() == nfields)
                ),
                _ => false,
            }
        })
}

pub(super) fn compute_interproc_uniqueness(
    sync_fns: &[&FnDecl],
    records: &BTreeMap<String, LlvmRecordLayout>,
    alias_bases: &BTreeMap<String, TypeExpr>,
) -> InterprocUniqueness {
    let mut res = InterprocUniqueness::default();

    // Pass 1: Fixed-point `non_escaping_params` (least fixed point, sound even with recursion).
    loop {
        let mut changed = false;
        for f in sync_fns {
            if !f.type_params.is_empty() {
                continue;
            }
            for (pidx, p) in f.params.iter().enumerate() {
                let key = (f.name.clone(), pidx);
                if res.non_escaping_params.contains(&key) {
                    continue;
                }
                if block_keeps_unique_with_callees(&f.body, &p.name, &res.non_escaping_params) {
                    res.non_escaping_params.insert(key);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Pass 2: Fixed-point `fresh_unique_fns` & `fresh_unique_fields`.
    loop {
        let mut changed = false;
        for f in sync_fns {
            if !f.type_params.is_empty() || res.fresh_unique_fns.contains(&f.name) {
                continue;
            }
            let Some(rt) = &f.ret_ty else {
                continue;
            };
            let rt_base = resolve_alias_ty(rt, alias_bases);
            let ret_is_heap_record_or_list = match &rt_base {
                TypeExpr::Named { name, .. } if name == "List" || name == "Bytes" => true,
                TypeExpr::Named { name, .. } => {
                    records.get(name).is_some_and(|l| l.c_layout.is_none())
                }
                _ => false,
            };
            if !ret_is_heap_record_or_list {
                continue;
            }
            let mut rets: Vec<Option<&Expr>> = Vec::new();
            collect_fn_return_exprs(&f.body, &mut rets);
            if let Some(tail) = &f.body.tail {
                // Only add tail if it is a direct value expression (not an `if`/`match` whose returns are already gathered).
                if !matches!(&tail.kind, ExprKind::If { .. } | ExprKind::Match { .. }) {
                    rets.push(Some(tail));
                }
            }
            if rets.is_empty() || rets.iter().any(|r| r.is_none()) {
                continue;
            }
            let fresh_locals = collect_fresh_single_consume_locals(
                &f.body,
                &res.fresh_unique_fns,
                &res.non_escaping_params,
                records,
            );
            let all_fresh = rets.iter().all(|r| {
                let e = r.unwrap();
                is_fresh_alloc_expr(e, &res.fresh_unique_fns, records)
                    || matches!(&e.kind, ExprKind::Ident(v) if fresh_locals.contains(v))
            });
            if !all_fresh {
                continue;
            }
            res.fresh_unique_fns.insert(f.name.clone());
            changed = true;

            // Compute `fresh_unique_fields` for record constructors (intersection across all return paths).
            let mut common_fields: Option<BTreeSet<String>> = None;
            for r in &rets {
                let e = r.unwrap();
                let mut fset = BTreeSet::new();
                match &e.kind {
                    ExprKind::RecordLit { fields, .. } => {
                        for (fname, fexpr) in fields {
                            let is_fresh_fld =
                                is_fresh_alloc_expr(fexpr, &res.fresh_unique_fns, records)
                                    || matches!(&fexpr.kind, ExprKind::Ident(v) if fresh_locals.contains(v));
                            if is_fresh_fld {
                                fset.insert(fname.clone());
                            }
                        }
                    }
                    ExprKind::Call { callee, .. } => {
                        if let ExprKind::Ident(g) = &callee.kind {
                            if let Some(gf) = res.fresh_unique_fields.get(g) {
                                fset.extend(gf.iter().cloned());
                            }
                        }
                    }
                    _ => {}
                }
                common_fields = Some(match common_fields {
                    None => fset,
                    Some(prev) => prev.intersection(&fset).cloned().collect(),
                });
            }
            if let Some(cf) = common_fields {
                if !cf.is_empty() {
                    res.fresh_unique_fields.insert(f.name.clone(), cf);
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Pass 3: Fixed-point `non_escaping_record_fields`.
    loop {
        let mut changed = false;
        for f in sync_fns {
            if !f.type_params.is_empty() {
                continue;
            }
            let fresh_locals = collect_fresh_single_consume_locals(
                &f.body,
                &res.fresh_unique_fns,
                &res.non_escaping_params,
                records,
            );
            for (pidx, p) in f.params.iter().enumerate() {
                if !res.non_escaping_params.contains(&(f.name.clone(), pidx)) {
                    continue;
                }
                let p_base = resolve_alias_ty(&p.ty, alias_bases);
                let TypeExpr::Named { name: rname, .. } = &p_base else {
                    continue;
                };
                let Some(layout) = records.get(rname) else {
                    continue;
                };
                if layout.c_layout.is_some() {
                    continue;
                }
                for fl in &layout.fields {
                    let key = (f.name.clone(), pidx, fl.name.clone());
                    if res.non_escaping_record_fields.contains(&key) {
                        continue;
                    }
                    if field_keeps_unique_interproc_block(
                        &f.body,
                        &p.name,
                        &fl.name,
                        &fresh_locals,
                        &res,
                        records,
                    ) {
                        res.non_escaping_record_fields.insert(key);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    res
}

pub(super) fn collect_always_unique_locals_interproc(
    body: &Block,
    interproc: &InterprocUniqueness,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> (BTreeSet<String>, BTreeSet<(String, String)>) {
    let mut candidates: Vec<(usize, String, Option<BTreeSet<String>>)> = Vec::new();
    for (idx, stmt) in body.stmts.iter().enumerate() {
        if let Stmt::Let { name, value, .. } = stmt {
            if is_fresh_alloc_expr(value, &interproc.fresh_unique_fns, records) {
                let init_fields = match &value.kind {
                    ExprKind::Call { callee, .. } => {
                        if let ExprKind::Ident(g) = &callee.kind {
                            interproc.fresh_unique_fields.get(g).cloned()
                        } else {
                            None
                        }
                    }
                    ExprKind::RecordLit { fields, .. } => {
                        let mut fs = BTreeSet::new();
                        for (fname, fexpr) in fields {
                            if is_fresh_alloc_expr(fexpr, &interproc.fresh_unique_fns, records) {
                                fs.insert(fname.clone());
                            }
                        }
                        if fs.is_empty() { None } else { Some(fs) }
                    }
                    _ => None,
                };
                candidates.push((idx, name.clone(), init_fields));
            }
        }
    }
    let fresh_locals = collect_fresh_single_consume_locals(
        body,
        &interproc.fresh_unique_fns,
        &interproc.non_escaping_params,
        records,
    );
    let mut result_vars = BTreeSet::new();
    let mut result_fields = BTreeSet::new();
    for (decl_idx, name, init_fields) in candidates {
        let mut ok = true;
        for stmt in &body.stmts[(decl_idx + 1)..] {
            if !stmt_keeps_unique_with_callees(stmt, &name, &interproc.non_escaping_params) {
                ok = false;
                break;
            }
        }
        if ok {
            if let Some(tail) = &body.tail {
                if !expr_keeps_unique_with_callees(tail, &name, &interproc.non_escaping_params) {
                    ok = false;
                }
            }
        }
        if ok {
            result_vars.insert(name.clone());
            if let Some(fnames) = init_fields {
                for fname in fnames {
                    let mut fok = true;
                    for stmt in &body.stmts[(decl_idx + 1)..] {
                        if !field_keeps_unique_interproc_stmt(
                            stmt,
                            &name,
                            &fname,
                            &fresh_locals,
                            interproc,
                            records,
                        ) {
                            fok = false;
                            break;
                        }
                    }
                    if fok {
                        if let Some(tail) = &body.tail {
                            if !field_keeps_unique_interproc_expr(
                                tail,
                                &name,
                                &fname,
                                &fresh_locals,
                                interproc,
                                records,
                            ) {
                                fok = false;
                            }
                        }
                    }
                    if fok {
                        result_fields.insert((name.clone(), fname));
                    }
                }
            }
        }
    }
    (result_vars, result_fields)
}

fn block_keeps_unique_with_callees(
    blk: &Block,
    name: &str,
    non_escaping_params: &BTreeSet<(String, usize)>,
) -> bool {
    blk.stmts
        .iter()
        .all(|s| stmt_keeps_unique_with_callees(s, name, non_escaping_params))
        && blk
            .tail
            .as_deref()
            .is_none_or(|t| expr_keeps_unique_with_callees(t, name, non_escaping_params))
}

fn stmt_keeps_unique_with_callees(
    stmt: &Stmt,
    name: &str,
    non_escaping_params: &BTreeSet<(String, usize)>,
) -> bool {
    match stmt {
        Stmt::Let { name: ln, value, .. } => {
            ln != name && expr_keeps_unique_with_callees(value, name, non_escaping_params)
        }
        Stmt::Assign { target, op, value, .. } => match &target.kind {
            ExprKind::Ident(vn) if vn == name => {
                if *op != AssignOp::Set {
                    return false;
                }
                match &value.kind {
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                            && args.len() == 2
                            && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name) =>
                    {
                        expr_keeps_unique_with_callees(&args[1].value, name, non_escaping_params)
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                            && args.len() == 1
                            && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name) =>
                    {
                        true
                    }
                    _ => false,
                }
            }
            ExprKind::Index { target: lt, index } => {
                let t_ok = matches!(&lt.kind, ExprKind::Ident(s) if s == name)
                    || expr_keeps_unique_with_callees(lt, name, non_escaping_params);
                t_ok && expr_keeps_unique_with_callees(index, name, non_escaping_params)
                    && expr_keeps_unique_with_callees(value, name, non_escaping_params)
            }
            ExprKind::Field { target: ot, .. } => {
                let t_ok = matches!(&ot.kind, ExprKind::Ident(s) if s == name)
                    || expr_keeps_unique_with_callees(ot, name, non_escaping_params);
                t_ok && expr_keeps_unique_with_callees(value, name, non_escaping_params)
            }
            _ => {
                expr_keeps_unique_with_callees(target, name, non_escaping_params)
                    && expr_keeps_unique_with_callees(value, name, non_escaping_params)
            }
        },
        Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
            block_keeps_unique_with_callees(body, name, non_escaping_params)
        }
        Stmt::Return { value, .. } => value
            .as_ref()
            .is_none_or(|e| expr_keeps_unique_with_callees(e, name, non_escaping_params)),
        Stmt::Assert { cond, .. } => {
            expr_keeps_unique_with_callees(cond, name, non_escaping_params)
        }
        Stmt::While { cond, body, .. } => {
            expr_keeps_unique_with_callees(cond, name, non_escaping_params)
                && block_keeps_unique_with_callees(body, name, non_escaping_params)
        }
        Stmt::Expr { expr, .. } => expr_keeps_unique_with_callees(expr, name, non_escaping_params),
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
            block_keeps_unique_with_callees(body, name, non_escaping_params)
        }
        Stmt::LetTuple { .. } | Stmt::For { .. } => false,
    }
}

fn expr_keeps_unique_with_callees(
    expr: &Expr,
    name: &str,
    non_escaping_params: &BTreeSet<(String, usize)>,
) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s != name,
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => true,
        ExprKind::Index { target, index } => {
            let t_ok = matches!(&target.kind, ExprKind::Ident(s) if s == name)
                || expr_keeps_unique_with_callees(target, name, non_escaping_params);
            t_ok && expr_keeps_unique_with_callees(index, name, non_escaping_params)
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            matches!(&target.kind, ExprKind::Ident(s) if s == name)
                || expr_keeps_unique_with_callees(target, name, non_escaping_params)
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name)
            {
                return true;
            }
            let callee_name = match &callee.kind {
                ExprKind::Ident(f) => Some(f.as_str()),
                _ => None,
            };
            if !expr_keeps_unique_with_callees(callee, name, non_escaping_params) {
                return false;
            }
            let mut direct_pass_count = 0usize;
            for (idx, a) in args.iter().enumerate() {
                if matches!(&a.value.kind, ExprKind::Ident(s) if s == name) {
                    if let Some(fnm) = callee_name {
                        if non_escaping_params.contains(&(fnm.to_string(), idx)) {
                            direct_pass_count += 1;
                            if direct_pass_count > 1 {
                                return false;
                            }
                            continue;
                        }
                    }
                    return false;
                }
                if !expr_keeps_unique_with_callees(&a.value, name, non_escaping_params) {
                    return false;
                }
            }
            true
        }
        ExprKind::Unary { expr: inner, .. } => {
            expr_keeps_unique_with_callees(inner, name, non_escaping_params)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_keeps_unique_with_callees(left, name, non_escaping_params)
                && expr_keeps_unique_with_callees(right, name, non_escaping_params)
        }
        ExprKind::RecordLit { fields, .. } => fields
            .iter()
            .all(|(_, e)| expr_keeps_unique_with_callees(e, name, non_escaping_params)),
        ExprKind::List(es) | ExprKind::Tuple(es) => es
            .iter()
            .all(|e| expr_keeps_unique_with_callees(e, name, non_escaping_params)),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_keeps_unique_with_callees(cond, name, non_escaping_params)
                && block_keeps_unique_with_callees(then_block, name, non_escaping_params)
                && else_branch
                    .as_deref()
                    .is_none_or(|e| expr_keeps_unique_with_callees(e, name, non_escaping_params))
        }
        ExprKind::Match { scrutinee, arms } => {
            if !expr_keeps_unique_with_callees(scrutinee, name, non_escaping_params) {
                return false;
            }
            arms.iter().all(|a| {
                let shadows = a.patterns.iter().any(|p| pattern_mentions_name(p, name));
                !shadows
                    && a.guard
                        .as_ref()
                        .is_none_or(|g| expr_keeps_unique_with_callees(g, name, non_escaping_params))
                    && expr_keeps_unique_with_callees(&a.body, name, non_escaping_params)
            })
        }
        ExprKind::Block(blk) | ExprKind::Unsafe(blk) => {
            block_keeps_unique_with_callees(blk, name, non_escaping_params)
        }
        ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Await(e) => expr_keeps_unique_with_callees(e, name, non_escaping_params),
        _ => false,
    }
}

fn field_keeps_unique_interproc_block(
    blk: &Block,
    owner: &str,
    field: &str,
    fresh_locals: &BTreeSet<String>,
    interproc: &InterprocUniqueness,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> bool {
    blk.stmts.iter().all(|s| {
        field_keeps_unique_interproc_stmt(s, owner, field, fresh_locals, interproc, records)
    }) && blk.tail.as_deref().is_none_or(|t| {
        field_keeps_unique_interproc_expr(t, owner, field, fresh_locals, interproc, records)
    })
}

fn field_keeps_unique_interproc_stmt(
    stmt: &Stmt,
    owner: &str,
    field: &str,
    fresh_locals: &BTreeSet<String>,
    interproc: &InterprocUniqueness,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> bool {
    match stmt {
        Stmt::Let { name, value, .. } => {
            name != owner
                && field_keeps_unique_interproc_expr(
                    value,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
        }
        Stmt::Assign { target, op, value, .. } => {
            if is_owner_field_expr(target, owner, field) {
                if *op != AssignOp::Set {
                    return false;
                }
                // Allow replacing `owner.field` with `push(owner.field, v)`, `list_pop_shrink(owner.field)`,
                // a fresh unique allocation, or a single-consume fresh local var!
                match &value.kind {
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                            && args.len() == 2
                            && is_owner_field_expr(&args[0].value, owner, field) =>
                    {
                        return field_keeps_unique_interproc_expr(
                            &args[1].value,
                            owner,
                            field,
                            fresh_locals,
                            interproc,
                            records,
                        );
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                            && args.len() == 1
                            && is_owner_field_expr(&args[0].value, owner, field) =>
                    {
                        return true;
                    }
                    ExprKind::Ident(v) if fresh_locals.contains(v) => return true,
                    _ if is_fresh_alloc_expr(value, &interproc.fresh_unique_fns, records) => {
                        return field_keeps_unique_interproc_expr(
                            value,
                            owner,
                            field,
                            fresh_locals,
                            interproc,
                            records,
                        );
                    }
                    _ => return false,
                }
            }
            let target_ok = match &target.kind {
                ExprKind::Index { target: lt, index } => {
                    (is_owner_field_expr(lt, owner, field)
                        || field_keeps_unique_interproc_expr(
                            lt,
                            owner,
                            field,
                            fresh_locals,
                            interproc,
                            records,
                        ))
                        && field_keeps_unique_interproc_expr(
                            index,
                            owner,
                            field,
                            fresh_locals,
                            interproc,
                            records,
                        )
                }
                _ => field_keeps_unique_interproc_expr(
                    target,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                ),
            };
            target_ok
                && field_keeps_unique_interproc_expr(
                    value,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
        }
        Stmt::Mutate { body, .. }
        | Stmt::Phase { body, .. }
        | Stmt::Defer { body, .. }
        | Stmt::Ghost { body, .. } => field_keeps_unique_interproc_block(
            body,
            owner,
            field,
            fresh_locals,
            interproc,
            records,
        ),
        Stmt::While { cond, body, .. } => {
            field_keeps_unique_interproc_expr(cond, owner, field, fresh_locals, interproc, records)
                && field_keeps_unique_interproc_block(
                    body,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
        }
        Stmt::Return { value, .. } => value.as_ref().is_none_or(|e| {
            field_keeps_unique_interproc_expr(e, owner, field, fresh_locals, interproc, records)
        }),
        Stmt::Assert { cond, .. } => {
            field_keeps_unique_interproc_expr(cond, owner, field, fresh_locals, interproc, records)
        }
        Stmt::Expr { expr, .. } => {
            field_keeps_unique_interproc_expr(expr, owner, field, fresh_locals, interproc, records)
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::LetTuple { .. } | Stmt::For { .. } => false,
    }
}

fn field_keeps_unique_interproc_expr(
    expr: &Expr,
    owner: &str,
    field: &str,
    fresh_locals: &BTreeSet<String>,
    interproc: &InterprocUniqueness,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> bool {
    if is_owner_field_expr(expr, owner, field) {
        return false;
    }
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => true,
        ExprKind::Ident(s) => s != owner,
        ExprKind::Index { target, index } => {
            (is_owner_field_expr(target, owner, field)
                || field_keeps_unique_interproc_expr(
                    target,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                ))
                && field_keeps_unique_interproc_expr(
                    index,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            // Accessing a DIFFERENT field of `owner` (`owner.head`, `owner.count`) does not touch `owner.field`!
            matches!(&target.kind, ExprKind::Ident(s) if s == owner)
                || field_keeps_unique_interproc_expr(
                    target,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && is_owner_field_expr(&args[0].value, owner, field)
            {
                return true;
            }
            let callee_name = match &callee.kind {
                ExprKind::Ident(f) => Some(f.as_str()),
                _ => None,
            };
            if !field_keeps_unique_interproc_expr(
                callee,
                owner,
                field,
                fresh_locals,
                interproc,
                records,
            ) {
                return false;
            }
            for (idx, a) in args.iter().enumerate() {
                if is_owner_field_expr(&a.value, owner, field) {
                    if let Some(fnm) = callee_name {
                        if interproc.non_escaping_params.contains(&(fnm.to_string(), idx)) {
                            continue;
                        }
                    }
                    return false;
                }
                if matches!(&a.value.kind, ExprKind::Ident(s) if s == owner) {
                    if let Some(fnm) = callee_name {
                        if interproc.non_escaping_record_fields.contains(&(
                            fnm.to_string(),
                            idx,
                            field.to_string(),
                        )) {
                            continue;
                        }
                    }
                    return false;
                }
                if !field_keeps_unique_interproc_expr(
                    &a.value,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                ) {
                    return false;
                }
            }
            true
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Await(e) => {
            field_keeps_unique_interproc_expr(e, owner, field, fresh_locals, interproc, records)
        }
        ExprKind::Binary { left, right, .. } => {
            field_keeps_unique_interproc_expr(left, owner, field, fresh_locals, interproc, records)
                && field_keeps_unique_interproc_expr(
                    right,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
        }
        ExprKind::RecordLit { fields, .. } => fields.iter().all(|(_, e)| {
            field_keeps_unique_interproc_expr(e, owner, field, fresh_locals, interproc, records)
        }),
        ExprKind::List(es) | ExprKind::Tuple(es) => es.iter().all(|e| {
            field_keeps_unique_interproc_expr(e, owner, field, fresh_locals, interproc, records)
        }),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            field_keeps_unique_interproc_expr(cond, owner, field, fresh_locals, interproc, records)
                && field_keeps_unique_interproc_block(
                    then_block,
                    owner,
                    field,
                    fresh_locals,
                    interproc,
                    records,
                )
                && else_branch.as_deref().is_none_or(|e| {
                    field_keeps_unique_interproc_expr(
                        e,
                        owner,
                        field,
                        fresh_locals,
                        interproc,
                        records,
                    )
                })
        }
        ExprKind::Match { scrutinee, arms } => {
            field_keeps_unique_interproc_expr(
                scrutinee,
                owner,
                field,
                fresh_locals,
                interproc,
                records,
            ) && arms.iter().all(|a| {
                !a.patterns.iter().any(|p| pattern_mentions_name(p, owner))
                    && a.guard.as_ref().is_none_or(|g| {
                        field_keeps_unique_interproc_expr(
                            g,
                            owner,
                            field,
                            fresh_locals,
                            interproc,
                            records,
                        )
                    })
                    && field_keeps_unique_interproc_expr(
                        &a.body,
                        owner,
                        field,
                        fresh_locals,
                        interproc,
                        records,
                    )
            })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => {
            field_keeps_unique_interproc_block(b, owner, field, fresh_locals, interproc, records)
        }
        _ => false,
    }
}

pub(super) fn block_keeps_unique(blk: &Block, name: &str) -> bool {
    for stmt in &blk.stmts {
        if !stmt_keeps_unique(stmt, name) {
            return false;
        }
    }
    blk.tail.as_deref().is_none_or(|t| expr_keeps_unique(t, name))
}

pub(super) fn stmt_keeps_unique(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Let { name: ln, value, .. } => ln != name && expr_keeps_unique(value, name),
        Stmt::Assign { target, op, value, .. } => match &target.kind {
            ExprKind::Ident(vn) if vn == name => {
                if *op != AssignOp::Set {
                    return false;
                }
                match &value.kind {
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                            && args.len() == 2
                            && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name) =>
                    {
                        expr_keeps_unique(&args[1].value, name)
                    }
                    ExprKind::Call { callee, args }
                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                            && args.len() == 1
                            && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name) =>
                    {
                        true
                    }
                    _ => false,
                }
            }
            ExprKind::Index { target: lt, index } => {
                let t_ok = matches!(&lt.kind, ExprKind::Ident(s) if s == name)
                    || expr_keeps_unique(lt, name);
                t_ok && expr_keeps_unique(index, name) && expr_keeps_unique(value, name)
            }
            ExprKind::Field { target: ot, .. } => {
                let t_ok = matches!(&ot.kind, ExprKind::Ident(s) if s == name)
                    || expr_keeps_unique(ot, name);
                t_ok && expr_keeps_unique(value, name)
            }
            _ => expr_keeps_unique(target, name) && expr_keeps_unique(value, name),
        },
        Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => block_keeps_unique(body, name),
        Stmt::Return { value, .. } => value.as_ref().is_none_or(|e| expr_keeps_unique(e, name)),
        Stmt::Assert { cond, .. } => expr_keeps_unique(cond, name),
        Stmt::While { cond, body, .. } => {
            expr_keeps_unique(cond, name) && block_keeps_unique(body, name)
        }
        Stmt::Expr { expr, .. } => expr_keeps_unique(expr, name),
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => block_keeps_unique(body, name),
        Stmt::LetTuple { .. } | Stmt::For { .. } => false,
    }
}

pub(super) fn pattern_mentions_name(pat: &Pattern, name: &str) -> bool {
    match pat {
        Pattern::Ident(s, _) => s == name,
        Pattern::Variant { binding: Some(b), .. } => b == name,
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            patterns.iter().any(|p| pattern_mentions_name(p, name))
        }
        _ => false,
    }
}

pub(super) fn expr_keeps_unique(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s != name,
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => true,
        ExprKind::Index { target, index } => {
            let t_ok = matches!(&target.kind, ExprKind::Ident(s) if s == name)
                || expr_keeps_unique(target, name);
            t_ok && expr_keeps_unique(index, name)
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            matches!(&target.kind, ExprKind::Ident(s) if s == name)
                || expr_keeps_unique(target, name)
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name)
            {
                return true;
            }
            expr_keeps_unique(callee, name)
                && args.iter().all(|a| expr_keeps_unique(&a.value, name))
        }
        ExprKind::Unary { expr: inner, .. } => expr_keeps_unique(inner, name),
        ExprKind::Binary { left, right, .. } => {
            expr_keeps_unique(left, name) && expr_keeps_unique(right, name)
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().all(|(_, e)| expr_keeps_unique(e, name))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => es.iter().all(|e| expr_keeps_unique(e, name)),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_keeps_unique(cond, name)
                && block_keeps_unique(then_block, name)
                && else_branch
                    .as_deref()
                    .is_none_or(|e| expr_keeps_unique(e, name))
        }
        ExprKind::Match { scrutinee, arms } => {
            if !expr_keeps_unique(scrutinee, name) {
                return false;
            }
            arms.iter().all(|a| {
                let shadows = a.patterns.iter().any(|p| pattern_mentions_name(p, name));
                !shadows
                    && a.guard.as_ref().is_none_or(|g| expr_keeps_unique(g, name))
                    && expr_keeps_unique(&a.body, name)
            })
        }
        ExprKind::Block(blk) | ExprKind::Unsafe(blk) => block_keeps_unique(blk, name),
        ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Await(e) => expr_keeps_unique(e, name),
        _ => false,
    }
}

pub(super) fn expr_is_pure_loop_cond(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) | ExprKind::Ident(_) => true,
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::Cast { expr: inner, .. } => expr_is_pure_loop_cond(inner),
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right } => {
            expr_is_pure_loop_cond(left) && expr_is_pure_loop_cond(right)
        }
        ExprKind::Call { callee, args } => {
            matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && expr_is_pure_loop_cond(&args[0].value)
        }
        _ => false,
    }
}

pub(super) fn collect_loop_index_mutated_targets(
    blk: &Block,
    vars: &mut BTreeSet<String>,
    fields: &mut BTreeSet<(String, String)>,
) {
    fn visit_expr(e: &Expr, vars: &mut BTreeSet<String>, fields: &mut BTreeSet<(String, String)>) {
        match &e.kind {
            ExprKind::If { then_block, else_branch, .. } => {
                collect_loop_index_mutated_targets(then_block, vars, fields);
                if let Some(eb) = else_branch {
                    visit_expr(eb, vars, fields);
                }
            }
            ExprKind::Match { arms, .. } => {
                for a in arms {
                    visit_expr(&a.body, vars, fields);
                }
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => {
                collect_loop_index_mutated_targets(b, vars, fields);
            }
            _ => {}
        }
    }
    for s in &blk.stmts {
        match s {
            Stmt::Assign { target, .. } => {
                if let ExprKind::Index { target: lt, .. } = &target.kind {
                    match &lt.kind {
                        ExprKind::Ident(v) => {
                            vars.insert(v.clone());
                        }
                        ExprKind::Field { target: obj, field } => {
                            if let ExprKind::Ident(o) = &obj.kind {
                                fields.insert((o.clone(), field.clone()));
                            }
                        }
                        _ => {}
                    }
                }
            }
            Stmt::While { body, .. }
            | Stmt::For { body, .. }
            | Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. } => {
                collect_loop_index_mutated_targets(body, vars, fields);
            }
            Stmt::Expr { expr, .. } => visit_expr(expr, vars, fields),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        visit_expr(t, vars, fields);
    }
}

fn expr_has_no_return_or_break(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Ident(_)
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_) => true,
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. } => expr_has_no_return_or_break(inner),
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right } => {
            expr_has_no_return_or_break(left) && expr_has_no_return_or_break(right)
        }
        ExprKind::Call { callee, args } => {
            expr_has_no_return_or_break(callee)
                && args.iter().all(|a| expr_has_no_return_or_break(&a.value))
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().all(|(_, v)| expr_has_no_return_or_break(v))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => es.iter().all(expr_has_no_return_or_break),
        ExprKind::If { cond, then_block, else_branch } => {
            expr_has_no_return_or_break(cond)
                && block_has_no_return_or_break(then_block)
                && else_branch.as_deref().is_none_or(expr_has_no_return_or_break)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_has_no_return_or_break(scrutinee)
                && arms.iter().all(|a| {
                    a.guard.as_ref().is_none_or(expr_has_no_return_or_break)
                        && expr_has_no_return_or_break(&a.body)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => block_has_no_return_or_break(b),
        _ => false,
    }
}

fn block_has_no_return_or_break(blk: &Block) -> bool {
    blk.stmts.iter().all(|s| match s {
        Stmt::Return { .. } | Stmt::Break { .. } => false,
        Stmt::Continue { .. } => true,
        Stmt::Let { value, .. }
        | Stmt::LetTuple { value, .. }
        | Stmt::Expr { expr: value, .. }
        | Stmt::Assert { cond: value, .. } => expr_has_no_return_or_break(value),
        Stmt::Assign { target, value, .. } => {
            expr_has_no_return_or_break(target) && expr_has_no_return_or_break(value)
        }
        Stmt::While { cond, body, .. } => {
            expr_has_no_return_or_break(cond) && block_has_no_return_or_break(body)
        }
        Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
            block_has_no_return_or_break(body)
        }
        Stmt::For { .. } | Stmt::Defer { .. } | Stmt::Ghost { .. } => false,
    }) && blk.tail.as_deref().is_none_or(expr_has_no_return_or_break)
}

/// Returns whether `blk` uses `name` EXCLUSIVELY in direct flat-POD push statements
/// `name = push(name, RecordLit { ... })` (at least once, with zero other reads/writes of `name`
/// and zero `return`/`break` exits anywhere in `blk`).
pub(super) fn block_only_pushes_pod_record_lit(blk: &Block, name: &str) -> bool {
    fn visit_block(blk: &Block, name: &str, saw_push: &mut bool) -> bool {
        for s in &blk.stmts {
            match s {
                Stmt::Return { .. } | Stmt::Break { .. } => return false,
                Stmt::Continue { .. } => {}
                Stmt::Let { name: ln, value, .. } => {
                    if ln == name
                        || count_ident_occurrences_expr(value, name) != 0
                        || !expr_has_no_return_or_break(value)
                    {
                        return false;
                    }
                }
                Stmt::Assign { target, op, value, .. } => {
                    if *op == AssignOp::Set {
                        if let ExprKind::Ident(vn) = &target.kind {
                            if vn == name {
                                if let ExprKind::Call { callee, args } = &value.kind {
                                    if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                                        && args.len() == 2
                                        && matches!(&args[0].value.kind, ExprKind::Ident(s) if s == name)
                                        && matches!(&args[1].value.kind, ExprKind::RecordLit { .. })
                                        && count_ident_occurrences_expr(&args[1].value, name) == 0
                                        && expr_has_no_return_or_break(&args[1].value)
                                    {
                                        *saw_push = true;
                                        continue;
                                    }
                                }
                                return false;
                            }
                        }
                    }
                    if count_ident_occurrences_expr(target, name) != 0
                        || count_ident_occurrences_expr(value, name) != 0
                        || !expr_has_no_return_or_break(target)
                        || !expr_has_no_return_or_break(value)
                    {
                        return false;
                    }
                }
                Stmt::Assert { cond, .. } => {
                    if count_ident_occurrences_expr(cond, name) != 0
                        || !expr_has_no_return_or_break(cond)
                    {
                        return false;
                    }
                }
                Stmt::Expr { expr, .. } => {
                    if !visit_expr(expr, name, saw_push) {
                        return false;
                    }
                }
                Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    if !visit_block(body, name, saw_push) {
                        return false;
                    }
                }
                Stmt::While { cond, body, .. } => {
                    if count_ident_occurrences_expr(cond, name) != 0
                        || !expr_has_no_return_or_break(cond)
                        || !visit_block(body, name, saw_push)
                    {
                        return false;
                    }
                }
                Stmt::LetTuple { .. } | Stmt::For { .. } | Stmt::Defer { .. } | Stmt::Ghost { .. } => {
                    return false;
                }
            }
        }
        if let Some(t) = &blk.tail {
            if !visit_expr(t, name, saw_push) {
                return false;
            }
        }
        true
    }
    fn visit_expr(e: &Expr, name: &str, saw_push: &mut bool) -> bool {
        match &e.kind {
            ExprKind::If { cond, then_block, else_branch } => {
                count_ident_occurrences_expr(cond, name) == 0
                    && expr_has_no_return_or_break(cond)
                    && visit_block(then_block, name, saw_push)
                    && else_branch.as_deref().is_none_or(|eb| visit_expr(eb, name, saw_push))
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) => visit_block(b, name, saw_push),
            ExprKind::Match { scrutinee, arms } => {
                count_ident_occurrences_expr(scrutinee, name) == 0
                    && expr_has_no_return_or_break(scrutinee)
                    && arms.iter().all(|a| {
                        a.guard.as_ref().is_none_or(|g| {
                            count_ident_occurrences_expr(g, name) == 0
                                && expr_has_no_return_or_break(g)
                        }) && visit_expr(&a.body, name, saw_push)
                    })
            }
            _ => {
                count_ident_occurrences_expr(e, name) == 0
                    && expr_has_no_return_or_break(e)
            }
        }
    }
    let mut saw_push = false;
    visit_block(blk, name, &mut saw_push) && saw_push
}

pub(super) fn is_owner_field_expr(e: &Expr, owner: &str, field: &str) -> bool {
    matches!(
        &e.kind,
        ExprKind::Field { target, field: f }
            if f == field && matches!(&target.kind, ExprKind::Ident(o) if o == owner)
    )
}

pub(super) fn field_keeps_unique_in_block(blk: &Block, owner: &str, field: &str) -> bool {
    blk.stmts.iter().all(|s| field_keeps_unique_in_stmt(s, owner, field))
        && blk.tail.as_deref().is_none_or(|t| field_keeps_unique_in_expr(t, owner, field))
}

pub(super) fn field_keeps_unique_in_stmt(stmt: &Stmt, owner: &str, field: &str) -> bool {
    match stmt {
        Stmt::Let { name, value, .. } => name != owner && field_keeps_unique_in_expr(value, owner, field),
        Stmt::Assign { target, value, .. } => {
            if is_owner_field_expr(target, owner, field) {
                return false;
            }
            let target_ok = match &target.kind {
                ExprKind::Index { target: lt, index } => {
                    (is_owner_field_expr(lt, owner, field) || field_keeps_unique_in_expr(lt, owner, field))
                        && field_keeps_unique_in_expr(index, owner, field)
                }
                _ => field_keeps_unique_in_expr(target, owner, field),
            };
            target_ok && field_keeps_unique_in_expr(value, owner, field)
        }
        Stmt::Mutate { body, .. }
        | Stmt::Phase { body, .. }
        | Stmt::Defer { body, .. }
        | Stmt::Ghost { body, .. } => {
            field_keeps_unique_in_block(body, owner, field)
        }
        Stmt::While { cond, body, .. } => {
            field_keeps_unique_in_expr(cond, owner, field)
                && field_keeps_unique_in_block(body, owner, field)
        }
        Stmt::Return { value, .. } => value.as_ref().is_none_or(|e| field_keeps_unique_in_expr(e, owner, field)),
        Stmt::Assert { cond, .. } => field_keeps_unique_in_expr(cond, owner, field),
        Stmt::Expr { expr, .. } => field_keeps_unique_in_expr(expr, owner, field),
        Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::LetTuple { .. } | Stmt::For { .. } => false,
    }
}

pub(super) fn field_keeps_unique_in_expr(expr: &Expr, owner: &str, field: &str) -> bool {
    if is_owner_field_expr(expr, owner, field) {
        return false;
    }
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) | ExprKind::Ident(_) => true,
        ExprKind::Index { target, index } => {
            (is_owner_field_expr(target, owner, field) || field_keeps_unique_in_expr(target, owner, field))
                && field_keeps_unique_in_expr(index, owner, field)
        }
        ExprKind::Field { target, .. } | ExprKind::TupleIndex { target, .. } => {
            field_keeps_unique_in_expr(target, owner, field)
        }
        ExprKind::Call { callee, args } => {
            if matches!(&callee.kind, ExprKind::Ident(f) if f == "len")
                && args.len() == 1
                && is_owner_field_expr(&args[0].value, owner, field)
            {
                return true;
            }
            field_keeps_unique_in_expr(callee, owner, field)
                && args.iter().all(|a| field_keeps_unique_in_expr(&a.value, owner, field))
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::ArrayRepeat { value: e, .. }
        | ExprKind::Await(e) => field_keeps_unique_in_expr(e, owner, field),
        ExprKind::Binary { left, right, .. } => {
            field_keeps_unique_in_expr(left, owner, field)
                && field_keeps_unique_in_expr(right, owner, field)
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().all(|(_, e)| field_keeps_unique_in_expr(e, owner, field))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            es.iter().all(|e| field_keeps_unique_in_expr(e, owner, field))
        }
        ExprKind::If { cond, then_block, else_branch } => {
            field_keeps_unique_in_expr(cond, owner, field)
                && field_keeps_unique_in_block(then_block, owner, field)
                && else_branch.as_deref().is_none_or(|e| field_keeps_unique_in_expr(e, owner, field))
        }
        ExprKind::Match { scrutinee, arms } => {
            field_keeps_unique_in_expr(scrutinee, owner, field)
                && arms.iter().all(|a| {
                    !a.patterns.iter().any(|p| pattern_mentions_name(p, owner))
                        && a.guard.as_ref().is_none_or(|g| field_keeps_unique_in_expr(g, owner, field))
                        && field_keeps_unique_in_expr(&a.body, owner, field)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => field_keeps_unique_in_block(b, owner, field),
        _ => false,
    }
}

/// Bundles companion `@ffi.c_src` files and all recursively referenced local `#include "..."` headers
/// into `bundle_dir`, preserving their relative directory layout from their common ancestor root.
/// Returns forward-slash relative paths (within `bundle_dir`) for the top-level C sources.
pub(super) fn bundle_companion_c_sources(
    c_sources: &[PathBuf],
    bundle_dir: &Path,
) -> Result<Vec<String>, String> {
    if c_sources.is_empty() {
        return Ok(Vec::new());
    }
    let mut visited: Vec<PathBuf> = Vec::new();
    let mut queue: Vec<PathBuf> = Vec::new();
    for src in c_sources {
        let canon = fs::canonicalize(src).unwrap_or_else(|_| src.clone());
        if !visited.contains(&canon) {
            visited.push(canon.clone());
            queue.push(canon);
        }
    }
    while let Some(file) = queue.pop() {
        let Ok(txt) = fs::read_to_string(&file) else {
            continue;
        };
        let parent = file.parent().unwrap_or_else(|| Path::new("."));
        for line in txt.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("#include") {
                let rest = rest.trim_start();
                if let Some(after_q) = rest.strip_prefix('"') {
                    if let Some(end_q) = after_q.find('"') {
                        let inc_rel = &after_q[..end_q];
                        let cand = parent.join(inc_rel);
                        if cand.exists() {
                            let canon = fs::canonicalize(&cand).unwrap_or(cand);
                            if !visited.contains(&canon) {
                                visited.push(canon.clone());
                                queue.push(canon);
                            }
                        }
                    }
                }
            }
        }
    }
    // Compute deepest common ancestor directory of all visited source & local header files
    let mut common_comps: Vec<std::path::Component<'_>> = visited[0]
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .components()
        .collect();
    for f in &visited[1..] {
        let comps: Vec<std::path::Component<'_>> = f
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .components()
            .collect();
        let mut keep = 0usize;
        while keep < common_comps.len() && keep < comps.len() && common_comps[keep] == comps[keep] {
            keep += 1;
        }
        common_comps.truncate(keep);
    }
    let common_root: PathBuf = common_comps.iter().collect();
    fs::create_dir_all(bundle_dir).map_err(|e| e.to_string())?;
    for f in &visited {
        let rel = f
            .strip_prefix(&common_root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from(f.file_name().unwrap_or_default()));
        let dst = bundle_dir.join(&rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        fs::copy(f, &dst).map_err(|e| {
            format!(
                "failed to bundle companion source {} -> {}: {}",
                f.display(),
                dst.display(),
                e
            )
        })?;
    }
    let mut rel_csrcs = Vec::with_capacity(c_sources.len());
    for src in c_sources {
        let canon = fs::canonicalize(src).unwrap_or_else(|_| src.clone());
        let rel = canon
            .strip_prefix(&common_root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from(canon.file_name().unwrap_or_default()));
        rel_csrcs.push(rel.to_string_lossy().replace('\\', "/"));
    }
    Ok(rel_csrcs)
}

pub(super) fn pod_record_layout_of_ty(
    ty: &TypeExpr,
    alias_bases: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
) -> Option<LlvmRecordLayout> {
    match resolve_alias_ty(ty, alias_bases) {
        TypeExpr::Named { name, args, .. } if args.is_empty() => {
            let lay = records.get(&name)?;
            if lay.is_small_pod() {
                Some(lay.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn option_scalar_elem_ty(
    ty: &TypeExpr,
    alias_bases: &BTreeMap<String, TypeExpr>,
    record_names: &BTreeSet<String>,
    enum_names: &BTreeSet<String>,
) -> Option<TypeExpr> {
    match resolve_alias_ty(ty, alias_bases) {
        TypeExpr::Named { name, args, .. } if name == "Option" && args.len() == 1 => {
            let elem = &args[0];
            let resolved_elem = resolve_alias_ty(elem, alias_bases);
            if resolved_elem.display_name() != "Any"
                && !is_rc_type_expr(&resolved_elem, alias_bases, record_names, enum_names)
            {
                Some(elem.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn pattern_binds_name(pat: &Pattern, name: &str) -> bool {
    match pat {
        Pattern::Ident(s, _) => s == name,
        Pattern::Variant { binding: Some(b), .. } => b == name,
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            patterns.iter().any(|p| pattern_binds_name(p, name))
        }
        _ => false,
    }
}

pub(super) fn param_only_used_for_field_reads(param: &str, blk: &Block) -> bool {
    let empty_ne = BTreeSet::new();
    let empty_vt = BTreeMap::new();
    let empty_rec = BTreeMap::new();
    let empty_al = BTreeMap::new();
    local_pod_is_stack_safe(
        param,
        &blk.stmts,
        blk.tail.as_deref(),
        &empty_ne,
        &empty_vt,
        &empty_rec,
        &empty_al,
    )
}

pub(super) fn local_pod_is_stack_safe(
    var: &str,
    stmts: &[Stmt],
    tail: Option<&Expr>,
    non_escaping_pod_params: &BTreeSet<(String, usize)>,
    var_types: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    alias_bases: &BTreeMap<String, TypeExpr>,
) -> bool {
    for st in stmts {
        match st {
            Stmt::Let { name, value, .. } => {
                if !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
                if name == var {
                    // Shadowed for the rest of this block!
                    return true;
                }
            }
            Stmt::LetTuple { names, value, .. } => {
                if !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
                if names.iter().any(|n| n == var) {
                    return true;
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                // Reject mutating `var` or `var.field` directly!
                match &target.kind {
                    ExprKind::Ident(n) if n == var => return false,
                    ExprKind::Field { target: obj, .. }
                        if matches!(&obj.kind, ExprKind::Ident(n) if n == var) =>
                    {
                        return false;
                    }
                    ExprKind::Index { target: arr, index } => {
                        if !expr_pod_var_safe(var, arr, non_escaping_pod_params, var_types, records, alias_bases)
                            || !expr_pod_var_safe(var, index, non_escaping_pod_params, var_types, records, alias_bases)
                        {
                            return false;
                        }
                        // Assigning `book[idx] = var` into a flat POD list copies scalar fields by value!
                        let flat_pod_dst = *op == AssignOp::Set
                            && matches!(&value.kind, ExprKind::Ident(vn) if vn == var)
                            && matches!(&arr.kind, ExprKind::Ident(an) if var_types.get(an).and_then(|t| match resolve_alias_ty(t, alias_bases) {
                                TypeExpr::Named { name, args, .. } if name == "List" && args.len() == 1 => {
                                    pod_record_layout_of_ty(&args[0], alias_bases, records)
                                }
                                _ => None,
                            }).is_some());
                        if !flat_pod_dst
                            && !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases)
                        {
                            return false;
                        }
                        continue;
                    }
                    _ => {
                        if !expr_pod_var_safe(var, target, non_escaping_pod_params, var_types, records, alias_bases) {
                            return false;
                        }
                    }
                }
                if !expr_pod_var_safe(var, value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    if !expr_pod_var_safe(var, v, non_escaping_pod_params, var_types, records, alias_bases) {
                        return false;
                    }
                }
            }
            Stmt::Expr { expr, .. } | Stmt::Assert { cond: expr, .. } => {
                if !expr_pod_var_safe(var, expr, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            Stmt::While { cond, body, .. } => {
                if !expr_pod_var_safe(var, cond, non_escaping_pod_params, var_types, records, alias_bases)
                    || !local_pod_is_stack_safe(
                        var,
                        &body.stmts,
                        body.tail.as_deref(),
                        non_escaping_pod_params,
                        var_types,
                        records,
                        alias_bases,
                    )
                {
                    return false;
                }
            }
            Stmt::For { binding, iter, body, .. } => {
                if !expr_pod_var_safe(var, iter, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
                let shadowed = match binding {
                    ForBinding::Ident(v) => v == var,
                    ForBinding::Tuple(vs) => vs.iter().any(|v| v == var),
                };
                if !shadowed
                    && !local_pod_is_stack_safe(
                        var,
                        &body.stmts,
                        body.tail.as_deref(),
                        non_escaping_pod_params,
                        var_types,
                        records,
                        alias_bases,
                    )
                {
                    return false;
                }
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                if target == var
                    || !local_pod_is_stack_safe(
                        var,
                        &body.stmts,
                        body.tail.as_deref(),
                        non_escaping_pod_params,
                        var_types,
                        records,
                        alias_bases,
                    )
                {
                    return false;
                }
            }
            Stmt::Defer { .. } => return false,
            Stmt::Break { .. } | Stmt::Continue { .. } | Stmt::Ghost { .. } => {}
        }
    }
    if let Some(t) = tail {
        return expr_pod_var_safe(var, t, non_escaping_pod_params, var_types, records, alias_bases);
    }
    true
}

pub(super) fn expr_pod_var_safe(
    var: &str,
    expr: &Expr,
    non_escaping_pod_params: &BTreeSet<(String, usize)>,
    var_types: &BTreeMap<String, TypeExpr>,
    records: &BTreeMap<String, LlvmRecordLayout>,
    alias_bases: &BTreeMap<String, TypeExpr>,
) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s != var,
        ExprKind::Field { target, .. } => {
            if matches!(&target.kind, ExprKind::Ident(s) if s == var) {
                return true;
            }
            expr_pod_var_safe(var, target, non_escaping_pod_params, var_types, records, alias_bases)
        }
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_)
        | ExprKind::UnitValue { .. } => true,
        ExprKind::Unary { expr: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Old(e)
        | ExprKind::ArrayRepeat { value: e, .. } => {
            expr_pod_var_safe(var, e, non_escaping_pod_params, var_types, records, alias_bases)
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            expr_pod_var_safe(var, left, non_escaping_pod_params, var_types, records, alias_bases)
                && expr_pod_var_safe(var, right, non_escaping_pod_params, var_types, records, alias_bases)
        }
        ExprKind::Call { callee, args } => {
            if !expr_pod_var_safe(var, callee, non_escaping_pod_params, var_types, records, alias_bases) {
                return false;
            }
            let direct_fname = match &callee.kind {
                ExprKind::Ident(f) => Some(f.as_str()),
                _ => None,
            };
            for (idx, a) in args.iter().enumerate() {
                if matches!(&a.value.kind, ExprKind::Ident(s) if s == var) {
                    let ok = direct_fname
                        .is_some_and(|f| non_escaping_pod_params.contains(&(f.to_string(), idx)));
                    if !ok {
                        return false;
                    }
                } else if !expr_pod_var_safe(var, &a.value, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            true
        }
        ExprKind::RecordLit { fields, .. } => fields
            .iter()
            .all(|(_, v)| expr_pod_var_safe(var, v, non_escaping_pod_params, var_types, records, alias_bases)),
        ExprKind::List(es) | ExprKind::Tuple(es) | ExprKind::MacroCall { args: es, .. } => es
            .iter()
            .all(|e| expr_pod_var_safe(var, e, non_escaping_pod_params, var_types, records, alias_bases)),
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            expr_pod_var_safe(var, cond, non_escaping_pod_params, var_types, records, alias_bases)
                && local_pod_is_stack_safe(
                    var,
                    &then_block.stmts,
                    then_block.tail.as_deref(),
                    non_escaping_pod_params,
                    var_types,
                    records,
                    alias_bases,
                )
                && else_branch.as_deref().is_none_or(|eb| {
                    expr_pod_var_safe(var, eb, non_escaping_pod_params, var_types, records, alias_bases)
                })
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => local_pod_is_stack_safe(
            var,
            &b.stmts,
            b.tail.as_deref(),
            non_escaping_pod_params,
            var_types,
            records,
            alias_bases,
        ),
        ExprKind::Match { scrutinee, arms } => {
            if !expr_pod_var_safe(var, scrutinee, non_escaping_pod_params, var_types, records, alias_bases) {
                return false;
            }
            for arm in arms {
                if arm.patterns.iter().any(|p| pattern_binds_name(p, var)) {
                    continue;
                }
                if let Some(g) = &arm.guard {
                    if !expr_pod_var_safe(var, g, non_escaping_pod_params, var_types, records, alias_bases) {
                        return false;
                    }
                }
                if !expr_pod_var_safe(var, &arm.body, non_escaping_pod_params, var_types, records, alias_bases) {
                    return false;
                }
            }
            true
        }
        ExprKind::Lambda { params, body, .. } => {
            if params.iter().any(|p| p.name == var) {
                true
            } else {
                // Conservatively reject any mention of `var` inside a closure (may escape!)
                !expr_mentions_ident(var, body)
            }
        }
        _ => false,
    }
}

pub(super) fn expr_mentions_ident(name: &str, expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s == name,
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            expr_mentions_ident(name, left) || expr_mentions_ident(name, right)
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TryCast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Await(e)
        | ExprKind::GenericInst { expr: e, .. }
        | ExprKind::Old(e)
        | ExprKind::ArrayRepeat { value: e, .. } => expr_mentions_ident(name, e),
        ExprKind::Call { callee, args } => {
            expr_mentions_ident(name, callee)
                || args.iter().any(|a| expr_mentions_ident(name, &a.value))
        }
        ExprKind::RecordLit { fields, .. } => {
            fields.iter().any(|(_, v)| expr_mentions_ident(name, v))
        }
        ExprKind::List(es) | ExprKind::Tuple(es) | ExprKind::MacroCall { args: es, .. } => {
            es.iter().any(|e| expr_mentions_ident(name, e))
        }
        ExprKind::If { cond, then_block, else_branch } => {
            expr_mentions_ident(name, cond)
                || block_mentions_ident(name, then_block)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| expr_mentions_ident(name, e))
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            block_mentions_ident(name, b)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_mentions_ident(name, scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_mentions_ident(name, g))
                        || expr_mentions_ident(name, &a.body)
                })
        }
        ExprKind::Lambda { body, .. } => expr_mentions_ident(name, body),
        _ => false,
    }
}

pub(super) fn block_mentions_ident(name: &str, blk: &Block) -> bool {
    blk.stmts.iter().any(|s| match s {
        Stmt::Let { value, .. } | Stmt::LetTuple { value, .. } => expr_mentions_ident(name, value),
        Stmt::Assign { target, value, .. } => {
            expr_mentions_ident(name, target) || expr_mentions_ident(name, value)
        }
        Stmt::Return { value: Some(v), .. } | Stmt::Expr { expr: v, .. } | Stmt::Assert { cond: v, .. } => {
            expr_mentions_ident(name, v)
        }
        Stmt::While { cond, body, .. } => {
            expr_mentions_ident(name, cond) || block_mentions_ident(name, body)
        }
        Stmt::For { iter, body, .. } => {
            expr_mentions_ident(name, iter) || block_mentions_ident(name, body)
        }
        Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
            target == name || block_mentions_ident(name, body)
        }
        Stmt::Defer { body, .. } => block_mentions_ident(name, body),
        _ => false,
    }) || blk.tail.as_deref().is_some_and(|t| expr_mentions_ident(name, t))
}

pub(super) fn llvm_sret_symbol(fname: &str) -> String {
    // Dot-delimited LLVM IR symbol cannot collide with any Taut source function
    // (`taut_fn_<sanitized>`) or C `extern fn` identifier.
    format!("taut_fn.{}.sret", sanitize(fname))
}

pub(super) fn llvm_opt_unboxed_symbol(fname: &str) -> String {
    format!("taut_fn.{}.opt_unboxed", sanitize(fname))
}

pub(super) fn llvm_fn_is_preemptible(f: &FnDecl) -> bool {
    f.attrs.iter().any(|a| a.name == "preemptible") || f.name.starts_with("__closure_")
}

pub(super) fn llvm_specialized_fn_attrs(f: &FnDecl) -> String {
    let mut fn_attrs = String::new();
    let mut has_explicit_inline = false;
    let mut is_cold = false;
    for attr in &f.attrs {
        if attr.name == "inline" {
            has_explicit_inline = true;
            match attr.args.first().map(|a| &a.value.kind) {
                Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "always" => {
                    fn_attrs.push_str(" alwaysinline");
                }
                Some(ExprKind::Ident(s) | ExprKind::Str(s)) if s == "never" => {
                    fn_attrs.push_str(" noinline");
                }
                None => fn_attrs.push_str(" alwaysinline"),
                _ => {}
            }
        } else if attr.name == "cold" {
            is_cold = true;
            fn_attrs.push_str(" cold");
        }
    }
    if !has_explicit_inline && !is_cold && fn_is_small_non_recursive_leaf(f) {
        fn_attrs.push_str(" alwaysinline");
    }
    fn_attrs
}

pub(super) fn fn_is_small_non_recursive_leaf(f: &FnDecl) -> bool {
    fn count_block(b: &Block, fname: &str, count: &mut usize) -> bool {
        for s in &b.stmts {
            *count += 1;
            if *count > 32 {
                return false;
            }
            match s {
                Stmt::While { .. } | Stmt::For { .. } | Stmt::Defer { .. } => return false,
                Stmt::Let { value, .. }
                | Stmt::LetTuple { value, .. }
                | Stmt::Return { value: Some(value), .. }
                | Stmt::Expr { expr: value, .. }
                | Stmt::Assert { cond: value, .. } => {
                    if !count_expr(value, fname, count) {
                        return false;
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    if !count_expr(target, fname, count) || !count_expr(value, fname, count) {
                        return false;
                    }
                }
                Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } => {
                    if !count_block(body, fname, count) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        if let Some(t) = &b.tail {
            return count_expr(t, fname, count);
        }
        true
    }
    fn count_expr(e: &Expr, fname: &str, count: &mut usize) -> bool {
        *count += 1;
        if *count > 32 {
            return false;
        }
        match &e.kind {
            ExprKind::Call { callee, args } => {
                if matches!(&callee.kind, ExprKind::Ident(c) if c == fname) {
                    return false;
                }
                count_expr(callee, fname, count)
                    && args.iter().all(|a| count_expr(&a.value, fname, count))
            }
            ExprKind::Binary { left, right, .. }
            | ExprKind::Index { target: left, index: right } => {
                count_expr(left, fname, count) && count_expr(right, fname, count)
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::TupleIndex { target: inner, .. } => count_expr(inner, fname, count),
            ExprKind::RecordLit { fields, .. } => {
                fields.iter().all(|(_, v)| count_expr(v, fname, count))
            }
            ExprKind::If { cond, then_block, else_branch } => {
                count_expr(cond, fname, count)
                    && count_block(then_block, fname, count)
                    && else_branch
                        .as_deref()
                        .is_none_or(|eb| count_expr(eb, fname, count))
            }
            ExprKind::Block(b) => count_block(b, fname, count),
            _ => true,
        }
    }
    let mut c = 0usize;
    count_block(&f.body, &f.name, &mut c)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OptUnboxedMethodKind {
    IsSome,
    IsNone,
    UnwrapOr,
}

pub(super) fn unwrap_trivial_expr(mut expr: &Expr) -> &Expr {
    loop {
        match &expr.kind {
            ExprKind::Block(b) if b.stmts.is_empty() => {
                if let Some(tail) = &b.tail {
                    expr = tail;
                } else {
                    return expr;
                }
            }
            _ => return expr,
        }
    }
}

/// Inspects a resolved `FnDecl`'s signature and AST body to prove whether calling `f`
/// is semantically identical to an unboxed `Option[Scalar]` `is_some`, `is_none`, or
/// `unwrap_or` operation. Never relies on method symbol names.
pub(super) fn classify_opt_unboxed_method(
    f: &FnDecl,
    alias_bases: &BTreeMap<String, TypeExpr>,
    record_names: &BTreeSet<String>,
    enum_names: &BTreeSet<String>,
) -> Option<OptUnboxedMethodKind> {
    if f.is_async
        || !f.type_params.is_empty()
        || !f.requires.is_empty()
        || !f.ensures.is_empty()
        || f.attrs
            .iter()
            .any(|a| a.name == "preemptible" || a.name == "mem.arena")
        || f.params.is_empty()
        || f.params.iter().any(|p| p.is_inout)
        || !f.body.stmts.is_empty()
    {
        return None;
    }
    let elem_ty = option_scalar_elem_ty(&f.params[0].ty, alias_bases, record_names, enum_names)?;
    let tail = unwrap_trivial_expr(f.body.tail.as_ref()?);
    let ExprKind::Match { scrutinee, arms } = &tail.kind else {
        return None;
    };
    if !matches!(&unwrap_trivial_expr(scrutinee).kind, ExprKind::Ident(s) if s == &f.params[0].name)
    {
        return None;
    }
    if arms.len() != 2 || !arms.iter().all(|a| a.guard.is_none() && a.patterns.len() == 1) {
        return None;
    }
    enum OptPat<'a> {
        Some(Option<&'a str>),
        None,
        Wildcard,
    }
    fn classify_pat(p: &Pattern) -> Option<OptPat<'_>> {
        match p {
            Pattern::Variant { name, binding, .. }
                if name == "Some" || name == "Option.Some" =>
            {
                Some(OptPat::Some(binding.as_deref()))
            }
            Pattern::Variant {
                name,
                binding: None,
                ..
            } if name == "None" || name == "Option.None" => Some(OptPat::None),
            Pattern::Wildcard(_) => Some(OptPat::Wildcard),
            _ => None,
        }
    }
    let p0 = classify_pat(&arms[0].patterns[0])?;
    let p1 = classify_pat(&arms[1].patterns[0])?;
    let (some_binding, some_body, none_body) = match (p0, p1) {
        (OptPat::Some(b), OptPat::None | OptPat::Wildcard) => (
            b,
            unwrap_trivial_expr(&arms[0].body),
            unwrap_trivial_expr(&arms[1].body),
        ),
        (OptPat::None, OptPat::Some(b)) => (
            b,
            unwrap_trivial_expr(&arms[1].body),
            unwrap_trivial_expr(&arms[0].body),
        ),
        (OptPat::None, OptPat::Wildcard) => (
            None,
            unwrap_trivial_expr(&arms[1].body),
            unwrap_trivial_expr(&arms[0].body),
        ),
        _ => return None,
    };

    let ret_ty = f.ret_ty.as_ref()?;
    let resolved_ret = resolve_alias_ty(ret_ty, alias_bases);
    match f.params.len() {
        1 => {
            if !matches!(&resolved_ret, TypeExpr::Named { name, args, .. } if name == "Bool" && args.is_empty())
            {
                return None;
            }
            match (&some_body.kind, &none_body.kind) {
                (ExprKind::Bool(true), ExprKind::Bool(false)) => {
                    Some(OptUnboxedMethodKind::IsSome)
                }
                (ExprKind::Bool(false), ExprKind::Bool(true)) => {
                    Some(OptUnboxedMethodKind::IsNone)
                }
                _ => None,
            }
        }
        2 => {
            let elem_name = resolve_alias_ty(&elem_ty, alias_bases).display_name();
            let fallback_name = resolve_alias_ty(&f.params[1].ty, alias_bases).display_name();
            if fallback_name != elem_name || resolved_ret.display_name() != elem_name {
                return None;
            }
            let bind_name = some_binding.filter(|b| *b != "_")?;
            if matches!(&some_body.kind, ExprKind::Ident(s) if s == bind_name)
                && matches!(&none_body.kind, ExprKind::Ident(s) if s == &f.params[1].name)
            {
                Some(OptUnboxedMethodKind::UnwrapOr)
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn can_lower_unboxed_opt_match(arms: &[MatchArm]) -> bool {
    !arms.is_empty()
        && arms.iter().all(|arm| {
            arm.patterns.len() == 1
                && match &arm.patterns[0] {
                    Pattern::Wildcard(_) => true,
                    Pattern::Variant { name, .. } if name == "Some" => true,
                    Pattern::Variant { name, binding: None, .. } if name == "None" => true,
                    _ => false,
                }
        })
}

pub(super) fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

