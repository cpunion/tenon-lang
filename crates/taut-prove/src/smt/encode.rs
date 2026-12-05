use super::*;

pub(crate) fn raw_smt_field_path(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(base) => Some(base.clone()),
        ExprKind::Field { target, field } => {
            Some(format!("{}.{}", raw_smt_field_path(target)?, field))
        }
        _ => None,
    }
}

pub(crate) fn resolve_smt_field_path(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
) -> Option<(String, bool)> {
    if let Some(raw) = raw_smt_field_path(expr) {
        if let Some(rep) = subst.get(&raw) {
            return Some((rep.clone(), true));
        }
    }
    match &expr.kind {
        ExprKind::Ident(base) => {
            if let Some(rep) = subst.get(base) {
                Some((rep.clone(), true))
            } else {
                Some((base.clone(), false))
            }
        }
        ExprKind::Field { target, field } => {
            let (prefix, _) = resolve_smt_field_path(target, subst)?;
            let full = format!("{}.{}", prefix, field);
            if let Some(rep) = subst.get(&full) {
                Some((rep.clone(), true))
            } else {
                Some((full, false))
            }
        }
        _ => None,
    }
}

pub fn smt_ident(name: &str) -> String {
    if name == "_" {
        return "__tn_discard".into();
    }
    name.replace('.', "__")
}

pub(super) fn order_pure_fns(fns: &BTreeMap<String, FnDecl>) -> Vec<FnDecl> {
    let mut visited = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    pub(super) fn visit(
        name: &str,
        fns: &BTreeMap<String, FnDecl>,
        visited: &mut std::collections::BTreeSet<String>,
        out: &mut Vec<FnDecl>,
    ) {
        if visited.contains(name) {
            return;
        }
        visited.insert(name.to_string());
        if let Some(f) = fns.get(name) {
            let mut deps = Vec::new();
            collect_calls_in_block(&f.body, &mut deps);
            for d in deps {
                if fns.contains_key(&d) {
                    visit(&d, fns, visited, out);
                }
            }
            out.push(f.clone());
        }
    }
    for name in fns.keys() {
        visit(name, fns, &mut visited, &mut out);
    }
    out
}

pub(super) fn collect_calls_in_block(blk: &Block, out: &mut Vec<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } => collect_calls_in_expr(value, out),
            Stmt::Return { value: Some(e), .. } => collect_calls_in_expr(e, out),
            Stmt::Expr { expr, .. } => collect_calls_in_expr(expr, out),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_calls_in_expr(t, out);
    }
}

pub(super) fn collect_calls_in_expr(e: &Expr, out: &mut Vec<String>) {
    match &e.kind {
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(s) = &callee.kind {
                out.push(s.clone());
            }
            for a in args {
                collect_calls_in_expr(&a.value, out);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_calls_in_expr(left, out);
            collect_calls_in_expr(right, out);
        }
        ExprKind::Unary { expr, .. } => collect_calls_in_expr(expr, out),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            collect_calls_in_expr(cond, out);
            collect_calls_in_block(then_block, out);
            if let Some(eb) = else_branch {
                collect_calls_in_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_calls_in_expr(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_calls_in_expr(g, out);
                }
                collect_calls_in_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) => collect_calls_in_block(b, out),
        _ => {}
    }
}

/// Resolves `ty` through any chain of `type_aliases` to its base named type identifier.
pub fn resolve_alias_base_name<'a>(
    ty: &'a TypeExpr,
    type_aliases: &'a BTreeMap<String, TypeAliasDecl>,
) -> Option<&'a str> {
    let mut cur = ty;
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, args, .. } => {
                if let Some(alias) = type_aliases.get(name) {
                    cur = &alias.base;
                    continue;
                }
                if args.is_empty() {
                    return Some(name.as_str());
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

pub fn type_to_smt_sort_enum_with_aliases(
    ty: &TypeExpr,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<SmtSort, String> {
    let Some(base_name) = resolve_alias_base_name(ty, type_aliases) else {
        return Err(format!("unsupported SMT sort {:?}", ty));
    };
    match base_name {
        "Bool" => Ok(SmtSort::Bool),
        "Float" | "Float64" => Ok(SmtSort::Float64),
        "Float32" => Ok(SmtSort::Float32),
        "Float16" | "BFloat16" | "Text" | "String" | "Any" => {
            Err(format!("unsupported SMT sort `{}`", base_name))
        }
        _ => Ok(SmtSort::Int),
    }
}

pub fn fn_param_sorts_for_decl_with_aliases(
    f: &FnDecl,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Option<Vec<SmtSort>> {
    let mut ps = Vec::with_capacity(f.params.len());
    for p in &f.params {
        ps.push(type_to_smt_sort_enum_with_aliases(&p.ty, type_aliases).ok()?);
    }
    Some(ps)
}

pub fn fn_param_sorts_from_map_with_aliases(
    pure_fns: &BTreeMap<String, FnDecl>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> BTreeMap<String, Vec<SmtSort>> {
    pure_fns
        .iter()
        .filter_map(|(name, f)| {
            Some((
                name.clone(),
                fn_param_sorts_for_decl_with_aliases(f, type_aliases)?,
            ))
        })
        .collect()
}

pub fn fn_param_sorts_for_decl(f: &FnDecl) -> Option<Vec<SmtSort>> {
    fn_param_sorts_for_decl_with_aliases(f, &BTreeMap::new())
}

pub fn fn_param_sorts_from_map(
    pure_fns: &BTreeMap<String, FnDecl>,
) -> BTreeMap<String, Vec<SmtSort>> {
    fn_param_sorts_from_map_with_aliases(pure_fns, &BTreeMap::new())
}

pub fn can_encode_pure_fn(f: &FnDecl) -> bool {
    can_encode_pure_fn_with_env(f, &BTreeMap::new(), &BTreeMap::new())
}

pub fn can_encode_pure_fn_with_real_fns(f: &FnDecl, real_fns: &BTreeSet<String>) -> bool {
    let fns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|n| (n.clone(), SmtSort::Float64))
        .collect();
    encode_pure_fn_with_aliases(f, &fns, &BTreeMap::new(), &BTreeMap::new()).is_ok()
}

pub fn can_encode_pure_fn_with_float_fns(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
) -> bool {
    encode_pure_fn_with_aliases(f, float_fns, &BTreeMap::new(), &BTreeMap::new()).is_ok()
}

pub fn can_encode_pure_fn_with_env(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
) -> bool {
    encode_pure_fn_with_aliases(f, float_fns, fn_param_sorts, &BTreeMap::new()).is_ok()
}

pub fn can_encode_pure_fn_with_aliases(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> bool {
    encode_pure_fn_with_aliases(f, float_fns, fn_param_sorts, type_aliases).is_ok()
}

pub fn pure_fn_callees(f: &FnDecl) -> Vec<String> {
    let mut deps = Vec::new();
    collect_calls_in_block(&f.body, &mut deps);
    deps
}

pub(super) fn collect_prefixed_symbols(s: &str, prefix: &str, out: &mut BTreeSet<String>) {
    let bytes = s.as_bytes();
    let needle = prefix.as_bytes();
    let mut i = 0;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut end = i + needle.len();
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
            {
                end += 1;
            }
            if end > i + needle.len() {
                if let Ok(tok) = std::str::from_utf8(&bytes[i..end]) {
                    out.insert(tok.to_string());
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
}

pub(super) fn encode_pure_fn_with_aliases(
    f: &FnDecl,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<String, String> {
    if !f.is_pure {
        return Err("non-pure function".into());
    }
    let ret_sort_enum = match &f.ret_ty {
        Some(t) => type_to_smt_sort_enum_with_aliases(t, type_aliases)?,
        None => return Err("unit function".into()),
    };
    let ret_sort = ret_sort_enum.as_str();
    let mut params_str = String::new();
    let mut float_vars = BTreeMap::new();
    for p in &f.params {
        let s_enum = type_to_smt_sort_enum_with_aliases(&p.ty, type_aliases)?;
        if s_enum.is_float_like() {
            float_vars.insert(p.name.clone(), s_enum);
        }
        params_str.push_str(&format!("({} {}) ", smt_ident(&p.name), s_enum.as_str()));
    }
    let default_fp = if ret_sort_enum.is_fp() {
        Some(ret_sort_enum)
    } else {
        float_vars
            .values()
            .copied()
            .find(|s| s.is_fp())
            .or(Some(SmtSort::Float64))
    };
    let subst = BTreeMap::new();
    let body = encode_block_with_float_env_and_aliases(
        &f.body,
        &subst,
        &float_vars,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
    )?;
    Ok(format!(
        "(define-fun {} ({}) {} {})",
        smt_ident(&f.name),
        params_str.trim(),
        ret_sort,
        body
    ))
}

pub(super) fn encode_recursive_pure_fn_with_aliases(
    f: &FnDecl,
    fuel: usize,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
) -> Result<String, String> {
    if !f.is_pure {
        return Err("non-pure function".into());
    }
    let ret_sort_enum = match &f.ret_ty {
        Some(t) => type_to_smt_sort_enum_with_aliases(t, type_aliases)?,
        None => return Err("unit function".into()),
    };
    let ret_sort = ret_sort_enum.as_str();
    let mut param_sorts = Vec::new();
    let mut param_decls = Vec::new();
    let mut param_names = Vec::new();
    let mut float_vars = BTreeMap::new();
    for p in &f.params {
        let s_enum = type_to_smt_sort_enum_with_aliases(&p.ty, type_aliases)?;
        if s_enum.is_float_like() {
            float_vars.insert(p.name.clone(), s_enum);
        }
        param_sorts.push(s_enum.as_str().to_string());
        param_decls.push(format!("({} {})", smt_ident(&p.name), s_enum.as_str()));
        param_names.push(smt_ident(&p.name));
    }
    let default_fp = if ret_sort_enum.is_fp() {
        Some(ret_sort_enum)
    } else {
        float_vars
            .values()
            .copied()
            .find(|s| s.is_fp())
            .or(Some(SmtSort::Float64))
    };
    let fname = smt_ident(&f.name);
    let mut out = String::new();
    out.push_str(&format!(
        "(declare-fun {}__0 ({}) {})\n",
        fname,
        param_sorts.join(" "),
        ret_sort
    ));
    for k in 1..=fuel {
        let mut subst = BTreeMap::new();
        subst.insert(format!("__fn__{}", f.name), format!("{}__{}", fname, k - 1));
        let body = encode_block_with_float_env_and_aliases(
            &f.body,
            &subst,
            &float_vars,
            float_fns,
            fn_param_sorts,
            type_aliases,
            default_fp,
        )?;
        out.push_str(&format!(
            "(define-fun {}__{} ({}) {} {})\n",
            fname,
            k,
            param_decls.join(" "),
            ret_sort,
            body
        ));
    }
    let call_top = if param_names.is_empty() {
        format!("{}__{}", fname, fuel)
    } else {
        format!("({}__{} {})", fname, fuel, param_names.join(" "))
    };
    out.push_str(&format!(
        "(define-fun {} ({}) {} {})",
        fname,
        param_decls.join(" "),
        ret_sort,
        call_top
    ));
    Ok(out)
}

pub fn encode_block(blk: &Block, subst: &BTreeMap<String, String>) -> Result<String, String> {
    encode_block_with_float_env(blk, subst, &BTreeMap::new(), &BTreeMap::new(), None)
}

pub fn encode_block_with_reals(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_block_with_float_env(blk, subst, &fvars, &BTreeMap::new(), None)
}

pub fn encode_block_with_real_env(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    real_fns: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    let ffns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_block_with_float_env(blk, subst, &fvars, &ffns, None)
}

pub fn encode_block_with_float_env(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    let empty_params = BTreeMap::new();
    encode_block_with_float_env_and_params(
        blk,
        subst,
        float_vars,
        float_fns,
        &empty_params,
        default_fp,
    )
}

pub fn encode_block_with_float_env_and_params(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_block_with_float_env_and_aliases(
        blk,
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        &BTreeMap::new(),
        default_fp,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockMode {
    /// Inside a normal value subexpression (`let` RHS, arithmetic operand, `if` cond, etc.):
    /// `Stmt::Return` and statement-position `if` are forbidden so early returns cannot be
    /// conflated with ordinary subexpression values.
    ValueExpr,
    /// Top-level / tail return position of a pure function body:
    /// both explicit `Stmt::Return` and tail expressions produce the function return value,
    /// while statement-position `if` branches MUST explicitly `return` (`MustReturn`).
    FnReturn,
    /// Inside a statement-position branch (`if cond { ... }` followed by more statements):
    /// EVERY path MUST terminate in an explicit `Stmt::Return`; a plain tail value is
    /// discarded at runtime and MUST NOT be encoded as the function return value!
    MustReturn,
}

pub fn encode_block_with_float_env_and_aliases(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_stmts(
        &blk.stmts,
        blk.tail.as_deref(),
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
        BlockMode::FnReturn,
    )
}

pub(super) fn smt_key_matches_var(key: &str, name: &str) -> bool {
    key == name
        || key
            .strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// Runtime-exact bounds-guarded list read: returns `(select arr idx)` when `0 <= idx < len`, else `0`.
/// Avoids wrapping atomic indices (e.g. quantifier variable `k`) in `(let ((__tn_idx k)) ...)` so Z3
/// E-matching triggers on `(select arr k)` fire immediately inside `forall` invariants!
pub(super) fn encode_list_get_guarded(arr_s: &str, len_s: &str, idx_s: &str) -> String {
    if !idx_s.starts_with('(') {
        format!(
            "(ite (and (>= {i} 0) (< {i} {l})) (select {a} {i}) 0)",
            i = idx_s,
            l = len_s,
            a = arr_s
        )
    } else {
        format!(
            "(let ((__tn_idx {i})) (ite (and (>= __tn_idx 0) (< __tn_idx {l})) (select {a} __tn_idx) 0))",
            i = idx_s,
            l = len_s,
            a = arr_s
        )
    }
}

/// Encodes signed integer division truncating toward zero (matching Cranelift/LLVM `sdiv` & CTFE `/`).
pub fn encode_smt_tdiv(l: &str, r: &str) -> String {
    format!(
        "(let ((__tn_da {}) (__tn_db {})) (ite (>= __tn_da 0) (ite (>= __tn_db 0) (div __tn_da __tn_db) (- (div __tn_da (- __tn_db)))) (ite (>= __tn_db 0) (- (div (- __tn_da) __tn_db)) (div (- __tn_da) (- __tn_db)))))",
        l, r
    )
}

/// Encodes signed integer remainder truncating toward zero (matching Cranelift/LLVM `srem` & CTFE `%`).
pub fn encode_smt_tmod(l: &str, r: &str) -> String {
    format!(
        "(let ((__tn_ma {}) (__tn_mb {})) (let ((__tn_ab (ite (>= __tn_mb 0) __tn_mb (- __tn_mb)))) (ite (>= __tn_ma 0) (mod __tn_ma __tn_ab) (- (mod (- __tn_ma) __tn_ab)))))",
        l, r
    )
}

pub(super) fn smt_text_mentions_ident(s: &str, ident: &str) -> bool {
    s.split(|c: char| c == '(' || c == ')' || c.is_whitespace())
        .any(|tok| tok == ident)
}

pub(super) fn collect_smt_tokens(s: &str, out: &mut BTreeSet<String>) {
    for tok in s.split(|c: char| c == '(' || c == ')' || c.is_whitespace()) {
        if !tok.is_empty() {
            out.insert(tok.to_string());
        }
    }
}

pub(super) fn collect_smt_idents_pat(pat: &Pattern, out: &mut BTreeSet<String>) {
    match pat {
        Pattern::Ident(s, _) => {
            out.insert(s.clone());
            out.insert(smt_ident(s));
        }
        Pattern::Variant { binding: Some(b), .. } => {
            out.insert(b.clone());
            out.insert(smt_ident(b));
        }
        Pattern::VariantMulti { patterns, .. } | Pattern::Tuple(patterns, _) => {
            for p in patterns {
                collect_smt_idents_pat(p, out);
            }
        }
        _ => {}
    }
}

pub(super) fn collect_smt_idents_stmts(stmts: &[Stmt], tail: Option<&Expr>, out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { name, value, .. } => {
                out.insert(name.clone());
                out.insert(smt_ident(name));
                collect_smt_idents_expr(value, out);
            }
            Stmt::LetTuple { names, value, .. } => {
                for n in names {
                    out.insert(n.clone());
                    out.insert(smt_ident(n));
                }
                collect_smt_idents_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_smt_idents_expr(target, out);
                collect_smt_idents_expr(value, out);
            }
            Stmt::Return { value: Some(e), .. }
            | Stmt::Assert { cond: e, .. }
            | Stmt::Expr { expr: e, .. } => collect_smt_idents_expr(e, out),
            Stmt::While { cond, body, .. } => {
                collect_smt_idents_expr(cond, out);
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            Stmt::For { iter, body, .. } => {
                collect_smt_idents_expr(iter, out);
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            Stmt::Mutate { target, body, .. } | Stmt::Phase { target, body, .. } => {
                out.insert(target.clone());
                out.insert(smt_ident(target));
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            Stmt::Defer { body, .. } | Stmt::Ghost { body, .. } => {
                collect_smt_idents_stmts(&body.stmts, body.tail.as_deref(), out);
            }
            _ => {}
        }
    }
    if let Some(t) = tail {
        collect_smt_idents_expr(t, out);
    }
}

pub(super) fn collect_smt_idents_expr(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Ident(s) => {
            out.insert(s.clone());
            out.insert(smt_ident(s));
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::Index { target: left, index: right }
        | ExprKind::Range { start: left, end: right } => {
            collect_smt_idents_expr(left, out);
            collect_smt_idents_expr(right, out);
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
        | ExprKind::GenericInst { expr: inner, .. } => collect_smt_idents_expr(inner, out),
        ExprKind::Call { callee, args } => {
            collect_smt_idents_expr(callee, out);
            for a in args {
                collect_smt_idents_expr(&a.value, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::List(es) | ExprKind::MacroCall { args: es, .. } => {
            for e in es {
                collect_smt_idents_expr(e, out);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, e) in fields {
                collect_smt_idents_expr(e, out);
            }
        }
        ExprKind::If { cond, then_block, else_branch }
        | ExprKind::ComptimeIf { cond, then_block, else_branch } => {
            collect_smt_idents_expr(cond, out);
            collect_smt_idents_stmts(&then_block.stmts, then_block.tail.as_deref(), out);
            if let Some(eb) = else_branch {
                collect_smt_idents_expr(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_smt_idents_expr(scrutinee, out);
            for a in arms {
                for p in &a.patterns {
                    collect_smt_idents_pat(p, out);
                }
                if let Some(g) = &a.guard {
                    collect_smt_idents_expr(g, out);
                }
                collect_smt_idents_expr(&a.body, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            collect_smt_idents_stmts(&b.stmts, b.tail.as_deref(), out);
        }
        ExprKind::Quantifier { var, lo, hi, body, .. } => {
            out.insert(var.clone());
            out.insert(smt_ident(var));
            collect_smt_idents_expr(lo, out);
            collect_smt_idents_expr(hi, out);
            collect_smt_idents_expr(body, out);
        }
        _ => {}
    }
}

pub(super) fn fresh_smt_binder(prefix: &str, used: &BTreeSet<String>) -> String {
    let mut i = 0usize;
    loop {
        let cand = format!("{}_{}", prefix, i);
        if !used.contains(&cand) {
            return cand;
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_stmts(
    stmts: &[Stmt],
    tail: Option<&Expr>,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
    mode: BlockMode,
) -> Result<String, String> {
    let Some((first, rest)) = stmts.split_first() else {
        return match tail {
            Some(e) => encode_expr_with_mode(
                e,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            ),
            None => Err("empty block in pure SMT function".into()),
        };
    };
    match first {
        Stmt::Let { name, value, .. } => {
            let v = encode_expr_with_mode(
                value,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            if name == "_" {
                return encode_stmts(
                    rest,
                    tail,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    mode,
                );
            }
            let mut next_subst = subst.clone();
            next_subst.retain(|k, _| !smt_key_matches_var(k, name));
            let mut next_floats = float_vars.clone();
            next_floats.retain(|k, _| !smt_key_matches_var(k, name));
            let name_smt = smt_ident(name);
            let captures_subst = next_subst
                .values()
                .any(|val| smt_text_mentions_ident(val, &name_smt));
            let binder = if captures_subst {
                let mut used = BTreeSet::new();
                collect_smt_idents_stmts(rest, tail, &mut used);
                for (k, val) in &next_subst {
                    used.insert(k.clone());
                    collect_smt_tokens(val, &mut used);
                }
                let fresh = fresh_smt_binder("__tn_let", &used);
                next_subst.insert(name.clone(), fresh.clone());
                fresh
            } else {
                name_smt
            };
            if let Some(fs) = expr_float_sort_with_aliases(
                value,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                default_fp,
            ) {
                next_floats.insert(name.clone(), fs);
                next_floats.insert(binder.clone(), fs);
            }
            let body = encode_stmts(
                rest,
                tail,
                &next_subst,
                &next_floats,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            )?;
            Ok(format!("(let (({} {})) {})", binder, v, body))
        }
        Stmt::Return { value: Some(e), .. } => {
            if mode == BlockMode::ValueExpr {
                return Err("early return inside value-position expression in SMT".into());
            }
            encode_expr_with_mode(
                e,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )
        }
        Stmt::Expr {
            expr:
                Expr {
                    kind:
                        ExprKind::If {
                            cond,
                            then_block,
                            else_branch,
                        },
                    ..
                },
            ..
        } => {
            if mode == BlockMode::ValueExpr {
                return Err("statement-position if inside value-position block in SMT".into());
            }
            let c = encode_expr_with_mode(
                cond,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            // A statement-position `if` can only short-circuit the enclosing function when
            // `then_block` explicitly returns on EVERY path (`BlockMode::MustReturn`).
            let t = encode_stmts(
                &then_block.stmts,
                then_block.tail.as_deref(),
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::MustReturn,
            )?;
            let e = match else_branch {
                None => encode_stmts(
                    rest,
                    tail,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    mode,
                )?,
                Some(eb) => encode_expr_with_mode(
                    eb,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    BlockMode::MustReturn,
                )?,
            };
            Ok(format!("(ite {} {} {})", c, t, e))
        }
        _ => Err("unsupported statement in pure SMT function".into()),
    }
}

/// Computes the exact decimal representation of `mant * 2^shift` (zero precision loss, zero scientific notation).
pub(super) fn big_mul_pow2_dec(mant: u64, shift: u32) -> String {
    const BASE: u64 = 1_000_000_000;
    let mut limbs: Vec<u32> = Vec::new();
    let mut v = mant;
    if v == 0 {
        return "0".into();
    }
    while v > 0 {
        limbs.push((v % BASE) as u32);
        v /= BASE;
    }
    let mut rem = shift;
    while rem > 0 {
        let step = rem.min(28);
        let mult = 1u64 << step;
        let mut carry: u64 = 0;
        for d in &mut limbs {
            let cur = (*d as u64) * mult + carry;
            *d = (cur % BASE) as u32;
            carry = cur / BASE;
        }
        while carry > 0 {
            limbs.push((carry % BASE) as u32);
            carry /= BASE;
        }
        rem -= step;
    }
    let mut s = limbs.pop().unwrap().to_string();
    for d in limbs.into_iter().rev() {
        s.push_str(&format!("{:09}", d));
    }
    s
}

/// Exact SMT-LIB2 `Real` representation of any finite IEEE-754 `f64` (exact dyadic rational,
/// ZERO decimal truncation or scientific notation).
pub(super) fn format_smt_real(x: f64) -> Result<String, String> {
    if !x.is_finite() {
        return Err("non-finite float in SMT Real".into());
    }
    if x == 0.0 {
        return Ok("0.0".into());
    }
    let neg = x.is_sign_negative();
    let abs = x.abs();
    let mag = if abs.fract() == 0.0 && abs < 9_007_199_254_740_992.0 {
        format!("{:.1}", abs)
    } else {
        let bits = abs.to_bits();
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut mant, mut exp2) = if raw_exp == 0 {
            (frac, 1 - 1023 - 52)
        } else {
            ((1u64 << 52) | frac, raw_exp - 1023 - 52)
        };
        let tz = mant.trailing_zeros() as i32;
        mant >>= tz;
        exp2 += tz;
        if exp2 >= 0 {
            format!("{}.0", big_mul_pow2_dec(mant, exp2 as u32))
        } else {
            format!("(/ {}.0 {}.0)", mant, big_mul_pow2_dec(1, (-exp2) as u32))
        }
    };
    if neg {
        Ok(format!("(- {})", mag))
    } else {
        Ok(mag)
    }
}

/// Bit-exact IEEE-754 SMT-LIB2 literal encoder: encodes `Float64` / `Float32` directly from
/// their exact IEEE-754 bit patterns `(fp #bS #bE #bM)` so tiny literals like `1e-13` are NEVER rounded!
pub(super) fn format_fp_literal(x: f64, sort: SmtSort) -> Result<String, String> {
    match sort {
        SmtSort::Float64 => {
            let bits = x.to_bits();
            let sign = (bits >> 63) & 1;
            let exp = (bits >> 52) & 0x7ff;
            let sig = bits & 0x000f_ffff_ffff_ffff;
            Ok(format!("(fp #b{} #b{:011b} #b{:052b})", sign, exp, sig))
        }
        SmtSort::Float32 => {
            let bits = (x as f32).to_bits();
            let sign = (bits >> 31) & 1;
            let exp = (bits >> 23) & 0xff;
            let sig = bits & 0x007f_ffff;
            Ok(format!("(fp #b{} #b{:08b} #b{:023b})", sign, exp, sig))
        }
        _ => format_smt_real(x),
    }
}

pub(super) fn coerce_to_float_sort(encoded: String, from: Option<SmtSort>, target: SmtSort) -> String {
    if from == Some(target) {
        return encoded;
    }
    match target {
        SmtSort::Real => match from {
            Some(SmtSort::Float64 | SmtSort::Float32) => format!("(fp.to_real {})", encoded),
            _ => format!("(to_real {})", encoded),
        },
        SmtSort::Float64 => match from {
            Some(SmtSort::Float32 | SmtSort::Real) => format!("((_ to_fp 11 53) RNE {})", encoded),
            _ => format!("((_ to_fp 11 53) RNE (to_real {}))", encoded),
        },
        SmtSort::Float32 => match from {
            Some(SmtSort::Float64 | SmtSort::Real) => format!("((_ to_fp 8 24) RNE {})", encoded),
            _ => format!("((_ to_fp 8 24) RNE (to_real {}))", encoded),
        },
        _ => encoded,
    }
}

pub(super) fn split_smt_sexpr_args(sexpr: &str) -> Vec<&str> {
    let trimmed = sexpr.trim();
    let Some(inner) = trimmed.strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
        return Vec::new();
    };
    let bytes = inner.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'(' {
            let mut depth = 0usize;
            while i < bytes.len() {
                if bytes[i] == b'(' {
                    depth += 1;
                } else if bytes[i] == b')' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' && bytes[i] != b')' {
                i += 1;
            }
        }
        if i > start {
            parts.push(&inner[start..i]);
        }
    }
    parts
}

pub(super) fn smt_term_float_sort(
    term: &str,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
) -> Option<SmtSort> {
    let t = term.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(&s) = float_vars.get(t).or_else(|| float_vars.get(&smt_ident(t))) {
        return Some(s);
    }
    if t.contains('.') && t.parse::<f64>().is_ok() {
        return Some(SmtSort::Real);
    }
    if t.starts_with('(') {
        let parts = split_smt_sexpr_args(t);
        let &head = parts.first()?;
        if let Some(&fs) = float_fns.get(head) {
            return Some(fs);
        }
        if head == "fp" && parts.len() == 4 {
            if parts[2].len() == 13 {
                return Some(SmtSort::Float64);
            }
            if parts[2].len() == 10 {
                return Some(SmtSort::Float32);
            }
        }
        if head == "(_ to_fp 11 53)" {
            return Some(SmtSort::Float64);
        }
        if head == "(_ to_fp 8 24)" {
            return Some(SmtSort::Float32);
        }
        return match head {
            "to_real" | "fp.to_real" => Some(SmtSort::Real),
            "fp.add" | "fp.sub" | "fp.mul" | "fp.div" if parts.len() >= 4 => {
                smt_term_float_sort(parts[2], float_vars, float_fns)
                    .or_else(|| smt_term_float_sort(parts[3], float_vars, float_fns))
            }
            "fp.neg" if parts.len() == 2 => smt_term_float_sort(parts[1], float_vars, float_fns),
            "+" | "-" | "*" | "/" => parts[1..]
                .iter()
                .find_map(|arg| smt_term_float_sort(arg, float_vars, float_fns)),
            "ite" if parts.len() == 4 => smt_term_float_sort(parts[2], float_vars, float_fns)
                .or_else(|| smt_term_float_sort(parts[3], float_vars, float_fns)),
            "let" if parts.len() == 3 => smt_term_float_sort(parts[2], float_vars, float_fns),
            _ => None,
        };
    }
    None
}

pub(super) fn block_float_sort(
    blk: &Block,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    ieee_fp_mode: bool,
    literal_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    let mut cur_subst = subst.clone();
    let mut cur_floats = float_vars.clone();
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                let fs = expr_float_sort_core(
                    value,
                    &cur_subst,
                    &cur_floats,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    literal_fp,
                );
                cur_subst.retain(|k, _| !smt_key_matches_var(k, name));
                cur_floats.retain(|k, _| !smt_key_matches_var(k, name));
                if let Some(s) = fs {
                    cur_floats.insert(name.clone(), s);
                }
            }
            Stmt::Return { value: Some(e), .. } => {
                return expr_float_sort_core(
                    e,
                    &cur_subst,
                    &cur_floats,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    literal_fp,
                );
            }
            _ => {}
        }
    }
    blk.tail.as_deref().and_then(|e| {
        expr_float_sort_core(
            e,
            &cur_subst,
            &cur_floats,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        )
    })
}

pub fn expr_float_sort(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    default_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    expr_float_sort_with_aliases(
        expr,
        subst,
        float_vars,
        float_fns,
        &BTreeMap::new(),
        default_fp,
    )
}

pub fn expr_float_sort_with_aliases(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    expr_float_sort_core(
        expr,
        subst,
        float_vars,
        float_fns,
        type_aliases,
        default_fp.is_some_and(|s| s.is_fp()),
        default_fp,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expr_float_sort_core(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    ieee_fp_mode: bool,
    literal_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    match &expr.kind {
        ExprKind::Float(_) => Some(literal_fp.unwrap_or(SmtSort::Real)),
        ExprKind::Ident(s) => {
            if let Some(rep) = subst.get(s) {
                smt_term_float_sort(rep, float_vars, float_fns)
            } else {
                float_vars
                    .get(s)
                    .or_else(|| float_vars.get(&smt_ident(s)))
                    .copied()
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                let full = format!("{}.{}", base, field);
                if let Some(rep) = subst.get(&full) {
                    return smt_term_float_sort(rep, float_vars, float_fns);
                }
                if base == "self" {
                    if let Some(prefix) = subst.get("self") {
                        let resolved = format!("{}.{}", prefix, field);
                        return float_vars
                            .get(&resolved)
                            .or_else(|| float_vars.get(&smt_ident(&resolved)))
                            .copied();
                    }
                    return float_vars
                        .get(field)
                        .or_else(|| float_vars.get(&smt_ident(field)))
                        .copied();
                }
                if let Some(prefix) = subst.get(base) {
                    if !prefix.starts_with('(') {
                        let resolved = format!("{}.{}", prefix, field);
                        return float_vars
                            .get(&resolved)
                            .or_else(|| float_vars.get(&smt_ident(&resolved)))
                            .copied();
                    }
                }
                return float_vars
                    .get(&full)
                    .or_else(|| float_vars.get(&smt_ident(&full)))
                    .copied();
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
                if is_raw {
                    return smt_term_float_sort(&full, float_vars, float_fns);
                }
                return float_vars
                    .get(&full)
                    .or_else(|| float_vars.get(&smt_ident(&full)))
                    .copied();
            }
            None
        }
        ExprKind::Old(inner) => match &inner.kind {
            ExprKind::Ident(s) => {
                let old_name = format!("old__{}", s);
                float_vars.get(&old_name).copied().or_else(|| {
                    expr_float_sort_core(
                        inner,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        literal_fp,
                    )
                })
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(base) = &target.kind {
                    let old_name = format!("old__{}__{}", base, field);
                    float_vars.get(&old_name).copied().or_else(|| {
                        expr_float_sort_core(
                            inner,
                            subst,
                            float_vars,
                            float_fns,
                            type_aliases,
                            ieee_fp_mode,
                            literal_fp,
                        )
                    })
                } else {
                    expr_float_sort_core(
                        inner,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        literal_fp,
                    )
                }
            }
            _ => expr_float_sort_core(
                inner,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                ieee_fp_mode,
                literal_fp,
            ),
        },
        ExprKind::Unary {
            op: UnOp::Neg,
            expr: inner,
        } => expr_float_sort_core(
            inner,
            subst,
            float_vars,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        ),
        ExprKind::Unary { .. } => None,
        ExprKind::Binary { op, left, right } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                let ls = expr_float_sort_core(
                    left,
                    subst,
                    float_vars,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    None,
                );
                let rs = expr_float_sort_core(
                    right,
                    subst,
                    float_vars,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    None,
                );
                combine_float_sorts(ls, rs, literal_fp)
            }
            _ => None,
        },
        ExprKind::If {
            then_block,
            else_branch,
            ..
        } => block_float_sort(
            then_block,
            subst,
            float_vars,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        )
        .or_else(|| {
            else_branch.as_deref().and_then(|e| {
                expr_float_sort_core(
                    e,
                    subst,
                    float_vars,
                    float_fns,
                    type_aliases,
                    ieee_fp_mode,
                    literal_fp,
                )
            })
        }),
        ExprKind::Block(blk) => block_float_sort(
            blk,
            subst,
            float_vars,
            float_fns,
            type_aliases,
            ieee_fp_mode,
            literal_fp,
        ),
        ExprKind::Call { callee, .. } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                float_fns
                    .get(fname)
                    .or_else(|| float_fns.get(&smt_ident(fname)))
                    .copied()
            } else {
                None
            }
        }
        ExprKind::Cast { ty, .. } => match resolve_alias_base_name(ty, type_aliases) {
            Some("Float32") => Some(if ieee_fp_mode {
                SmtSort::Float32
            } else {
                SmtSort::Real
            }),
            Some("Float" | "Float64") => Some(if ieee_fp_mode {
                SmtSort::Float64
            } else {
                SmtSort::Real
            }),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn combine_float_sorts(
    ls: Option<SmtSort>,
    rs: Option<SmtSort>,
    default_fp: Option<SmtSort>,
) -> Option<SmtSort> {
    match (ls, rs) {
        (Some(SmtSort::Float32), Some(SmtSort::Float32)) => Some(SmtSort::Float32),
        (Some(SmtSort::Float32), Some(SmtSort::Real))
        | (Some(SmtSort::Real), Some(SmtSort::Float32))
        | (Some(SmtSort::Float32), None)
        | (None, Some(SmtSort::Float32)) => Some(SmtSort::Float32),
        (Some(SmtSort::Float64), _) | (_, Some(SmtSort::Float64)) => Some(SmtSort::Float64),
        (Some(SmtSort::Real), _) | (_, Some(SmtSort::Real)) => {
            Some(default_fp.unwrap_or(SmtSort::Real))
        }
        (None, None) => None,
        _ => None,
    }
}

pub fn expr_is_real_in(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    real_fns: &BTreeSet<String>,
) -> bool {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    let ffns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    expr_float_sort(expr, subst, &fvars, &ffns, None).is_some()
}

pub fn encode_expr(expr: &Expr, subst: &BTreeMap<String, String>) -> Result<String, String> {
    encode_expr_with_float_env(expr, subst, &BTreeMap::new(), &BTreeMap::new(), None)
}

pub fn encode_expr_with_reals(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_expr_with_float_env(expr, subst, &fvars, &BTreeMap::new(), None)
}

pub fn encode_expr_with_real_env(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    real_vars: &BTreeSet<String>,
    real_fns: &BTreeSet<String>,
) -> Result<String, String> {
    let fvars: BTreeMap<String, SmtSort> = real_vars
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    let ffns: BTreeMap<String, SmtSort> = real_fns
        .iter()
        .map(|v| (v.clone(), SmtSort::Real))
        .collect();
    encode_expr_with_float_env(expr, subst, &fvars, &ffns, None)
}

pub(super) fn encode_fp_to_int_rtz(encoded_fp: &str, ty_name: &str) -> String {
    match ty_name {
        "UInt8" => format!("(bv2nat ((_ fp.to_ubv 8) RTZ {}))", encoded_fp),
        "UInt16" => format!("(bv2nat ((_ fp.to_ubv 16) RTZ {}))", encoded_fp),
        "UInt32" => format!("(bv2nat ((_ fp.to_ubv 32) RTZ {}))", encoded_fp),
        "UInt64" | "USize" => format!("(bv2nat ((_ fp.to_ubv 64) RTZ {}))", encoded_fp),
        "Int8" => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 8) RTZ {}))) (ite (bvslt __tn_bv #x00) (- (bv2nat __tn_bv) 256) (bv2nat __tn_bv)))",
            encoded_fp
        ),
        "Int16" => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 16) RTZ {}))) (ite (bvslt __tn_bv #x0000) (- (bv2nat __tn_bv) 65536) (bv2nat __tn_bv)))",
            encoded_fp
        ),
        "Int32" => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 32) RTZ {}))) (ite (bvslt __tn_bv #x00000000) (- (bv2nat __tn_bv) 4294967296) (bv2nat __tn_bv)))",
            encoded_fp
        ),
        _ => format!(
            "(let ((__tn_bv ((_ fp.to_sbv 64) RTZ {}))) (ite (bvslt __tn_bv #x0000000000000000) (- (bv2nat __tn_bv) 18446744073709551616) (bv2nat __tn_bv)))",
            encoded_fp
        ),
    }
}

pub fn encode_expr_with_float_env(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    let empty_params = BTreeMap::new();
    encode_expr_with_float_env_and_params(
        expr,
        subst,
        float_vars,
        float_fns,
        &empty_params,
        default_fp,
    )
}

pub fn encode_expr_with_float_env_and_params(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_expr_with_float_env_and_aliases(
        expr,
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        &BTreeMap::new(),
        default_fp,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_expr_with_float_env_and_aliases(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
) -> Result<String, String> {
    encode_expr_with_mode(
        expr,
        subst,
        float_vars,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
        BlockMode::ValueExpr,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_expr_with_mode(
    expr: &Expr,
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
    mode: BlockMode,
) -> Result<String, String> {
    if mode == BlockMode::MustReturn
        && !matches!(
            &expr.kind,
            ExprKind::If { .. } | ExprKind::Match { .. } | ExprKind::Block(_)
        )
    {
        return Err("non-returning tail expression in statement-position branch".into());
    }
    match &expr.kind {
        ExprKind::Int(n) => {
            if *n < 0 {
                Ok(format!("(- {})", -(*n as i128)))
            } else {
                Ok(n.to_string())
            }
        }
        ExprKind::Float(x) => format_fp_literal(*x, default_fp.unwrap_or(SmtSort::Real)),
        ExprKind::Bool(b) => Ok(if *b { "true".into() } else { "false".into() }),
        ExprKind::Ident(s) => {
            if s == "None" {
                return Ok("TN_None".into());
            }
            if let Some(rep) = subst.get(s) {
                if rep.starts_with('(') {
                    Ok(rep.clone())
                } else {
                    Ok(smt_ident(rep))
                }
            } else {
                Ok(smt_ident(s))
            }
        }
        ExprKind::Old(inner) => match &inner.kind {
            ExprKind::Ident(s) => Ok(smt_ident(&format!("old__{}", s))),
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(base) = &target.kind {
                    Ok(smt_ident(&format!("old__{}__{}", base, field)))
                } else {
                    Err("complex old(...) target in SMT".into())
                }
            }
            _ => Err("old(...) expects variable or field in SMT".into()),
        },
        ExprKind::Cast { expr: inner, ty } => {
            let resolved_name = resolve_alias_base_name(ty, type_aliases)
                .map(ToString::to_string)
                .unwrap_or_else(|| ty.display_name());
            // NEVER propagate a narrowing destination precision (e.g. `as Float32`) down into
            // compound inner arithmetic expressions! `(16777217.0 - 16777216.0) as Float32`
            // evaluates the subtraction in Float64 (= 1.0) first and ONLY THEN narrows to Float32.
            let inner_hint = match &inner.kind {
                ExprKind::Float(_)
                    if resolved_name == "Float32" && default_fp.is_some_and(|s| s.is_fp()) =>
                {
                    Some(SmtSort::Float32)
                }
                ExprKind::Float(_)
                    if matches!(resolved_name.as_str(), "Float" | "Float64")
                        && default_fp.is_some_and(|s| s.is_fp()) =>
                {
                    Some(SmtSort::Float64)
                }
                _ => {
                    if default_fp.is_some_and(|s| s.is_fp()) {
                        Some(SmtSort::Float64)
                    } else {
                        default_fp
                    }
                }
            };
            let inner_sort = expr_float_sort_with_aliases(
                inner,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                inner_hint,
            );
            let s = encode_expr_with_float_env_and_aliases(
                inner,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                inner_hint,
            )?;
            match resolved_name.as_str() {
                "Float" | "Float64" => {
                    let tgt = if default_fp.is_some_and(|d| d.is_fp()) {
                        SmtSort::Float64
                    } else {
                        SmtSort::Real
                    };
                    Ok(coerce_to_float_sort(s, inner_sort, tgt))
                }
                "Float32" => {
                    let tgt = if default_fp.is_some_and(|d| d.is_fp()) {
                        SmtSort::Float32
                    } else {
                        SmtSort::Real
                    };
                    Ok(coerce_to_float_sort(s, inner_sort, tgt))
                }
                "Float16" | "BFloat16" => {
                    Err(format!("unsupported `{}` cast in SMT (Fail-Closed)", resolved_name))
                }
                "Int" | "Int64" | "Int32" | "Int16" | "Int8" | "UInt8" | "UInt16" | "UInt32"
                | "UInt64" | "USize" | "ISize" => match inner_sort {
                    Some(SmtSort::Float64 | SmtSort::Float32) => {
                        // Taut runtime (Cranelift `fcvt_to_sint_sat` & LLVM `fptosi`/`fptoui`)
                        // truncates toward zero (`RTZ`), NEVER floors (`to_int`)!
                        Ok(encode_fp_to_int_rtz(&s, resolved_name.as_str()))
                    }
                    Some(SmtSort::Real) => Ok(format!(
                        "(let ((__tn_r {})) (ite (>= __tn_r 0.0) (to_int __tn_r) (- (to_int (- __tn_r)))))",
                        s
                    )),
                    _ => Ok(s),
                },
                _ => Ok(s),
            }
        }
        ExprKind::Field { target, field } => {
            if let ExprKind::Ident(base) = &target.kind {
                let full = format!("{}.{}", base, field);
                if let Some(rep) = subst.get(&full) {
                    return Ok(rep.clone());
                }
                if base == "self" {
                    if let Some(prefix) = subst.get("self") {
                        return Ok(smt_ident(&format!("{}.{}", prefix, field)));
                    }
                    return Ok(smt_ident(field));
                }
                if let Some(prefix) = subst.get(base) {
                    if !prefix.starts_with('(') {
                        return Ok(smt_ident(&format!("{}.{}", prefix, field)));
                    }
                }
                return Ok(smt_ident(&full));
            }
            if let Some((full, is_raw)) = resolve_smt_field_path(expr, subst) {
                if is_raw {
                    return Ok(full);
                }
                return Ok(smt_ident(&full));
            }
            Err("complex field projection in SMT".into())
        }
        ExprKind::Unary { op, expr } => {
            let inner_sort = expr_float_sort_with_aliases(
                expr,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                default_fp,
            );
            let inner = encode_expr_with_float_env_and_aliases(
                expr,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            match op {
                UnOp::Neg => {
                    if inner_sort.is_some_and(|s| s.is_fp()) {
                        Ok(format!("(fp.neg {})", inner))
                    } else {
                        Ok(format!("(- {})", inner))
                    }
                }
                UnOp::Not => Ok(format!("(not {})", inner)),
                UnOp::BitNot => Ok(format!("(bv2nat (bvnot ((_ int2bv 64) {})))", inner)),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let supports_float_coercion = matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
            );
            let ieee_fp_mode = default_fp.is_some_and(|s| s.is_fp());
            let ls_raw = expr_float_sort_core(
                left,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                ieee_fp_mode,
                None,
            );
            let rs_raw = expr_float_sort_core(
                right,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                ieee_fp_mode,
                None,
            );
            let target_float = if supports_float_coercion {
                combine_float_sorts(ls_raw, rs_raw, default_fp)
            } else {
                None
            };
            let op_default = target_float.or(default_fp);
            let left_sort = expr_float_sort_with_aliases(
                left,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                op_default,
            );
            let right_sort = expr_float_sort_with_aliases(
                right,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                op_default,
            );
            let mut l = encode_expr_with_float_env_and_aliases(
                left,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                op_default,
            )?;
            let mut r = encode_expr_with_float_env_and_aliases(
                right,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                op_default,
            )?;
            if let Some(tf) = target_float {
                l = coerce_to_float_sort(l, left_sort, tf);
                r = coerce_to_float_sort(r, right_sort, tf);
            }
            if target_float.is_some_and(|s| s.is_fp()) {
                return match op {
                    BinOp::Add => Ok(format!("(fp.add RNE {} {})", l, r)),
                    BinOp::Sub => Ok(format!("(fp.sub RNE {} {})", l, r)),
                    BinOp::Mul => Ok(format!("(fp.mul RNE {} {})", l, r)),
                    BinOp::Div => Ok(format!("(fp.div RNE {} {})", l, r)),
                    BinOp::Lt => Ok(format!("(fp.lt {} {})", l, r)),
                    BinOp::Le => Ok(format!("(fp.leq {} {})", l, r)),
                    BinOp::Gt => Ok(format!("(fp.gt {} {})", l, r)),
                    BinOp::Ge => Ok(format!("(fp.geq {} {})", l, r)),
                    BinOp::Eq => Ok(format!("(fp.eq {} {})", l, r)),
                    BinOp::Ne => Ok(format!("(not (fp.eq {} {}))", l, r)),
                    _ => Err(format!("unsupported IEEE-754 SMT op {:?}", op)),
                };
            }
            match op {
                BinOp::BitAnd => {
                    // Pure-LIA exact encoding for constant power-of-two masks `x & (2^k - 1)`:
                    // For all signed/unsigned two's-complement integers `x` and `m = 2^k - 1` (0 <= k <= 60),
                    // `x & m` is mathematically identical to Euclidean `(mod x (m + 1))` in SMT-LIB LIA!
                    if let ExprKind::Int(m) = right.kind {
                        if m == 0 {
                            return Ok("0".into());
                        }
                        if m > 0 && m <= (1i64 << 60) && (m & (m + 1)) == 0 {
                            return Ok(format!("(mod {} {})", l, m + 1));
                        }
                    }
                    if let ExprKind::Int(m) = left.kind {
                        if m == 0 {
                            return Ok("0".into());
                        }
                        if m > 0 && m <= (1i64 << 60) && (m & (m + 1)) == 0 {
                            return Ok(format!("(mod {} {})", r, m + 1));
                        }
                    }
                    return Ok(format!(
                        "(bv2nat (bvand ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::BitOr => {
                    return Ok(format!(
                        "(bv2nat (bvor ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::BitXor => {
                    return Ok(format!(
                        "(bv2nat (bvxor ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::Shl => {
                    // Exact pure-LIA identity for constant shift `x << k` (0 <= k <= 60):
                    // `(bv2nat (bvshl ((_ int2bv 64) l) ((_ int2bv 64) k))) == (mod (* l 2^k) 2^64)`
                    // holds for ALL integers `l` (positive, zero, and negative) under SMT-LIB
                    // Euclidean `mod`, avoiding 64-bit `int2bv` SAT bit-blasting in Z3!
                    if let ExprKind::Int(k) = right.kind {
                        if (0..=60).contains(&k) {
                            let mult = 1i128 << k;
                            if k == 0 {
                                return Ok(format!("(mod {} 18446744073709551616)", l));
                            }
                            return Ok(format!("(mod (* {} {}) 18446744073709551616)", l, mult));
                        }
                    }
                    return Ok(format!(
                        "(bv2nat (bvshl ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                BinOp::Shr => {
                    // Pure-LIA exact encoding for constant arithmetic right shift `x >> k` (0 <= k <= 60):
                    // Two's-complement arithmetic shift right by `k` is exact floor division by `2^k`,
                    // which equals SMT-LIB Euclidean `(div x 2^k)` for all signed `i64` (and unsigned >= 0)!
                    if let ExprKind::Int(k) = right.kind {
                        if k == 0 {
                            return Ok(l);
                        }
                        if (1..=60).contains(&k) {
                            let d = 1i64 << k;
                            return Ok(format!("(div {} {})", l, d));
                        }
                    }
                    return Ok(format!(
                        "(bv2nat (bvlshr ((_ int2bv 64) {}) ((_ int2bv 64) {})))",
                        l, r
                    ));
                }
                _ => {}
            }
            let sym = match op {
                BinOp::And => "and",
                BinOp::Or => "or",
                BinOp::Implies => "=>",
                BinOp::Eq => "=",
                BinOp::Ne => return Ok(format!("(not (= {} {}))", l, r)),
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => {
                    if target_float.is_some() {
                        "/"
                    } else {
                        return Ok(encode_smt_tdiv(&l, &r));
                    }
                }
                BinOp::Mod => return Ok(encode_smt_tmod(&l, &r)),
                _ => return Err(format!("unsupported SMT op {:?}", op)),
            };
            Ok(format!("({} {} {})", sym, l, r))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let c = encode_expr_with_mode(
                cond,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            let t = encode_stmts(
                &then_block.stmts,
                then_block.tail.as_deref(),
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            )?;
            let e = match else_branch {
                Some(eb) => encode_expr_with_mode(
                    eb,
                    subst,
                    float_vars,
                    float_fns,
                    fn_param_sorts,
                    type_aliases,
                    default_fp,
                    mode,
                )?,
                None => return Err("if without else in pure SMT expression".into()),
            };
            Ok(format!("(ite {} {} {})", c, t, e))
        }
        ExprKind::Match { scrutinee, arms } => {
            let sc = encode_expr_with_mode(
                scrutinee,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            let sc_float_sort = expr_float_sort_with_aliases(
                scrutinee,
                subst,
                float_vars,
                float_fns,
                type_aliases,
                default_fp,
            );
            // Bind evaluated scrutinee once in a fresh non-colliding SMT binder so pattern
            // variables (`match x { v => { let x = 99; v } }`) can NEVER be captured by inner `let`!
            let mut used = BTreeSet::new();
            for a in arms {
                for p in &a.patterns {
                    collect_smt_idents_pat(p, &mut used);
                }
                if let Some(g) = &a.guard {
                    collect_smt_idents_expr(g, &mut used);
                }
                collect_smt_idents_expr(&a.body, &mut used);
            }
            for (k, val) in subst {
                used.insert(k.clone());
                collect_smt_tokens(val, &mut used);
            }
            let sc_var = fresh_smt_binder("__tn_match", &used);
            let mut match_floats = float_vars.clone();
            if let Some(fs) = sc_float_sort {
                match_floats.insert(sc_var.clone(), fs);
            }
            let body = encode_match_arms(
                &sc_var,
                arms,
                subst,
                &match_floats,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                mode,
            )?;
            Ok(format!("(let (({} {})) {})", sc_var, sc, body))
        }
        ExprKind::Block(blk) => encode_stmts(
            &blk.stmts,
            blk.tail.as_deref(),
            subst,
            float_vars,
            float_fns,
            fn_param_sorts,
            type_aliases,
            default_fp,
            mode,
        ),
        ExprKind::Index { target, index } => {
            let idx_s = encode_expr_with_float_env_and_aliases(
                index,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                None,
            )?;
            match &target.kind {
                ExprKind::Ident(v) if v.starts_with("__arr__") => {
                    let arr_s = subst
                        .get(v)
                        .map(|r| smt_ident(r))
                        .unwrap_or_else(|| smt_ident(v));
                    Ok(format!("(select {} {})", arr_s, idx_s))
                }
                ExprKind::Ident(v) => {
                    let v_res = subst.get(v).map(|s| s.as_str()).unwrap_or(v.as_str());
                    let flat = v_res.replace('.', "__");
                    let ak = format!("__arr__{}", flat);
                    let lk = format!("__len__{}", flat);
                    let arr_s = subst
                        .get(&ak)
                        .map(|r| smt_ident(r))
                        .unwrap_or_else(|| smt_ident(&ak));
                    let len_s = subst
                        .get(&lk)
                        .map(|r| smt_ident(r))
                        .unwrap_or_else(|| smt_ident(&lk));
                    // Runtime list indexing returns `0` when `idx < 0 || idx >= len(list)`!
                    Ok(encode_list_get_guarded(&arr_s, &len_s, &idx_s))
                }
                ExprKind::Field { target: obj, field } => {
                    if let ExprKind::Ident(b) = &obj.kind {
                        let b_res = subst.get(b).map(|s| s.as_str()).unwrap_or(b.as_str());
                        let flat = format!("{}__{}", b_res.replace('.', "__"), field);
                        let ak = format!("__arr__{}", flat);
                        let lk = format!("__len__{}", flat);
                        let arr_s = subst
                            .get(&ak)
                            .map(|r| smt_ident(r))
                            .unwrap_or_else(|| smt_ident(&ak));
                        let len_s = subst
                            .get(&lk)
                            .map(|r| smt_ident(r))
                            .unwrap_or_else(|| smt_ident(&lk));
                        Ok(encode_list_get_guarded(&arr_s, &len_s, &idx_s))
                    } else {
                        Err("complex array field target in SMT".into())
                    }
                }
                _ => Err("complex array target in SMT".into()),
            }
        }
        ExprKind::Quantifier {
            is_forall,
            var,
            lo,
            hi,
            body,
        } => {
            let lo_s = encode_expr_with_float_env_and_aliases(
                lo,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            let hi_s = encode_expr_with_float_env_and_aliases(
                hi,
                subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            let mut inner_subst = subst.clone();
            inner_subst.remove(var);
            let raw_v_s = smt_ident(var);
            let v_s = if inner_subst
                .values()
                .any(|val| smt_text_mentions_ident(val, &raw_v_s))
            {
                let mut used = BTreeSet::new();
                collect_smt_idents_expr(body, &mut used);
                for (k, val) in &inner_subst {
                    used.insert(k.clone());
                    collect_smt_tokens(val, &mut used);
                }
                let fresh = fresh_smt_binder("__tn_q", &used);
                inner_subst.insert(var.clone(), fresh.clone());
                fresh
            } else {
                raw_v_s
            };
            let body_s = encode_expr_with_float_env_and_aliases(
                body,
                &inner_subst,
                float_vars,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
            )?;
            if *is_forall {
                Ok(format!(
                    "(forall (({} Int)) (=> (and (<= {} {}) (< {} {})) {}))",
                    v_s, lo_s, v_s, v_s, hi_s, body_s
                ))
            } else {
                Ok(format!(
                    "(exists (({} Int)) (and (<= {} {}) (< {} {}) {}))",
                    v_s, lo_s, v_s, v_s, hi_s, body_s
                ))
            }
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "len" && args.len() == 1 {
                    if let ExprKind::List(elems) = &args[0].value.kind {
                        return Ok(elems.len().to_string());
                    }
                    if let ExprKind::Str(s) = &args[0].value.kind {
                        return Ok(s.len().to_string());
                    }
                    if let ExprKind::Ident(var) = &args[0].value.kind {
                        let resolved = subst.get(var).map(|s| s.as_str()).unwrap_or(var.as_str());
                        return Ok(smt_ident(&format!("__len__{}", resolved.replace('.', "__"))));
                    }
                    if let ExprKind::Field { target, field } = &args[0].value.kind {
                        if let ExprKind::Ident(base) = &target.kind {
                            let resolved_base = subst.get(base).map(|s| s.as_str()).unwrap_or(base.as_str());
                            let full = format!("{}.{}", resolved_base, field);
                            let resolved = subst.get(&full).map(|s| s.as_str()).unwrap_or(full.as_str());
                            return Ok(smt_ident(&format!("__len__{}", resolved.replace('.', "__"))));
                        }
                    }
                }
                if fname == "is_finite" && args.len() == 1 {
                    let arg_sort = expr_float_sort_with_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        default_fp,
                    );
                    let arg_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return match arg_sort {
                        Some(SmtSort::Float64 | SmtSort::Float32) => Ok(format!(
                            "(and (not (fp.isNaN {})) (not (fp.isInfinite {})))",
                            arg_s, arg_s
                        )),
                        Some(SmtSort::Real) => Ok("true".into()),
                        _ => {
                            if matches!(&args[0].value.kind, ExprKind::Int(_)) {
                                Ok("true".into())
                            } else {
                                Err("is_finite argument has unresolved/non-FP SMT sort (Fail-Closed)".into())
                            }
                        }
                    };
                }
                if fname == "__smt_bind_eq" && args.len() == 2 {
                    let ieee_fp_mode = default_fp.is_some_and(|s| s.is_fp());
                    let ls = expr_float_sort_core(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        None,
                    );
                    let rs = expr_float_sort_core(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        ieee_fp_mode,
                        None,
                    );
                    let target = combine_float_sorts(ls, rs, default_fp);
                    let eff = target.or(default_fp);
                    let l = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        eff,
                    )?;
                    let r = encode_expr_with_float_env_and_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        eff,
                    )?;
                    let l_s = expr_float_sort_with_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        eff,
                    );
                    let r_s = expr_float_sort_with_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        eff,
                    );
                    let (lf, rf) = if let Some(tf) = target {
                        (
                            coerce_to_float_sort(l, l_s, tf),
                            coerce_to_float_sort(r, r_s, tf),
                        )
                    } else {
                        (l, r)
                    };
                    return Ok(format!("(= {} {})", lf, rf));
                }
                if fname == "__smt_const_array" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    return Ok(format!("((as const (Array Int Int)) {})", v_s));
                }
                if fname == "__smt_store" && args.len() == 3 {
                    let a_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let i_s = encode_expr_with_float_env_and_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[2].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    return Ok(format!("(store {} {} {})", a_s, i_s, v_s));
                }
                if fname == "__smt_list_get" && args.len() == 3 {
                    let a_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let l_s = encode_expr_with_float_env_and_aliases(
                        &args[1].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    let i_s = encode_expr_with_float_env_and_aliases(
                        &args[2].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        None,
                    )?;
                    return Ok(encode_list_get_guarded(&a_s, &l_s, &i_s));
                }
                // Algebraic Datatype constructors (`Option[Int]` / `Result[Int, Int]`)
                if fname == "Some" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return Ok(format!("(TN_Some {})", v_s));
                }
                if fname == "Ok" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return Ok(format!("(TN_Ok {})", v_s));
                }
                if fname == "Err" && args.len() == 1 {
                    let v_s = encode_expr_with_float_env_and_aliases(
                        &args[0].value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        default_fp,
                    )?;
                    return Ok(format!("(TN_Err {})", v_s));
                }
                // Z3 Set / Map theories (`(Array Int Bool)` & `(Array Int Int)`)
                if fname == "set_contains" && args.len() == 2 {
                    if let ExprKind::Ident(svar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(select {} {})", smt_ident(&format!("__set__{}", svar)), k_s));
                    }
                }
                if fname == "set_insert" && args.len() == 2 {
                    if let ExprKind::Ident(svar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(store {} {} true)", smt_ident(&format!("__set__{}", svar)), k_s));
                    }
                }
                if fname == "set_remove" && args.len() == 2 {
                    if let ExprKind::Ident(svar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(store {} {} false)", smt_ident(&format!("__set__{}", svar)), k_s));
                    }
                }
                if fname == "map_get" && args.len() == 2 {
                    if let ExprKind::Ident(mvar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(select {} {})", smt_ident(&format!("__arr__{}", mvar)), k_s));
                    }
                }
                if fname == "map_contains" && args.len() == 2 {
                    if let ExprKind::Ident(mvar) = &args[0].value.kind {
                        let k_s = encode_expr_with_float_env_and_aliases(
                            &args[1].value,
                            subst,
                            float_vars,
                            float_fns,
                            fn_param_sorts,
                            type_aliases,
                            None,
                        )?;
                        return Ok(format!("(select {} {})", smt_ident(&format!("__set__{}", mvar)), k_s));
                    }
                }
                let call_name = subst
                    .get(&format!("__fn__{}", fname))
                    .cloned()
                    .unwrap_or_else(|| smt_ident(fname));
                let param_sorts = fn_param_sorts.get(fname);
                let mut enc_args = Vec::new();
                for (idx, a) in args.iter().enumerate() {
                    let expected_sort = param_sorts.and_then(|ps| ps.get(idx)).copied();
                    let arg_default = expected_sort
                        .filter(|s| s.is_float_like())
                        .or(default_fp);
                    let actual_sort = expr_float_sort_with_aliases(
                        &a.value,
                        subst,
                        float_vars,
                        float_fns,
                        type_aliases,
                        arg_default,
                    );
                    let mut arg_s = encode_expr_with_float_env_and_aliases(
                        &a.value,
                        subst,
                        float_vars,
                        float_fns,
                        fn_param_sorts,
                        type_aliases,
                        arg_default,
                    )?;
                    if let Some(exp) = expected_sort {
                        if exp.is_float_like() {
                            arg_s = coerce_to_float_sort(arg_s, actual_sort, exp);
                        }
                    }
                    enc_args.push(arg_s);
                }
                if enc_args.is_empty() {
                    Ok(call_name)
                } else {
                    Ok(format!("({} {})", call_name, enc_args.join(" ")))
                }
            } else {
                Err("indirect call in SMT".into())
            }
        }
        _ => Err(format!("unsupported expr in SMT: {:?}", expr.kind)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_match_arms(
    scrutinee: &str,
    arms: &[MatchArm],
    subst: &BTreeMap<String, String>,
    float_vars: &BTreeMap<String, SmtSort>,
    float_fns: &BTreeMap<String, SmtSort>,
    fn_param_sorts: &BTreeMap<String, Vec<SmtSort>>,
    type_aliases: &BTreeMap<String, TypeAliasDecl>,
    default_fp: Option<SmtSort>,
    mode: BlockMode,
) -> Result<String, String> {
    if arms.is_empty() {
        return Err("empty match".into());
    }
    let last = arms.last().unwrap();
    if last.guard.is_some() {
        return Err("guarded final match arm in SMT".into());
    }
    let mut last_subst = subst.clone();
    let mut last_floats = float_vars.clone();
    if last.patterns.len() == 1 {
        match &last.patterns[0] {
            Pattern::Ident(v, _) if v != "_" && v != "None" => {
                last_subst.insert(v.clone(), scrutinee.to_string());
                last_floats.retain(|k, _| !smt_key_matches_var(k, v));
                if let Some(&fs) = float_vars.get(scrutinee) {
                    last_floats.insert(v.clone(), fs);
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if name == "Some" => {
                if b != "_" {
                    last_subst.insert(b.clone(), format!("(tn_some_val {})", scrutinee));
                    last_floats.retain(|k, _| !smt_key_matches_var(k, b));
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if name == "Ok" => {
                if b != "_" {
                    last_subst.insert(b.clone(), format!("(tn_ok_val {})", scrutinee));
                    last_floats.retain(|k, _| !smt_key_matches_var(k, b));
                }
            }
            Pattern::Variant { name, binding: Some(b), .. } if name == "Err" => {
                if b != "_" {
                    last_subst.insert(b.clone(), format!("(tn_err_val {})", scrutinee));
                    last_floats.retain(|k, _| !smt_key_matches_var(k, b));
                }
            }
            Pattern::Wildcard(_) | Pattern::Ident(_, _) | Pattern::Bool(_, _) | Pattern::Variant { .. } => {}
            _ if arms.len() == 1 => return Err("non-exhaustive single-arm match in SMT".into()),
            _ => {}
        }
    }
    let mut acc = encode_expr_with_mode(
        &last.body,
        &last_subst,
        &last_floats,
        float_fns,
        fn_param_sorts,
        type_aliases,
        default_fp,
        mode,
    )?;
    for arm in arms[..arms.len() - 1].iter().rev() {
        let mut arm_subst = subst.clone();
        let mut arm_floats = float_vars.clone();
        let mut conds = Vec::new();
        for pat in &arm.patterns {
            match pat {
                Pattern::Int(n, _) => {
                    let lit = if *n < 0 {
                        format!("(- {})", -(*n as i128))
                    } else {
                        n.to_string()
                    };
                    conds.push(format!("(= {} {})", scrutinee, lit));
                }
                Pattern::Bool(b, _) => {
                    conds.push(format!("(= {} {})", scrutinee, if *b { "true" } else { "false" }))
                }
                Pattern::Wildcard(_) => conds.push("true".into()),
                Pattern::Ident(v, _) if v == "_" => conds.push("true".into()),
                Pattern::Ident(v, _) if v == "None" => {
                    conds.push(format!("((_ is TN_None) {})", scrutinee))
                }
                Pattern::Ident(v, _) if arm.patterns.len() == 1 => {
                    conds.push("true".into());
                    arm_subst.insert(v.clone(), scrutinee.to_string());
                    arm_floats.retain(|k, _| !smt_key_matches_var(k, v));
                    if let Some(&fs) = float_vars.get(scrutinee) {
                        arm_floats.insert(v.clone(), fs);
                    }
                }
                Pattern::Variant { name, binding, .. } if name == "None" && binding.is_none() => {
                    conds.push(format!("((_ is TN_None) {})", scrutinee));
                }
                Pattern::Variant { name, binding, .. } if name == "Some" => {
                    conds.push(format!("((_ is TN_Some) {})", scrutinee));
                    if let Some(b) = binding {
                        if b != "_" {
                            arm_subst.insert(b.clone(), format!("(tn_some_val {})", scrutinee));
                            arm_floats.retain(|k, _| !smt_key_matches_var(k, b));
                        }
                    }
                }
                Pattern::Variant { name, binding, .. } if name == "Ok" => {
                    conds.push(format!("((_ is TN_Ok) {})", scrutinee));
                    if let Some(b) = binding {
                        if b != "_" {
                            arm_subst.insert(b.clone(), format!("(tn_ok_val {})", scrutinee));
                            arm_floats.retain(|k, _| !smt_key_matches_var(k, b));
                        }
                    }
                }
                Pattern::Variant { name, binding, .. } if name == "Err" => {
                    conds.push(format!("((_ is TN_Err) {})", scrutinee));
                    if let Some(b) = binding {
                        if b != "_" {
                            arm_subst.insert(b.clone(), format!("(tn_err_val {})", scrutinee));
                            arm_floats.retain(|k, _| !smt_key_matches_var(k, b));
                        }
                    }
                }
                _ => return Err("unsupported pattern in SMT match".into()),
            }
        }
        let body = encode_expr_with_mode(
            &arm.body,
            &arm_subst,
            &arm_floats,
            float_fns,
            fn_param_sorts,
            type_aliases,
            default_fp,
            mode,
        )?;
        let pat_cond = if conds.len() == 1 {
            conds.pop().unwrap()
        } else {
            format!("(or {})", conds.join(" "))
        };
        let cond = if let Some(guard) = &arm.guard {
            let guard_s = encode_expr_with_mode(
                guard,
                &arm_subst,
                &arm_floats,
                float_fns,
                fn_param_sorts,
                type_aliases,
                default_fp,
                BlockMode::ValueExpr,
            )?;
            if pat_cond == "true" {
                guard_s
            } else {
                format!("(and {} {})", pat_cond, guard_s)
            }
        } else {
            pat_cond
        };
        acc = format!("(ite {} {} {})", cond, body, acc);
    }
    Ok(acc)
}
