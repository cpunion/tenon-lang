//! Embedded pure-Taut stdlib attribute/domain module resolver for single-file `parse()`
//! (WASM Playground, `taut doctest`, and standalone unit tests without a filesystem loader).
//!
//! IMPORTANT: Modules are ONLY loaded when the source file explicitly writes `import std.<domain>`!
//! Never injects domain attributes implicitly — missing imports always fail with `E0216`.

use crate::ast::*;
use crate::parser::parse_with_file_id;
use std::collections::BTreeMap;

fn virtual_std_module(dotted: &str) -> Option<(&'static str, &'static str)> {
    match dotted {
        "std.lock" | "std.lock.lock" => {
            Some(("std.lock.lock", include_str!("../../../std/lock/lock.taut")))
        }
        "std.sync" | "std.sync.topology" => Some((
            "std.sync.topology",
            include_str!("../../../std/sync/topology.taut"),
        )),
        "std.gpu" | "std.gpu.attr" => {
            Some(("std.gpu.attr", include_str!("../../../std/gpu/attr.taut")))
        }
        "std.nn.gpu" => {
            Some(("std.nn.gpu", include_str!("../../../std/nn/gpu.taut")))
        }
        "std.mem" | "std.mem.mem" => {
            Some(("std.mem.mem", include_str!("../../../std/mem/mem.taut")))
        }
        "std.ffi" | "std.ffi.ffi" => {
            Some(("std.ffi.ffi", include_str!("../../../std/ffi/ffi.taut")))
        }
        "std.verify" | "std.verify.verify" => Some((
            "std.verify.verify",
            include_str!("../../../std/verify/verify.taut"),
        )),
        "std.evolve" | "std.evolve.evolve" => Some((
            "std.evolve.evolve",
            include_str!("../../../std/evolve/evolve.taut"),
        )),
        "std.db" | "std.db.ddl" => {
            Some(("std.db.ddl", include_str!("../../../std/db/ddl.taut")))
        }
        _ => None,
    }
}

fn rewrite_attrs_map(
    attrs: &mut [Attr],
    ns_attrs: &BTreeMap<String, BTreeMap<String, String>>,
    direct_attrs: &BTreeMap<String, String>,
    diags: &mut Vec<ComptimeDiagnostic>,
) {
    for attr in attrs {
        let orig = attr.name.clone();
        if let Some((ns, member)) = orig.rsplit_once('.') {
            if let Some(table) = ns_attrs.get(ns) {
                if let Some(canon) = table.get(member) {
                    if attr.source_name.is_none() {
                        attr.source_name = Some(orig);
                    }
                    attr.name = canon.clone();
                } else if !crate::is_builtin_attr_name(&orig) {
                    let available: Vec<String> = table.keys().cloned().collect();
                    diags.push(ComptimeDiagnostic {
                        code: "E0216".into(),
                        message: format!(
                            "unknown attribute `@{}`: module `{}` does not export attribute `{}`",
                            orig, ns, member
                        ),
                        span: attr.span,
                        notes: vec![format!("available attributes in `{}`: {}", ns, available.join(", "))],
                    });
                }
            }
        } else if let Some(canon) = direct_attrs.get(&orig) {
            if attr.source_name.is_none() {
                attr.source_name = Some(orig);
            }
            attr.name = canon.clone();
        }
    }
}

fn flatten_attr_expr(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(s) => Some(s.clone()),
        ExprKind::Field { target, field } => {
            let mut base = flatten_attr_expr(target)?;
            base.push('.');
            base.push_str(field);
            Some(base)
        }
        _ => None,
    }
}

fn resolve_attr_id_name(
    raw: &str,
    ns_attrs: &BTreeMap<String, BTreeMap<String, String>>,
    direct_attrs: &BTreeMap<String, String>,
) -> Option<String> {
    if let Some((ns, member)) = raw.rsplit_once('.') {
        if let Some(tbl) = ns_attrs.get(ns) {
            if let Some(canon) = tbl.get(member) {
                return Some(canon.clone());
            }
        }
    } else if let Some(canon) = direct_attrs.get(raw) {
        return Some(canon.clone());
    }
    None
}

fn rewrite_attr_ids_in_block(
    block: &mut Block,
    ns_attrs: &BTreeMap<String, BTreeMap<String, String>>,
    direct_attrs: &BTreeMap<String, String>,
) {
    for stmt in &mut block.stmts {
        match stmt {
            Stmt::Let { value, .. }
            | Stmt::LetTuple { value, .. }
            | Stmt::Assert { cond: value, .. } => {
                rewrite_attr_ids_in_expr(value, ns_attrs, direct_attrs);
            }
            Stmt::Assign { target, value, .. } => {
                rewrite_attr_ids_in_expr(target, ns_attrs, direct_attrs);
                rewrite_attr_ids_in_expr(value, ns_attrs, direct_attrs);
            }
            Stmt::Return { value: Some(v), .. } => {
                rewrite_attr_ids_in_expr(v, ns_attrs, direct_attrs);
            }
            Stmt::Mutate { body, .. }
            | Stmt::Phase { body, .. }
            | Stmt::Defer { body, .. }
            | Stmt::Ghost { body, .. } => {
                rewrite_attr_ids_in_block(body, ns_attrs, direct_attrs);
            }
            Stmt::While { cond, body, .. } => {
                rewrite_attr_ids_in_expr(cond, ns_attrs, direct_attrs);
                rewrite_attr_ids_in_block(body, ns_attrs, direct_attrs);
            }
            Stmt::For { iter, body, .. } => {
                rewrite_attr_ids_in_expr(iter, ns_attrs, direct_attrs);
                rewrite_attr_ids_in_block(body, ns_attrs, direct_attrs);
            }
            Stmt::Expr { expr, .. } => {
                rewrite_attr_ids_in_expr(expr, ns_attrs, direct_attrs);
            }
            _ => {}
        }
    }
    if let Some(tail) = &mut block.tail {
        rewrite_attr_ids_in_expr(tail, ns_attrs, direct_attrs);
    }
}

fn rewrite_attr_ids_in_expr(
    expr: &mut Expr,
    ns_attrs: &BTreeMap<String, BTreeMap<String, String>>,
    direct_attrs: &BTreeMap<String, String>,
) {
    match &mut expr.kind {
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(fname) = &callee.kind {
                if fname == "attr_id" && args.len() == 1 {
                    if let Some(raw) = flatten_attr_expr(&args[0].value) {
                        if let Some(canon) = resolve_attr_id_name(&raw, ns_attrs, direct_attrs) {
                            expr.kind = ExprKind::Str(canon);
                            return;
                        }
                    }
                }
            }
            rewrite_attr_ids_in_expr(callee, ns_attrs, direct_attrs);
            for a in args {
                rewrite_attr_ids_in_expr(&mut a.value, ns_attrs, direct_attrs);
            }
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Range { start: left, end: right } => {
            rewrite_attr_ids_in_expr(left, ns_attrs, direct_attrs);
            rewrite_attr_ids_in_expr(right, ns_attrs, direct_attrs);
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::GenericInst { expr: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::TupleIndex { target: inner, .. }
        | ExprKind::Try(inner)
        | ExprKind::ArrayRepeat { value: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TryCast { expr: inner, .. }
        | ExprKind::Await(inner)
        | ExprKind::Old(inner) => {
            rewrite_attr_ids_in_expr(inner, ns_attrs, direct_attrs);
        }
        ExprKind::Index { target, index } => {
            rewrite_attr_ids_in_expr(target, ns_attrs, direct_attrs);
            rewrite_attr_ids_in_expr(index, ns_attrs, direct_attrs);
        }
        ExprKind::Lambda { body, .. } => rewrite_attr_ids_in_expr(body, ns_attrs, direct_attrs),
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                rewrite_attr_ids_in_expr(v, ns_attrs, direct_attrs);
            }
        }
        ExprKind::Tuple(xs) | ExprKind::List(xs) | ExprKind::MacroCall { args: xs, .. } => {
            for x in xs {
                rewrite_attr_ids_in_expr(x, ns_attrs, direct_attrs);
            }
        }
        ExprKind::Unsafe(b) | ExprKind::Comptime(b) | ExprKind::Block(b) | ExprKind::QuoteExpr(b) => {
            rewrite_attr_ids_in_block(b, ns_attrs, direct_attrs);
        }
        ExprKind::ComptimeIf { cond, then_block, else_branch }
        | ExprKind::If { cond, then_block, else_branch } => {
            rewrite_attr_ids_in_expr(cond, ns_attrs, direct_attrs);
            rewrite_attr_ids_in_block(then_block, ns_attrs, direct_attrs);
            if let Some(eb) = else_branch {
                rewrite_attr_ids_in_expr(eb, ns_attrs, direct_attrs);
            }
        }
        ExprKind::ComptimeFor { iter, body, .. } => {
            rewrite_attr_ids_in_expr(iter, ns_attrs, direct_attrs);
            rewrite_attr_ids_in_block(body, ns_attrs, direct_attrs);
        }
        ExprKind::Match { scrutinee, arms } => {
            rewrite_attr_ids_in_expr(scrutinee, ns_attrs, direct_attrs);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    rewrite_attr_ids_in_expr(g, ns_attrs, direct_attrs);
                }
                rewrite_attr_ids_in_expr(&mut arm.body, ns_attrs, direct_attrs);
            }
        }
        ExprKind::QuoteItems(items) => {
            for it in items {
                rewrite_attr_ids_in_item(it, ns_attrs, direct_attrs);
            }
        }
        ExprKind::Quantifier { lo, hi, body, .. } => {
            rewrite_attr_ids_in_expr(lo, ns_attrs, direct_attrs);
            rewrite_attr_ids_in_expr(hi, ns_attrs, direct_attrs);
            rewrite_attr_ids_in_expr(body, ns_attrs, direct_attrs);
        }
        _ => {}
    }
}

fn rewrite_attr_ids_in_item(
    item: &mut Item,
    ns_attrs: &BTreeMap<String, BTreeMap<String, String>>,
    direct_attrs: &BTreeMap<String, String>,
) {
    match item {
        Item::Fn(f) => rewrite_attr_ids_in_block(&mut f.body, ns_attrs, direct_attrs),
        Item::Impl(imp) => {
            for m in &mut imp.methods {
                rewrite_attr_ids_in_block(&mut m.body, ns_attrs, direct_attrs);
            }
        }
        Item::ComptimeBlock(b) => rewrite_attr_ids_in_block(b, ns_attrs, direct_attrs),
        Item::Macro(m) => rewrite_attr_ids_in_expr(&mut m.body, ns_attrs, direct_attrs),
        Item::MacroCall { args, .. } => {
            for a in args {
                rewrite_attr_ids_in_expr(a, ns_attrs, direct_attrs);
            }
        }
        Item::Const(c) => rewrite_attr_ids_in_expr(&mut c.value, ns_attrs, direct_attrs),
        _ => {}
    }
}

fn rewrite_item_attrs_map(
    item: &mut Item,
    ns_attrs: &BTreeMap<String, BTreeMap<String, String>>,
    direct_attrs: &BTreeMap<String, String>,
    diags: &mut Vec<ComptimeDiagnostic>,
) {
    rewrite_attr_ids_in_item(item, ns_attrs, direct_attrs);
    match item {
        Item::Fn(f) => rewrite_attrs_map(&mut f.attrs, ns_attrs, direct_attrs, diags),
        Item::ExternFn(ef) => rewrite_attrs_map(&mut ef.attrs, ns_attrs, direct_attrs, diags),
        Item::TypeAlias(ta) => rewrite_attrs_map(&mut ta.attrs, ns_attrs, direct_attrs, diags),
        Item::Record(r) => {
            rewrite_attrs_map(&mut r.attrs, ns_attrs, direct_attrs, diags);
            for f in &mut r.fields {
                rewrite_attrs_map(&mut f.attrs, ns_attrs, direct_attrs, diags);
            }
        }
        Item::Enum(e) => rewrite_attrs_map(&mut e.attrs, ns_attrs, direct_attrs, diags),
        Item::Union(u) => rewrite_attrs_map(&mut u.attrs, ns_attrs, direct_attrs, diags),
        Item::Bitfield(b) => rewrite_attrs_map(&mut b.attrs, ns_attrs, direct_attrs, diags),
        Item::Interface(i) => {
            rewrite_attrs_map(&mut i.attrs, ns_attrs, direct_attrs, diags);
            for m in &mut i.methods {
                rewrite_attrs_map(&mut m.attrs, ns_attrs, direct_attrs, diags);
            }
        }
        Item::Impl(imp) => {
            rewrite_attrs_map(&mut imp.attrs, ns_attrs, direct_attrs, diags);
            for m in &mut imp.methods {
                rewrite_attrs_map(&mut m.attrs, ns_attrs, direct_attrs, diags);
            }
        }
        Item::Const(c) => rewrite_attrs_map(&mut c.attrs, ns_attrs, direct_attrs, diags),
        Item::Macro(m) => rewrite_attrs_map(&mut m.attrs, ns_attrs, direct_attrs, diags),
        Item::AttrDecl(a) => rewrite_attrs_map(&mut a.attrs, ns_attrs, direct_attrs, diags),
        _ => {}
    }
}

fn load_virtual_mod_table(
    dotted: &str,
    loaded_mods: &mut BTreeMap<&'static str, BTreeMap<String, String>>,
    extra_items: &mut Vec<Item>,
    next_fid: &mut u32,
) -> Result<Option<BTreeMap<String, String>>, String> {
    let Some((mod_prefix, src)) = virtual_std_module(dotted) else {
        return Ok(None);
    };
    if let Some(existing) = loaded_mods.get(mod_prefix) {
        return Ok(Some(existing.clone()));
    }
    // Insert an empty sentinel first to guard against cyclic `pub import`s.
    loaded_mods.insert(mod_prefix, BTreeMap::new());
    let fid = *next_fid;
    *next_fid += 1;
    let mprog = parse_with_file_id(src, fid)
        .map_err(|e| format!("virtual std module `{}` parse error: {}", mod_prefix, e))?;
    let mut tbl = BTreeMap::new();
    let mut all_tbl = BTreeMap::new();
    let mut kept_mod_items = Vec::with_capacity(mprog.items.len());
    for mut mi in mprog.items {
        if let Item::Import {
            is_pub, kind, ..
        } = &mi
        {
            let target_segs = match kind {
                Some(ImportKind::Package(s))
                | Some(ImportKind::Glob(s))
                | Some(ImportKind::Selective { segments: s, .. }) => Some(s.as_slice()),
                _ => None,
            };
            if let Some(s) = target_segs {
                let dep_dotted = s.join(".");
                if let Some(dep_tbl) =
                    load_virtual_mod_table(&dep_dotted, loaded_mods, extra_items, next_fid)?
                {
                    if *is_pub {
                        match kind {
                            Some(ImportKind::Package(_)) | Some(ImportKind::Glob(_)) => {
                                for (k, v) in dep_tbl {
                                    tbl.entry(k).or_insert(v);
                                }
                            }
                            Some(ImportKind::Selective { names, .. }) => {
                                for nm in names {
                                    if let Some(v) = dep_tbl.get(&nm.name) {
                                        let local =
                                            nm.alias.clone().unwrap_or_else(|| nm.name.clone());
                                        tbl.entry(local).or_insert_with(|| v.clone());
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
            }
        }
        if let Item::AttrDecl(ref mut a) = mi {
            let short = a.name.clone();
            let builtin = a.attrs.iter().find_map(|ma| {
                if ma.name == "builtin_attr" {
                    ma.args.first().and_then(|arg| match &arg.value.kind {
                        ExprKind::Str(sv) => Some(sv.clone()),
                        _ => None,
                    })
                } else {
                    None
                }
            });
            let canon = builtin.unwrap_or_else(|| format!("{}.{}", mod_prefix, short));
            a.canonical_name = Some(canon.clone());
            a.name = canon.clone();
            all_tbl.insert(short.clone(), canon.clone());
            if a.is_pub {
                tbl.insert(short, canon);
            }
        }
        kept_mod_items.push(mi);
    }
    let empty_ns = BTreeMap::new();
    for mi in &mut kept_mod_items {
        rewrite_attr_ids_in_item(mi, &empty_ns, &all_tbl);
    }
    extra_items.extend(kept_mod_items);
    loaded_mods.insert(mod_prefix, tbl.clone());
    Ok(Some(tbl))
}

/// Resolves explicit `import std.<domain>` statements in a single-file `Program` parsed by `parse()`.
pub fn resolve_virtual_std_imports(prog: &mut Program) -> Result<(), String> {
    let mut ns_attrs: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut direct_attrs: BTreeMap<String, String> = BTreeMap::new();
    let mut loaded_mods: BTreeMap<&'static str, BTreeMap<String, String>> = BTreeMap::new();
    let mut extra_items: Vec<Item> = Vec::new();
    let mut kept_items: Vec<Item> = Vec::with_capacity(prog.items.len());
    let mut next_fid: u32 = 1;

    // Index any local `pub attr` declarations in the single file itself.
    for item in &prog.items {
        if let Item::AttrDecl(a) = item {
            direct_attrs.insert(a.name.clone(), a.canonical().to_string());
        }
    }

    for item in std::mem::take(&mut prog.items) {
        if let Item::Import { alias, kind, .. } = &item {
            let (segs, mode) = match kind {
                Some(ImportKind::Package(s)) => (Some(s.as_slice()), 0),
                Some(ImportKind::Glob(s)) => (Some(s.as_slice()), 1),
                Some(ImportKind::Selective { segments, .. }) => (Some(segments.as_slice()), 2),
                _ => (None, -1),
            };
            if let Some(s) = segs {
                let dotted = s.join(".");
                if let Some(mod_table) =
                    load_virtual_mod_table(&dotted, &mut loaded_mods, &mut extra_items, &mut next_fid)?
                {
                    match mode {
                        0 => {
                            let ns = alias
                                .clone()
                                .unwrap_or_else(|| s.last().cloned().unwrap_or_default());
                            ns_attrs.insert(ns, mod_table.clone());
                            if alias.is_none() && s.len() > 1 {
                                ns_attrs.insert(dotted, mod_table);
                            }
                        }
                        1 => {
                            for (k, v) in mod_table {
                                direct_attrs.insert(k, v);
                            }
                        }
                        2 => {
                            if let Some(ImportKind::Selective { names, .. }) = kind {
                                for nm in names {
                                    if let Some(v) = mod_table.get(&nm.name) {
                                        let local =
                                            nm.alias.clone().unwrap_or_else(|| nm.name.clone());
                                        direct_attrs.insert(local, v.clone());
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    continue;
                }
            }
        }
        kept_items.push(item);
    }

    if !ns_attrs.is_empty() || !direct_attrs.is_empty() {
        for item in &mut kept_items {
            rewrite_item_attrs_map(
                item,
                &ns_attrs,
                &direct_attrs,
                &mut prog.comptime_diagnostics,
            );
        }
    }
    extra_items.extend(kept_items);
    prog.items = extra_items;
    Ok(())
}
