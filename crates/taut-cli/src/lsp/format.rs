use taut_syntax::{
    Attr, AttrDecl, BitfieldDecl, ConstDecl, EnumDecl, Expr, ExprKind, FnDecl, InterfaceDecl,
    InterfaceMethodDecl, Item, LayoutEngine, MacroDecl, Program, RecordDecl, Span, TypeAliasDecl,
    UnionDecl,
};
use super::hints::guess_var_type_in_source;
use taut_verify::{CheckReport, ProofTier};

pub(super) fn format_expanded_impl(im: &taut_syntax::ImplDecl) -> String {
    let mut out = String::new();
    out.push_str("impl ");
    if !im.type_params.is_empty() {
        out.push('[');
        out.push_str(&im.type_params.join(", "));
        out.push_str("] ");
    }
    out.push_str(&im.target_ty.display_name());
    if let Some(iface) = &im.interface {
        out.push_str(" : ");
        out.push_str(&iface.display_name());
    }
    out.push_str(" {\n");
    for m in &im.methods {
        out.push_str("    ");
        out.push_str(&format_fn_sig(m));
        out.push_str(" { ... }\n");
    }
    out.push('}');
    out
}


fn find_attr_in_slice<'a>(
    attrs: &'a [Attr],
    active_fid: u32,
    line0: usize,
    ch0: usize,
) -> Option<&'a Attr> {
    let target_line = line0 + 1;
    for a in attrs {
        if a.span.file_id == active_fid && a.span.line == target_line {
            let start = a.span.col.saturating_sub(1);
            let end = start + a.display_name().len() + 2;
            if ch0 >= start && ch0 <= end {
                return Some(a);
            }
        }
    }
    None
}

pub(super) fn find_attr_at_position<'a>(
    prog: &'a Program,
    active_fid: u32,
    line0: usize,
    ch0: usize,
) -> Option<&'a Attr> {
    for item in &prog.items {
        let found = match item {
            Item::Fn(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::ExternFn(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::TypeAlias(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Record(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0).or_else(|| {
                d.fields
                    .iter()
                    .find_map(|f| find_attr_in_slice(&f.attrs, active_fid, line0, ch0))
            }),
            Item::Enum(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Union(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Bitfield(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Interface(d) => {
                find_attr_in_slice(&d.attrs, active_fid, line0, ch0).or_else(|| {
                    d.methods
                        .iter()
                        .find_map(|m| find_attr_in_slice(&m.attrs, active_fid, line0, ch0))
                })
            }
            Item::Impl(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0).or_else(|| {
                d.methods
                    .iter()
                    .find_map(|m| find_attr_in_slice(&m.attrs, active_fid, line0, ch0))
            }),
            Item::Const(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::Macro(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            Item::AttrDecl(d) => find_attr_in_slice(&d.attrs, active_fid, line0, ch0),
            _ => None,
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

pub(super) fn find_attr_decl<'a>(prog: &'a Program, name: &str) -> Option<&'a AttrDecl> {
    // 1. Exact canonical or direct name match
    for item in &prog.items {
        if let Item::AttrDecl(a) = item {
            if a.name == name || a.canonical() == name {
                return Some(a);
            }
        }
    }
    // 2. Module-qualified shorthand match (e.g. `@web.get` -> `std.web.app.get`, `@lock.lattice` -> `std.lock.lock.lattice`)
    if let Some((ns, member)) = name.rsplit_once('.') {
        let suffix = format!(".{}", member);
        let ns_seg = format!(".{}.", ns);
        let ns_prefix = format!("{}.", ns);
        let mut fallback: Option<&'a AttrDecl> = None;
        for item in &prog.items {
            if let Item::AttrDecl(a) = item {
                let canon = a.canonical();
                if canon.ends_with(&suffix) {
                    if canon.contains(&ns_seg) || canon.starts_with(&ns_prefix) {
                        return Some(a);
                    }
                    if fallback.is_none() {
                        fallback = Some(a);
                    }
                }
            }
        }
        if fallback.is_some() {
            return fallback;
        }
    }
    // 3. Bare short name match (e.g. `import std.web.app.{get}` -> `@get`)
    let bare_suffix = format!(".{}", name);
    for item in &prog.items {
        if let Item::AttrDecl(a) = item {
            if a.canonical().ends_with(&bare_suffix) {
                return Some(a);
            }
        }
    }
    None
}

pub(super) fn find_top_level_item_span(prog: &Program, name: &str) -> Option<Span> {
    for item in prog.items.iter().chain(prog.comptime_items.iter()) {
        match item {
            Item::Fn(f) if f.name == name => return Some(f.span),
            Item::ExternFn(f) if f.name == name => return Some(f.span),
            Item::Record(r) if r.name == name => return Some(r.span),
            Item::Union(u) if u.name == name => return Some(u.span),
            Item::Bitfield(b) if b.name == name => return Some(b.span),
            Item::Enum(e) if e.name == name => return Some(e.span),
            Item::Interface(i) if i.name == name => return Some(i.span),
            Item::TypeAlias(t) if t.name == name => return Some(t.span),
            Item::Const(c) if c.name == name => return Some(c.span),
            Item::Macro(m) if m.name == name => return Some(m.span),
            Item::AttrDecl(a) if a.name == name => return Some(a.span),
            _ => {}
        }
    }
    None
}

pub(super) fn type_head_base(display: &str) -> &str {
    display.split('[').next().unwrap_or(display).trim()
}

pub(super) fn impl_matches_receiver_type(im: &taut_syntax::ImplDecl, receiver_ty: &str) -> bool {
    let target = im.target_ty.display_name();
    if target == receiver_ty {
        return true;
    }
    let r_base = type_head_base(receiver_ty);
    let t_base = type_head_base(&target);
    if t_base != r_base {
        return false;
    }
    !im.type_params.is_empty() || !target.contains('[') || !receiver_ty.contains('[')
}

pub(super) fn find_member_span(prog: &Program, receiver_ty: &str, member: &str) -> Option<Span> {
    let base = type_head_base(receiver_ty);
    // Pass 1: exact impl target match (e.g. `impl Boxed[Int]` over `impl Boxed[Text]`)
    for item in &prog.items {
        if let Item::Impl(im) = item {
            if im.target_ty.display_name() == receiver_ty {
                for m in &im.methods {
                    if m.name == member {
                        return Some(m.span);
                    }
                }
            }
        }
    }
    // Pass 2: generic impl or record/union/bitfield/enum member by base type
    for item in &prog.items {
        match item {
            Item::Impl(im) if impl_matches_receiver_type(im, receiver_ty) => {
                for m in &im.methods {
                    if m.name == member {
                        return Some(m.span);
                    }
                }
            }
            Item::Record(r) if r.name == base => {
                for f in &r.fields {
                    if f.name == member {
                        return Some(f.span);
                    }
                }
            }
            Item::Union(u) if u.name == base => {
                for f in &u.fields {
                    if f.name == member {
                        return Some(f.span);
                    }
                }
            }
            Item::Bitfield(b) if b.name == base => {
                for f in &b.fields {
                    if f.name == member {
                        return Some(f.span);
                    }
                }
            }
            Item::Enum(e) if e.name == base => {
                for v in &e.variants {
                    if v.name == member {
                        return Some(v.span);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn find_any_impl_method_span(prog: &Program, member: &str) -> Option<Span> {
    for item in &prog.items {
        if let Item::Impl(im) = item {
            for m in &im.methods {
                if m.name == member {
                    return Some(m.span);
                }
            }
        }
    }
    None
}

pub(super) fn format_member_hover(
    prog: &Program,
    receiver_ty: &str,
    member: &str,
    report: Option<&CheckReport>,
) -> Option<String> {
    let base = type_head_base(receiver_ty);
    // Pass 1: exact impl target match (e.g. `impl Boxed[Int]` over `impl Boxed[Text]`)
    for item in &prog.items {
        if let Item::Impl(im) = item {
            if im.target_ty.display_name() == receiver_ty {
                for m in &im.methods {
                    if m.name == member {
                        return Some(format_fn_hover(m, Some(&im.target_ty.display_name()), report));
                    }
                }
            }
        }
    }
    // Pass 2: generic impl or record/bitfield field by base type
    for item in &prog.items {
        match item {
            Item::Impl(im) if impl_matches_receiver_type(im, receiver_ty) => {
                for m in &im.methods {
                    if m.name == member {
                        return Some(format_fn_hover(m, Some(&im.target_ty.display_name()), report));
                    }
                }
            }
            Item::Record(r) if r.name == base => {
                for f in &r.fields {
                    if f.name == member {
                        let pred = f
                            .predicate
                            .as_ref()
                            .map(|w| format!(" where {}", expr_brief(w)))
                            .unwrap_or_default();
                        return Some(format!(
                            "```taut\n{}.{} {}{}\n```\n\nField of record `{}`.",
                            r.name,
                            f.name,
                            f.ty.display_name(),
                            pred,
                            r.name
                        ));
                    }
                }
            }
            Item::Bitfield(b) if b.name == base => {
                for f in &b.fields {
                    if f.name == member {
                        return Some(format!(
                            "```taut\n{}.{}: {} bits\n```\n\nField of bitfield `{}` (`{}`).",
                            b.name,
                            f.name,
                            f.bits,
                            b.name,
                            b.backing_ty.display_name()
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn attribute_hover(name: &str) -> Option<String> {
    let desc = match name {
        "web.get" => "```taut\n@web.get(\"/path\")\n```\n\nHTTP `GET` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(get))` and `mount_annotated_routes!()` with zero runtime reflection.",
        "web.post" => "```taut\n@web.post(\"/path\")\n```\n\nHTTP `POST` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(post))` and `mount_annotated_routes!()`.",
        "web.put" => "```taut\n@web.put(\"/path\")\n```\n\nHTTP `PUT` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(put))` and `mount_annotated_routes!()`.",
        "web.delete" => "```taut\n@web.delete(\"/path\")\n```\n\nHTTP `DELETE` route handler attribute (`import std.web.app as web`). Discovered at compile time by `fns_with_attr(attr_id(delete))` and `mount_annotated_routes!()`.",
        "ffi.repr" => "```taut\n@ffi.repr(C)\n```\n\nC-ABI compatible record memory layout for FFI and deterministic byte offsets (`size_of`, `align_of`, `offset_of`).",
        "ffi.packed" => "```taut\n@ffi.packed\n```\n\nUnaligned packed struct layout (`align = 1`, zero inter-field padding).",
        "ffi.align" => "```taut\n@ffi.align(N)\n```\n\nExplicit minimum power-of-two byte alignment for a record or union.",
        "ffi.export" => "```taut\n@ffi.export\n```\n\nExport function with C ABI symbol name for `--lib static|shared` and `--emit-header`.",
        "ffi.link" => "```taut\n@ffi.link(\"libname\")\n```\n\nLink an external C/native library for `extern \"C\"` declarations.",
        "cfg" => "```taut\n@cfg(os = \"macos\")\n```\n\nCompile-time conditional compilation predicate (`os`, `arch`, `family`, `target_pointer_width`, `not(...)`).",
        "derive" => "```taut\n@derive(Eq, Hash, ToJson, FromJson, JsonSchema)\n```\n\nCompile-time interface derivation with automatic refinement-preserving validation.",
        "evolve.schema" => "```taut\n@evolve.schema(\"namespace.Entity\")\n```\n\nMarks a record for versioned schema evolution and SMT compatibility verification (`taut evolve check`).",
        "evolve.field" => "```taut\n@evolve.field(N)\n```\n\nOptional explicit stable wire/storage field ID for `@evolve.schema` records.",
        "evolve.migration" => "```taut\n@evolve.migration(entity = \"T\", from = \"v1\", to = \"v2\", down = fn_name)\n```\n\nRegisters pure-function schema evolution verified by `taut evolve check`.",
        "mem.no_heap" => "```taut\n@mem.no_heap\n```\n\nCompile-time contract guaranteeing the function performs zero heap allocations (`E0701`).",
        "mem.fip" => "```taut\n@mem.fip\n```\n\nFunctional-In-Place reuse contract guaranteeing zero fresh heap allocation (`E0702`).",
        "mem.arena" => "```taut\n@mem.arena\n```\n\nScoped bump-arena memory management for the function.",
        "gpu.kernel" => "```taut\n@gpu.kernel\n```\n\nSingle-source GPU compute kernel lowered to Metal, CUDA, WGSL, and SPIR-V.",
        "gpu.graph" => "```taut\n@gpu.graph\n```\n\nFused GPU kernel pipeline graph.",
        "verify.model_check" => "```taut\n@verify.model_check(name = \"...\", init = ..., events = ..., invariants = [...])\n```\n\nExhaustive Shared-MIR state-machine model check (also exportable to TLA+).",
        "verify.lemma" => "```taut\n@verify.lemma\n```\n\nZero-overhead proof lemma whose `ensures` facts are injected into callers.",
        "verify.checkfree" => "```taut\n@verify.checkfree\n```\n\nRequires all array/slice bounds checks to be proved away statically (`E0704`).",
        "verify.strict_match" => "```taut\n@verify.strict_match\n```\n\nEnforces explicit pattern coverage without top-level wildcard `_` fallback (`E0302`).",
        "lock.lattice" => "```taut\n@lock.lattice\n```\n\nDeclares an enum whose variant order defines a deadlock-free lock acquisition lattice.",
        "lock.acquires" => "```taut\n@lock.acquires(LockA, LockB)\n```\n\nDeclares the sequence of locks acquired by a function, verified against `@lock.lattice`.",
        "test" => "```taut\n@test\nfn my_test() { ... }\n```\n\nMarks a test function discovered and executed by `taut test`.",
        "ghost" => "```taut\n@ghost\n```\n\nMarks a proof-only field or function that is statically verified and erased before codegen.",
        "bitfield" => "```taut\n@bitfield(UInt16)\npub record Flags { @bits(1) syn UInt16 }\n```\n\nDeclares a bit-packed record backed by an unsigned integer type.",
        "must_use" => "```taut\n@must_use\n```\n\nRequires callers to consume or explicitly `discard` the return value (`E0215`).",
        _ => return None,
    };
    Some(desc.to_string())
}

pub(super) fn infer_receiver_type(src: &str, receiver: &str, prog: &Program) -> Option<String> {
    // 1. Direct type name (e.g. `HttpResponse.text`, `Option.Some`)
    if receiver.chars().next().is_some_and(|c| c.is_uppercase()) {
        return Some(receiver.to_string());
    }
    // 2. Direct parameter / literal annotation from source text
    if let Some(ty) = guess_var_type_in_source(src, receiver) {
        return Some(ty);
    }
    // 3. Infer from function call initializer: `let app = build_app()` or `var conn = match http_connect(...) { ... }`
    for line in src.lines() {
        for pat in [
            format!("let {} = ", receiver),
            format!("var {} = ", receiver),
        ] {
            if let Some(idx) = line.find(&pat) {
                let mut rest = line[idx + pat.len()..].trim();
                let is_match = if let Some(after) = rest.strip_prefix("match ") {
                    rest = after.trim();
                    true
                } else {
                    false
                };
                let callee: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !callee.is_empty() {
                    for it in &prog.items {
                        if let Item::Fn(f) = it {
                            if f.name == callee {
                                if let Some(rt) = &f.ret_ty {
                                    if is_match {
                                        if let taut_syntax::TypeExpr::Named { name, args, .. } = rt {
                                            if (name == "Result" || name == "Option") && !args.is_empty() {
                                                return Some(args[0].display_name());
                                            }
                                        }
                                    }
                                    return Some(rt.display_name());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn is_item_pub(item: &Item) -> bool {
    match item {
        Item::Fn(d) => d.is_pub,
        Item::Record(d) => d.is_pub,
        Item::Union(d) => d.is_pub,
        Item::Bitfield(d) => d.is_pub,
        Item::Enum(d) => d.is_pub,
        Item::Interface(d) => d.is_pub,
        Item::TypeAlias(d) => d.is_pub,
        Item::Const(d) => d.is_pub,
        Item::Macro(d) => d.is_pub,
        Item::ExternFn(d) => d.is_pub,
        _ => false,
    }
}

pub(super) fn item_completion_info(item: &Item) -> Option<(String, u32, String)> {
    match item {
        Item::Fn(f) => Some((f.name.clone(), 3, format_fn_sig(f))),
        Item::ExternFn(ef) => Some((ef.name.clone(), 3, format!("extern \"C\" fn {}", ef.name))),
        Item::Record(r) => Some((r.name.clone(), 22, format!("record {}", r.name))),
        Item::Union(u) => Some((u.name.clone(), 22, format!("union {}", u.name))),
        Item::Bitfield(b) => Some((
            b.name.clone(),
            22,
            format!("@bitfield({}) record {}", b.backing_ty.display_name(), b.name),
        )),
        Item::Enum(e) => Some((e.name.clone(), 13, format!("enum {}", e.name))),
        Item::Interface(i) => Some((i.name.clone(), 8, format!("interface {}", i.name))),
        Item::TypeAlias(t) => Some((t.name.clone(), 22, format!("type {}", t.name))),
        Item::Const(c) => Some((c.name.clone(), 21, format!("const {}", c.name))),
        Item::Macro(m) => Some((format!("{}!", m.name), 15, format!("macro {}", m.name))),
        _ => None,
    }
}

fn format_attrs(attrs: &[Attr]) -> String {
    attrs
        .iter()
        .map(|a| {
            let disp = a.display_name();
            if a.args.is_empty() {
                format!("@{}", disp)
            } else {
                let args: Vec<String> = a
                    .args
                    .iter()
                    .map(|arg| {
                        let v = expr_brief(&arg.value);
                        if let Some(k) = &arg.key {
                            format!("{} = {}", k, v)
                        } else {
                            v
                        }
                    })
                    .collect();
                format!("@{}({})", disp, args.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn format_fn_sig(f: &FnDecl) -> String {
    let mut s = String::new();
    if f.is_pub {
        s.push_str("pub ");
    }
    if f.is_comptime {
        s.push_str("comptime ");
    }
    if f.is_test {
        s.push_str("test ");
    }
    if f.is_unsafe {
        s.push_str("unsafe ");
    }
    if f.is_async {
        s.push_str("async ");
    }
    if f.is_ghost {
        if !f.is_pure && f.ret_ty.is_none() {
            s.push_str("lemma ");
            s.push_str(&f.name);
        } else {
            s.push_str("ghost ");
            if f.is_pure {
                s.push_str("pure ");
            }
            s.push_str("fn ");
            s.push_str(&f.name);
        }
    } else {
        if f.is_pure {
            s.push_str("pure ");
        }
        s.push_str("fn ");
        s.push_str(&f.name);
    }
    if !f.type_params.is_empty() {
        s.push('[');
        s.push_str(&f.type_params.join(", "));
        s.push(']');
    }
    s.push('(');
    let ps: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let mut ps = String::new();
            if p.is_inout {
                ps.push_str("inout ");
            }
            ps.push_str(&p.name);
            if p.name != "self" {
                ps.push(' ');
                ps.push_str(&p.ty.display_name());
            }
            if let Some(w) = &p.predicate {
                ps.push_str(&format!(" where {}", expr_brief(w)));
            }
            ps
        })
        .collect();
    s.push_str(&ps.join(", "));
    s.push(')');
    if let Some(rt) = &f.ret_ty {
        s.push(' ');
        s.push_str(&rt.display_name());
    }
    s
}

pub(super) fn format_iface_method_sig(m: &InterfaceMethodDecl) -> String {
    let mut s = String::new();
    if m.is_async {
        s.push_str("async ");
    }
    if m.is_pure {
        s.push_str("pure ");
    }
    s.push_str("fn ");
    s.push_str(&m.name);
    if !m.type_params.is_empty() {
        s.push('[');
        s.push_str(&m.type_params.join(", "));
        s.push(']');
    }
    s.push('(');
    let ps: Vec<String> = m
        .params
        .iter()
        .map(|p| {
            if p.name == "self" {
                if p.is_inout { "inout self".into() } else { "self".into() }
            } else {
                format!("{} {}", p.name, p.ty.display_name())
            }
        })
        .collect();
    s.push_str(&ps.join(", "));
    s.push(')');
    if let Some(rt) = &m.ret_ty {
        s.push(' ');
        s.push_str(&rt.display_name());
    }
    s
}

pub(super) fn format_fn_hover(f: &FnDecl, impl_target: Option<&str>, report: Option<&CheckReport>) -> String {
    let mut out = String::new();
    out.push_str("```taut\n");
    if !f.attrs.is_empty() {
        out.push_str(&format_attrs(&f.attrs));
        out.push('\n');
    }
    out.push_str(&format_fn_sig(f));
    for r in &f.requires {
        out.push_str(&format!("\n  requires {}", expr_brief(r)));
    }
    for e in &f.ensures {
        out.push_str(&format!("\n  ensures {}", expr_brief(e)));
    }
    out.push_str("\n```");
    if let Some(t) = impl_target {
        out.push_str(&format!("\n\nMethod on `{}`", t));
    }
    if let Some(rep) = report {
        let fn_start = f.span.start;
        let fn_end = f.body.span.end.max(f.span.end);
        let fn_l0 = rep
            .proofs
            .iter()
            .filter(|p| {
                p.span.file_id == f.span.file_id
                    && p.span.start >= fn_start
                    && p.span.start <= fn_end
                    && p.tier == ProofTier::L0Fast
            })
            .count();
        let fn_l1 = rep
            .proofs
            .iter()
            .filter(|p| {
                p.span.file_id == f.span.file_id
                    && p.span.start >= fn_start
                    && p.span.start <= fn_end
                    && p.tier == ProofTier::L1Smt
            })
            .count();
        let fn_bounds = rep
            .mir
            .proved_safe_indices
            .iter()
            .filter(|&&off| off >= fn_start && off <= fn_end)
            .count();
        let fn_no_ov = rep
            .mir
            .proved_no_overflow
            .iter()
            .filter(|&&off| off >= fn_start && off <= fn_end)
            .count();
        let fn_has_err = rep.diagnostics.iter().any(|d| {
            d.span.file_id == f.span.file_id && d.span.start >= fn_start && d.span.start <= fn_end
        });
        let status = if fn_has_err {
            "FAIL"
        } else if rep.ok {
            "PASS"
        } else {
            "PASS (other errors in file)"
        };

        if fn_l0 + fn_l1 > 0 {
            out.push_str(&format!(
                "\n\n*Verification*: {} L0-fast + {} L1-Z3 proofs checked ({})",
                fn_l0, fn_l1, status
            ));
        } else {
            let mod_l0 = rep.summary.l0_fast_proofs;
            let mod_l1 = rep.summary.l1_smt_proofs;
            if mod_l0 + mod_l1 > 0 {
                out.push_str(&format!(
                    "\n\n*Verification*: {} L0-fast + {} L1-Z3 module proofs checked ({})",
                    mod_l0,
                    mod_l1,
                    if rep.ok { "PASS" } else { "FAIL" }
                ));
            }
        }

        let mut auto_parts = Vec::new();
        if fn_bounds > 0 {
            auto_parts.push(format!(
                "{} bounds check{} elided",
                fn_bounds,
                if fn_bounds == 1 { "" } else { "s" }
            ));
        }
        if fn_no_ov > 0 {
            auto_parts.push(format!("{} overflow-free (nsw)", fn_no_ov));
        }
        if (fn_bounds > 0 || fn_no_ov > 0) && rep.summary.farkas_kernel_audited > 0 {
            auto_parts.push(format!(
                "{} Farkas kernel-audited",
                rep.summary.farkas_kernel_audited
            ));
        }
        if !auto_parts.is_empty() {
            out.push_str(&format!(
                "\n\n*Auto-proved (zero annotation)*: {}",
                auto_parts.join(" · ")
            ));
        }

        let summary_key = if let Some(t) = impl_target {
            let base = t.split('[').next().unwrap_or(t);
            format!("__m__{}__{}", base, f.name)
        } else {
            f.name.clone()
        };
        if let Some(fs) = rep.mir.fn_summaries.get(&summary_key) {
            if let Some((lo, hi)) = fs.inferred_ret_interval {
                out.push_str(&format!("\n\n*Inferred return range*: `[{}, {}]`", lo, hi));
            }
        }
    }
    out
}

fn format_record_hover(r: &RecordDecl, layout: &LayoutEngine) -> String {
    let mut out = String::from("```taut\n");
    if !r.attrs.is_empty() {
        out.push_str(&format_attrs(&r.attrs));
        out.push('\n');
    }
    if r.is_pub {
        out.push_str("pub ");
    }
    out.push_str("record ");
    out.push_str(&r.name);
    if !r.type_params.is_empty() {
        out.push('[');
        out.push_str(&r.type_params.join(", "));
        out.push(']');
    }
    out.push_str(" {\n");
    for f in &r.fields {
        out.push_str(&format!("    {} {}", f.name, f.ty.display_name()));
        if let Some(w) = &f.predicate {
            out.push_str(&format!(" where {}", expr_brief(w)));
        }
        out.push('\n');
    }
    out.push_str("}\n```");

    if let Some(sl) = layout.struct_layout(&r.name) {
        let repr = if sl.is_packed {
            "@ffi.packed"
        } else if sl.is_c_repr {
            "@ffi.repr(C)"
        } else {
            "default"
        };
        out.push_str(&format!(
            "\n\n**Layout** (`{}`): `size_of = {} B`, `align_of = {} B`",
            repr, sl.size, sl.align
        ));
        if !sl.fields.is_empty() {
            out.push_str("\n\n| Field | Offset | Size | Align |\n|---|---:|---:|---:|");
            for fl in &sl.fields {
                out.push_str(&format!(
                    "\n| `{}` | `+{}` | `{} B` | `{} B` |",
                    fl.name, fl.byte_offset, fl.byte_size, fl.align
                ));
            }
        }
    }
    out
}

fn format_union_hover(u: &UnionDecl, layout: &LayoutEngine) -> String {
    let mut out = String::from("```taut\n");
    if u.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("union {} {{\n", u.name));
    for f in &u.fields {
        out.push_str(&format!("    {} {}\n", f.name, f.ty.display_name()));
    }
    out.push_str("}\n```");
    if let Some(ul) = layout.union_layout(&u.name) {
        out.push_str(&format!(
            "\n\n**C Union Layout**: `size_of = {} B`, `align_of = {} B` (all fields at offset `+0`)",
            ul.size, ul.align
        ));
    }
    out
}

fn format_bitfield_hover(b: &BitfieldDecl, layout: &LayoutEngine) -> String {
    let mut out = format!("```taut\n@bitfield({})\n", b.backing_ty.display_name());
    if b.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("record {} {{\n", b.name));
    for f in &b.fields {
        out.push_str(&format!("    @bits({}) {} {}\n", f.bits, f.name, b.backing_ty.display_name()));
    }
    out.push_str("}\n```");
    if let Some(bl) = layout.bitfield_layout(&b.name) {
        out.push_str(&format!(
            "\n\n**Bitfield Layout**: backing `{}` ({} bits used / {} bits)\n\n| Field | Bits | Mask |\n|---|---|---|",
            bl.backing.canonical_name(),
            bl.total_bits,
            bl.backing.bit_width()
        ));
        for f in &bl.fields {
            out.push_str(&format!(
                "\n| `{}` | `[{}..{})` ({}b) | `0x{:x}` |",
                f.name,
                f.bit_offset,
                f.bit_offset + f.bit_width,
                f.bit_width,
                f.mask
            ));
        }
    }
    out
}

fn format_type_alias_hover(t: &TypeAliasDecl) -> String {
    let mut out = String::from("```taut\n");
    if t.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("type {} = {}", t.name, t.base.display_name()));
    if let Some(w) = &t.predicate {
        out.push_str(&format!(" where {}", expr_brief(w)));
    }
    out.push_str("\n```");
    out
}

fn format_enum_hover(e: &EnumDecl) -> String {
    let mut out = String::from("```taut\n");
    if e.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("enum {} {{\n", e.name));
    for v in &e.variants {
        if v.fields.is_empty() {
            out.push_str(&format!("    {}\n", v.name));
        } else {
            let ps: Vec<String> = v
                .fields
                .iter()
                .map(|f| format!("{} {}", f.name, f.ty.display_name()))
                .collect();
            out.push_str(&format!("    {}({})\n", v.name, ps.join(", ")));
        }
    }
    out.push_str("}\n```");
    out
}

fn format_interface_hover(i: &InterfaceDecl) -> String {
    let mut out = String::from("```taut\n");
    if i.is_pub {
        out.push_str("pub ");
    }
    out.push_str(&format!("interface {} {{\n", i.name));
    for m in &i.methods {
        out.push_str(&format!("    {}\n", format_iface_method_sig(m)));
    }
    out.push_str("}\n```");
    out
}

fn format_const_hover(c: &ConstDecl) -> String {
    format!(
        "```taut\n{}const {} {} = {}\n```",
        if c.is_pub { "pub " } else { "" },
        c.name,
        c.ty.display_name(),
        expr_brief(&c.value)
    )
}

pub(super) fn format_attr_decl_sig(a: &AttrDecl) -> String {
    let mut s = String::new();
    if a.is_pub {
        s.push_str("pub ");
    }
    s.push_str("attr ");
    let short = a.name.rsplit('.').next().unwrap_or(&a.name);
    s.push_str(short);
    if !a.params.is_empty() {
        s.push('(');
        let ps: Vec<String> = a
            .params
            .iter()
            .map(|p| {
                if p.is_variadic {
                    format!("...{} {}", p.name, p.ty.display_name())
                } else {
                    format!("{} {}", p.name, p.ty.display_name())
                }
            })
            .collect();
        s.push_str(&ps.join(", "));
        s.push(')');
    }
    s
}

pub(super) fn format_attr_decl_hover(a: &AttrDecl) -> String {
    let mut out = format!("```taut\n{}\n```", format_attr_decl_sig(a));
    if let Some(doc) = attribute_hover(&a.name).or_else(|| {
        let short = a.name.rsplit('.').next().unwrap_or(&a.name);
        if a.name.starts_with("std.web.app.") {
            attribute_hover(&format!("web.{}", short))
        } else if a.name.starts_with("std.lock.") {
            attribute_hover(&format!("lock.{}", short))
        } else {
            None
        }
    }) {
        if let Some((_, rest)) = doc.split_once("\n\n") {
            out.push_str("\n\n");
            out.push_str(rest);
        }
    } else {
        out.push_str(&format!(
            "\n\nDeclared Taut compile-time attribute (`@{}`).",
            a.canonical()
        ));
    }
    out
}

fn format_macro_hover(m: &MacroDecl) -> String {
    format!(
        "```taut\n{}macro {}({})\n```\n\nCompile-time declarative AST macro.",
        if m.is_pub { "pub " } else { "" },
        m.name,
        m.params.join(", ")
    )
}

pub(super) fn format_item_hover(
    prog: &Program,
    layout: &LayoutEngine,
    report: Option<&CheckReport>,
    name: &str,
) -> Option<String> {
    for item in prog.items.iter().chain(prog.comptime_items.iter()) {
        match item {
            Item::Fn(f) if f.name == name => return Some(format_fn_hover(f, None, report)),
            Item::Record(r) if r.name == name => return Some(format_record_hover(r, layout)),
            Item::Union(u) if u.name == name => return Some(format_union_hover(u, layout)),
            Item::Bitfield(b) if b.name == name => return Some(format_bitfield_hover(b, layout)),
            Item::Enum(e) if e.name == name => return Some(format_enum_hover(e)),
            Item::Interface(i) if i.name == name => return Some(format_interface_hover(i)),
            Item::TypeAlias(t) if t.name == name => return Some(format_type_alias_hover(t)),
            Item::Const(c) if c.name == name => return Some(format_const_hover(c)),
            Item::Macro(m) if m.name == name => return Some(format_macro_hover(m)),
            Item::AttrDecl(a) if a.name == name => return Some(format_attr_decl_hover(a)),
            _ => {}
        }
    }
    None
}

fn expr_brief(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Int(n) => n.to_string(),
        ExprKind::Float(f) => f.to_string(),
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Str(s) => format!("{:?}", s),
        ExprKind::Ident(s) => s.clone(),
        ExprKind::Binary { op, left, right } => {
            let op_s = match op {
                taut_syntax::BinOp::Add => "+",
                taut_syntax::BinOp::Sub => "-",
                taut_syntax::BinOp::Mul => "*",
                taut_syntax::BinOp::Div => "/",
                taut_syntax::BinOp::Mod => "%",
                taut_syntax::BinOp::MatMul => "@",
                taut_syntax::BinOp::Eq => "==",
                taut_syntax::BinOp::Ne => "!=",
                taut_syntax::BinOp::Lt => "<",
                taut_syntax::BinOp::Le => "<=",
                taut_syntax::BinOp::Gt => ">",
                taut_syntax::BinOp::Ge => ">=",
                taut_syntax::BinOp::And => "&&",
                taut_syntax::BinOp::Or => "||",
                taut_syntax::BinOp::BitAnd => "&",
                taut_syntax::BinOp::BitOr => "|",
                taut_syntax::BinOp::BitXor => "^",
                taut_syntax::BinOp::Shl => "<<",
                taut_syntax::BinOp::Shr => ">>",
                taut_syntax::BinOp::Implies => "==>",
                taut_syntax::BinOp::Concat => "++",
            };
            format!("{} {} {}", expr_brief(left), op_s, expr_brief(right))
        }
        ExprKind::Field { target, field } => format!("{}.{}", expr_brief(target), field),
        ExprKind::Call { callee, args } => {
            let a: Vec<String> = args.iter().map(|x| expr_brief(&x.value)).collect();
            format!("{}({})", expr_brief(callee), a.join(", "))
        }
        _ => "...".into(),
    }
}

pub(super) fn builtin_hover(word: &str) -> Option<String> {
    let desc = match word {
        "Int" | "Int64" => "`Int` (`Int64`): 64-bit signed integer (`i64`, 8 bytes).",
        "Int8" => "`Int8`: 8-bit signed integer (`i8`, 1 byte, `-128..=127`).",
        "Int16" => "`Int16`: 16-bit signed integer (`i16`, 2 bytes).",
        "Int32" => "`Int32`: 32-bit signed integer (`i32`, 4 bytes).",
        "UInt8" | "Byte" => "`UInt8` (`Byte`): 8-bit unsigned integer (`u8`, 1 byte, `0..=255`).",
        "UInt16" => "`UInt16`: 16-bit unsigned integer (`u16`, 2 bytes).",
        "UInt32" => "`UInt32`: 32-bit unsigned integer (`u32`, 4 bytes).",
        "UInt64" | "USize" => "`UInt64` / `USize`: 64-bit unsigned integer (`u64`, 8 bytes).",
        "Float" | "Float64" => "`Float` (`Float64`): IEEE-754 64-bit floating-point (`f64`).",
        "Float32" => "`Float32`: IEEE-754 32-bit floating-point (`f32`).",
        "Float32x4" => "`Float32x4`: 128-bit SIMD vector (`<4 x float>`, 16-byte aligned, LLVM native vector IR).",
        "Float32x8" => "`Float32x8`: 256-bit SIMD vector (`<8 x float>`, 32-byte aligned, AVX2 / dual-NEON native LLVM vector IR).",
        "Float64x4" => "`Float64x4`: 256-bit SIMD vector (`<4 x double>`, 32-byte aligned, LLVM native vector IR).",
        "Int32x4" => "`Int32x4`: 128-bit SIMD vector (`<4 x i32>`).",
        "UInt8x16" => "`UInt8x16`: 128-bit SIMD vector (`<16 x i8>`).",
        "Text" => "`Text`: UTF-8 immutable value-semantic string with Perceus RC & COW.",
        "Bytes" => "`Bytes`: Owned byte buffer with Perceus RC & zero-copy `BytesSlice` views.",
        "Channel" => "`Channel[T]`: Bounded lock-safe MPMC OS-thread channel.",
        "Mutex" => "`Mutex[T]`: OS mutex protecting value `T` across threads.",
        "Weak" => "`Weak[T]`: Non-owning Perceus weak reference for breaking reference cycles (`weak_new`, `w.upgrade() -> Option[T]`, `w.is_alive() -> Bool`).",
        "Drop" => "`interface Drop { fn drop(inout self) }`: Deterministic RAII destructor invoked automatically by Perceus RC when reference count drops to zero.",
        "Add" => "`interface Add { pure fn add(self, other Self) Self }`: Operator overloading interface for `+`.",
        "Sub" => "`interface Sub { pure fn sub(self, other Self) Self }`: Operator overloading interface for `-`.",
        "Mul" => "`interface Mul { pure fn mul(self, other Self) Self }`: Operator overloading interface for `*`.",
        "Div" => "`interface Div { pure fn div(self, other Self) Self }`: Operator overloading interface for `/`.",
        "MatMul" => "`interface MatMul { pure fn matmul(self, other Self) Self }`: Operator overloading interface for matrix multiplication `@`.",
        "Neg" => "`interface Neg { pure fn neg(self) Self }`: Operator overloading interface for unary `-`.",
        "Index" => "`interface Index { type Key; type Output; pure fn index(self, key Self.Key) Self.Output }`: Operator overloading interface for `x[k]`.",
        "panic" => "`panic(msg Text)`: Aborts execution cleanly with a zero-allocation Taut stack backtrace (exit code 101 in AOT, clean RC unwind in JIT).",
        "weak_new" => "`weak_new(val T) Weak[T]`: Creates a non-owning weak reference to an RC-managed value `val`.",
        "weak_upgrade" => "`weak_upgrade(w Weak[T]) Option[T]`: Upgrades a weak reference to `Some(val)` if still alive, or `None` if already dropped.",
        "weak_is_alive" => "`weak_is_alive(w Weak[T]) Bool`: Returns `true` if the target referenced by `w` is still alive.",
        "c_fn_ptr" => "`c_fn_ptr(fn_name) Ptr[CVoid]`: Synthesizes a C ABI callback trampoline for a concrete synchronous top-level Taut function (e.g. for `qsort` or C FFI callbacks).",
        "TimeZone" => "`TimeZone` (`std/time/time.taut`): UTC, Fixed offset, Local OS offset, and IANA time zones with US/EU DST rules (`ZonedDateTime`).",
        "gzip_compress" => "`gzip_compress(data Bytes) Bytes` (`std/encoding/compress.taut`): Pure-Taut RFC 1952 GZIP / RFC 1951 Deflate compressor.",
        "gzip_decompress" => "`gzip_decompress(data Bytes) Result[Bytes, Text]` (`std/encoding/compress.taut`): Pure-Taut RFC 1952 GZIP / RFC 1951 Stored+Fixed+Dynamic Huffman decompressor.",
        "Store" => "`Store[T]`: Generational arena with ABA-safe `Handle[T]`.",
        "comptime" => "`comptime`: Compile-time evaluation (`comptime { ... }`, `comptime fn`, `comptime if`, `comptime for`).",
        "size_of" => "`size_of[T]() USize`: Compile-time byte size of type `T`.",
        "align_of" => "`align_of[T]() USize`: Compile-time byte alignment of type `T`.",
        "offset_of" => "`offset_of(T, \"field\") USize`: Compile-time byte offset of field in `@ffi.repr(C)`/`@ffi.packed` record.",
        "refine_cast" => "`refine_cast[T](x)`: Subtype-dependent refinement cast — returns `T` (zero-cost) when `S <: T` is proved, `Result[T, Text]` when `S ∩ T ≠ ∅`, or compile error `E0416` when disjoint.",
        "is_subtype" => "`is_subtype[S, T]() Bool`: Compile-time predicate (in `comptime if`) testing whether refinement type `S` statically implies `T`.",
        "ghost" => "`@ghost` / `ghost { ... }`: Statically verified proof fields, functions, and blocks erased completely before codegen (zero runtime overhead).",
        "lemma" => "`@verify.lemma pure fn name(...) requires ... ensures ... { ... }`: Zero-overhead proof lemma whose `ensures` facts are injected into callers.",
        "old" => "`old(expr)`: Refers to the pre-state value of an `inout` parameter or field inside `ensures` postconditions.",
        "decreases" => "`decreases expr`: Loop termination variant proved `>= 0` and strictly decreasing on every `while` iteration (`E0433`).",
        "quote" => "`quote expr { ... }` / `quote items { ... }`: Hygienic AST fragment quoting for declarative macros (ADR-0004).",
        "unquote" => "`unquote(x)`: Splices a macro argument AST into a hygienic `quote` fragment while preserving caller lexical bindings.",
        "implements" => "`implements[T, I]() Bool`: Compile-time predicate testing whether type `T` implements interface `I`.",
        "has_attr" => "`has_attr(info, \"name\") Bool`: Compile-time reflection helper checking whether a `TypeInfo` or `FieldInfo` carries attribute `@name` (ADR-0005).",
        "derive_impl" => "`@derive_impl(Trait)`: Registers a `comptime fn(info TypeInfo) Text` generator invoked by `@derive(Trait)` (ADR-0005).",
        "verify.strict_match" | "strict_match" => "`@verify.strict_match`: Enforces explicit pattern coverage without top-level wildcard `_` fallback (`E0302`, ADR-0004).",
        "evolve.migration" | "migration" => "`@evolve.migration(entity = \"T\", from = \"v1\", to = \"v2\", down = fn_name)`: Registers pure-function schema evolution verified by `taut evolve check`.",
        _ => return None,
    };
    Some(desc.to_string())
}

