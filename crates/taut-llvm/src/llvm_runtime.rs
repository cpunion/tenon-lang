//! Modular AOT C Runtime Sections (Systems Core, POSIX Sync/Threads, POSIX TCP Net),
//! Atomic Inline LLVM IR Helpers (only emitted when threading is used!), and C99 Header Emitter.

use std::collections::BTreeMap;
use taut_syntax::*;

pub(crate) const TAUT_AOT_SYSTEMS_CORE_C: &str = include_str!("../runtime/c/taut_systems_core.c");

pub(crate) const TAUT_AOT_SYNC_C: &str = include_str!("../runtime/c/taut_sync.c");

pub(crate) const TAUT_AOT_NET_C: &str = include_str!("../runtime/c/taut_net.c");

/// Biased Non-Atomic + Atomic Perceus RC inline LLVM IR helpers — ONLY emitted when the program uses threads/atomics!
/// Thread-local objects (`owner_tid == taut_tls_owner_tid`) execute 0 atomic instructions (~0.5ns vs ~5ns)!
pub(crate) const TAUT_ATOMIC_RC_IR_HELPERS: &str = include_str!("../runtime/ir/atomic_rc_helpers.ll");

/// Emit a clean C99 header (`.h`) for all `@ffi.repr(C)`/`@ffi.packed`/`@ffi.align` records,
/// `union`s, `bitfield`s, and `@ffi.export` functions in `program`.
pub fn emit_c_header(program: &Program) -> String {
    let mut aliases: BTreeMap<String, TypeExpr> = BTreeMap::new();
    let mut bitfield_backing: BTreeMap<String, ScalarKind> = BTreeMap::new();
    for item in &program.items {
        match item {
            Item::TypeAlias(ta) => {
                aliases.insert(ta.name.clone(), ta.base.clone());
            }
            Item::Bitfield(bf) => {
                if let TypeExpr::Named { name, .. } = &bf.backing_ty {
                    if let Some(sk) = ScalarKind::from_name(name) {
                        bitfield_backing.insert(bf.name.clone(), sk);
                    }
                }
            }
            _ => {}
        }
    }

    let mut out = String::new();
    out.push_str("/* Auto-generated C99 FFI header by Taut compiler */\n");
    out.push_str("#pragma once\n");
    out.push_str("#include <stdbool.h>\n");
    out.push_str("#include <stddef.h>\n");
    out.push_str("#include <stdint.h>\n\n");
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    // 1. Bitfields
    for item in &program.items {
        if let Item::Bitfield(bf) = item {
            let cty = c_type_str(&bf.backing_ty, &aliases, &bitfield_backing, None);
            out.push_str(&format!("typedef {} {};\n", cty, bf.name));
        }
    }

    // 2. `@ffi.repr(C)` / `@ffi.packed` / `@ffi.align` records & `union`s
    for item in &program.items {
        match item {
            Item::Record(r) if r.type_params.is_empty() && is_c_layout_attrs(&r.attrs) => {
                let mut attrs_c = String::new();
                if has_packed_attr(&r.attrs) {
                    attrs_c.push_str(" __attribute__((packed))");
                }
                if let Some(al) = explicit_align_attr(&r.attrs) {
                    attrs_c.push_str(&format!(" __attribute__((aligned({})))", al));
                }
                out.push_str(&format!("typedef struct{} {} {{\n", attrs_c, r.name));
                for f in &r.fields {
                    if f.is_ghost {
                        continue;
                    }
                    out.push_str(&format!(
                        "    {};\n",
                        c_field_decl(&f.name, &f.ty, &aliases, &bitfield_backing)
                    ));
                }
                out.push_str(&format!("}} {};\n\n", r.name));
            }
            Item::Union(u) => {
                let mut attrs_c = String::new();
                if let Some(al) = explicit_align_attr(&u.attrs) {
                    attrs_c.push_str(&format!(" __attribute__((aligned({})))", al));
                }
                out.push_str(&format!("typedef union{} {} {{\n", attrs_c, u.name));
                for f in &u.fields {
                    out.push_str(&format!(
                        "    {};\n",
                        c_field_decl(&f.name, &f.ty, &aliases, &bitfield_backing)
                    ));
                }
                out.push_str(&format!("}} {};\n\n", u.name));
            }
            _ => {}
        }
    }

    // 3. `@ffi.export` functions
    for item in &program.items {
        if let Item::Fn(f) = item {
            if let Some(cname) = extract_export_name(&f.attrs, &f.name) {
                let ret_c = match &f.ret_ty {
                    Some(rt) => c_type_str(rt, &aliases, &bitfield_backing, None),
                    None => "void".into(),
                };
                let params_c: Vec<String> = if f.params.is_empty() {
                    vec!["void".into()]
                } else {
                    f.params
                        .iter()
                        .map(|p| c_field_decl(&p.name, &p.ty, &aliases, &bitfield_backing))
                        .collect()
                };
                out.push_str(&format!(
                    "extern {} {}({});\n",
                    ret_c,
                    cname,
                    params_c.join(", ")
                ));
            }
        }
    }

    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n");
    out
}

fn resolve_c_alias(ty: &TypeExpr, aliases: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    if let TypeExpr::Named { name, .. } = ty {
        if let Some(b) = aliases.get(name) {
            return resolve_c_alias(b, aliases);
        }
    }
    ty.clone()
}

fn c_field_decl(
    name: &str,
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    bitfields: &BTreeMap<String, ScalarKind>,
) -> String {
    let resolved = resolve_c_alias(ty, aliases);
    if let TypeExpr::Array { elem, len, .. } = resolved {
        let et = c_type_str(&elem, aliases, bitfields, None);
        return format!("{} {}[{}]", et, name, len);
    }
    format!("{} {}", c_type_str(&resolved, aliases, bitfields, None), name)
}

fn c_type_str(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, TypeExpr>,
    bitfields: &BTreeMap<String, ScalarKind>,
    _unused: Option<()>,
) -> String {
    let resolved = resolve_c_alias(ty, aliases);
    match resolved {
        TypeExpr::Named { name, args, .. } => {
            if bitfields.contains_key(&name) {
                return name;
            }
            match name.as_str() {
                "Int8" | "CChar" => "int8_t".into(),
                "Int16" => "int16_t".into(),
                "Int32" | "CInt" => "int32_t".into(),
                "Int64" | "Int" | "ISize" => "int64_t".into(),
                "UInt8" | "Byte" => "uint8_t".into(),
                "UInt16" => "uint16_t".into(),
                "UInt32" | "CUInt" => "uint32_t".into(),
                "UInt64" | "USize" | "CSize" => "uint64_t".into(),
                "Float32" => "float".into(),
                "Float64" | "Float" => "double".into(),
                "Bool" => "bool".into(),
                "CVoid" => "void".into(),
                "CStr" => "const char*".into(),
                "Ptr" => {
                    let inner = args
                        .first()
                        .map(|a| c_type_str(a, aliases, bitfields, None))
                        .unwrap_or_else(|| "void".into());
                    format!("const {}*", inner)
                }
                "MutPtr" => {
                    let inner = args
                        .first()
                        .map(|a| c_type_str(a, aliases, bitfields, None))
                        .unwrap_or_else(|| "void".into());
                    format!("{}*", inner)
                }
                other => other.to_string(),
            }
        }
        TypeExpr::Array { elem, .. } => {
            format!("{}*", c_type_str(&elem, aliases, bitfields, None))
        }
        _ => "int64_t".into(),
    }
}
