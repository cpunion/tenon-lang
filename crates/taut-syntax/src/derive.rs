//! Thin `@derive(...)` compatibility shim (ADR-0005).
//!
//! All standard derive implementations (`Eq`, `Hash`, `Display`, `ToJson`, `FromJson`,
//! `JsonSchema`, `SqlDdl`) now live in pure-Taut stdlib modules (`std/core/ops.taut`,
//! `std/encoding/json.taut`, `std/db/ddl.taut`) as `@derive_impl(Trait)` compile-time
//! metaprogramming generators.
//!
//! This module retains zero hardcoded Rust AST builders: it only supplies a minimal
//! pure-Taut `@derive_impl(Eq, Hash)` fallback for standalone snippet tests that use
//! `@derive(Eq, Hash)` without importing `std/core/ops.taut`.

use crate::ast::*;
use std::collections::BTreeSet;

const CORE_EQ_HASH_FALLBACK_TN: &str = r#"
comptime fn __core_is_prim_eq(bt Text) Bool {
    bt == "Int" || bt == "Int8" || bt == "Int16" || bt == "Int32" || bt == "Int64" ||
        bt == "UInt8" || bt == "UInt16" || bt == "UInt32" || bt == "UInt64" ||
        bt == "ISize" || bt == "USize" || bt == "Byte" ||
        bt == "Float" || bt == "Float32" || bt == "Float64" ||
        bt == "Bool" || bt == "Text"
}

@derive_impl(Eq)
comptime fn __core_derive_eq(info TypeInfo) Text {
    if info.kind != "Record" || len(info.type_params) > 0 {
        return ""
    }
    var expr = ""
    var i = 0
    while i < len(info.fields) {
        let f = info.fields[i]
        if i > 0 {
            expr = expr ++ " && "
        }
        if __core_is_prim_eq(f.base_ty) {
            expr = expr ++ "self." ++ f.name ++ " == other." ++ f.name
        } else {
            expr = expr ++ "self." ++ f.name ++ ".eq(other." ++ f.name ++ ")"
        }
        i += 1
    }
    if len(expr) == 0 {
        expr = "true"
    }
    "impl Eq for " ++ info.name ++ " {\n" ++
        "    pub pure fn eq(self, other " ++ info.name ++ ") Bool {\n" ++
        "        " ++ expr ++ "\n" ++
        "    }\n" ++
        "}\n"
}

@derive_impl(Hash)
comptime fn __core_derive_hash(info TypeInfo) Text {
    if info.kind != "Record" || len(info.type_params) > 0 {
        return ""
    }
    var body = "        var __h = 2166136261\n"
    var i = 0
    while i < len(info.fields) {
        let f = info.fields[i]
        body = body ++ "        __h = (__h ^ self." ++ f.name ++ ".hash()) * 16777619\n"
        i += 1
    }
    body = body ++ "        __h & 9223372036854775807\n"
    "impl Hash for " ++ info.name ++ " {\n" ++
        "    pub pure fn hash(self) NonNegative {\n" ++
        body ++
        "    }\n" ++
        "}\n"
}
"#;

fn extract_derives(attrs: &[Attr]) -> Vec<String> {
    let mut out = Vec::new();
    for a in attrs {
        if a.name == "derive" {
            for arg in &a.args {
                match &arg.value.kind {
                    ExprKind::Ident(name) | ExprKind::Str(name) => out.push(name.clone()),
                    _ => {}
                }
            }
        }
    }
    out
}

/// Expand any remaining unexpanded `@derive(Eq, Hash)` on standalone programs that did not
/// import `std/core/ops.taut`, delegating directly to the pure-Taut `@derive_impl` evaluator.
pub fn expand_derives(program: &mut Program) {
    let mut existing_impls: BTreeSet<(String, String)> = BTreeSet::new();
    for item in &program.items {
        if let Item::Impl(imp) = item {
            if let Some(iface) = &imp.interface {
                let iname = iface.display_name();
                existing_impls.insert((imp.target_ty.display_name(), iname.clone()));
                if let TypeExpr::Named { name, .. } = &imp.target_ty {
                    existing_impls.insert((name.clone(), iname));
                }
            }
        }
    }

    let mut needs_fallback = false;
    for item in &program.items {
        let (name, attrs) = match item {
            Item::Record(r) => (&r.name, &r.attrs),
            Item::Enum(e) => (&e.name, &e.attrs),
            _ => continue,
        };
        for d in extract_derives(attrs) {
            if (d == "Eq" || d == "Hash") && !existing_impls.contains(&(name.clone(), d)) {
                needs_fallback = true;
                break;
            }
        }
        if needs_fallback {
            break;
        }
    }

    if !needs_fallback {
        return;
    }

    if let Ok(fallback) = crate::parser::parse_with_file_id(CORE_EQ_HASH_FALLBACK_TN, 0) {
        let orig_comptime_len = program.comptime_items.len();
        program.items.extend(fallback.items);
        let _ = crate::comptime::expand_comptime_and_macros(program);
        // Strip internal fallback helpers from comptime_items so LSP symbol lists stay clean.
        program.comptime_items.truncate(orig_comptime_len);
    }
}
