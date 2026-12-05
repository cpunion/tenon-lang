//! Single-Source `@gpu.kernel` + `@gpu.struct` + `@gpu.graph` -> Apple Metal (MSL), WebGPU (WGSL),
//! and Browser WebGPU ESM Host Dispatcher (`--emit-msl`, `--emit-wgsl`, `--emit-webgpu`).
//!
//! Zero new keywords: lowers pure Taut `@gpu.struct` records and `@gpu.kernel` functions (including
//! `gpu_shared_f32(N)` threadgroup/workgroup memory and `gpu_barrier()` synchronization) directly
//! into BOTH native Apple Silicon Metal Shading Language (`.metal`) AND portable WebGPU Shading
//! Language (`.wgsl`), with real AST-level producer-consumer kernel fusion for `@gpu.graph`!

mod pointwise_hlo;

use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::*;
use taut_verify::VerifiedMir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderTarget {
    Msl,
    Wgsl,
}

fn map_gpu_scalar(name: &str, target: ShaderTarget) -> &'static str {
    match (name, target) {
        ("Float16", ShaderTarget::Msl) => "half",
        ("Float16", ShaderTarget::Wgsl) => "f16",
        ("BFloat16", ShaderTarget::Msl) => "bfloat",
        // WGSL export rejects BF16 items before serializing any shader.
        ("BFloat16", ShaderTarget::Wgsl) => "bf16",
        ("Float32" | "Float" | "Float64", ShaderTarget::Msl) => "float",
        ("Float32" | "Float" | "Float64", ShaderTarget::Wgsl) => "f32",
        ("Int32" | "Int" | "Int64", ShaderTarget::Msl) => "int",
        ("Int32" | "Int" | "Int64", ShaderTarget::Wgsl) => "i32",
        ("UInt32" | "UInt64" | "USize", ShaderTarget::Msl) => "uint",
        ("UInt32" | "UInt64" | "USize", ShaderTarget::Wgsl) => "u32",
        ("UInt8" | "Bytes", ShaderTarget::Msl) => "uchar",
        ("UInt8" | "Bytes", ShaderTarget::Wgsl) => "u32",
        ("Int8", ShaderTarget::Msl) => "char",
        ("Int8", ShaderTarget::Wgsl) => "i32",
        ("UInt16", ShaderTarget::Msl) => "ushort",
        ("UInt16", ShaderTarget::Wgsl) => "u32",
        ("Int16", ShaderTarget::Msl) => "short",
        ("Int16", ShaderTarget::Wgsl) => "i32",
        ("Bool", _) => "bool",
        _ => match target {
            ShaderTarget::Msl => "float",
            ShaderTarget::Wgsl => "f32",
        },
    }
}

fn map_type_name(ty: &TypeExpr, target: ShaderTarget) -> String {
    match ty {
        TypeExpr::Named { name, args, .. } => {
            if name == "List" && args.len() == 1 {
                return map_type_name(&args[0], target);
            }
            if name == "SimdVec" && args.len() == 2 {
                let elem = map_type_name(&args[0], target);
                let lanes = args[1].display_name();
                return match target {
                    ShaderTarget::Msl => format!("{}{}", elem, lanes),
                    ShaderTarget::Wgsl => format!("vec{}<{}>", lanes, elem),
                };
            }
            if matches!(
                name.as_str(),
                "Float16" | "BFloat16" | "Float32" | "Float" | "Float64" | "Int32" | "Int" | "Int64" | "UInt32" | "UInt64" | "USize" | "UInt8" | "Int8" | "UInt16" | "Int16" | "Bytes" | "Bool"
            ) {
                map_gpu_scalar(name, target).to_string()
            } else {
                name.clone()
            }
        }
        TypeExpr::Array { elem, len, .. } => {
            let et = map_type_name(elem, target);
            match target {
                ShaderTarget::Msl => format!("{}[{}]", et, len),
                ShaderTarget::Wgsl => format!("array<{}, {}>", et, len),
            }
        }
        _ => map_gpu_scalar("Float32", target).to_string(),
    }
}

fn is_buffer_param(ty: &TypeExpr) -> bool {
    matches!(ty, TypeExpr::Named { name, .. } if name == "List" || name == "Bytes")
}

/// Returns `(byte_width, is_signed)` for packed sub-32-bit storage buffers on WGSL
/// (which packs `UInt8`/`Int8`/`UInt16`/`Int16` inside `array<u32>`).
fn subword_buf_info(ty: &TypeExpr) -> Option<(u8, bool)> {
    match ty {
        TypeExpr::Named { name, args, .. } => {
            if name == "Bytes" {
                return Some((1, false));
            }
            if name == "List" && args.len() == 1 {
                if let TypeExpr::Named { name: elem, .. } = &args[0] {
                    return match elem.as_str() {
                        "UInt8" => Some((1, false)),
                        "Int8" => Some((1, true)),
                        "UInt16" => Some((2, false)),
                        "Int16" => Some((2, true)),
                        _ => None,
                    };
                }
            }
            None
        }
        _ => None,
    }
}

/// Scans a block (recursively) for `let/var name = gpu_shared_f32(N)` / `gpu_shared_f16(N)`
/// declarations (used for WGSL module-level `var<workgroup>`). Returns `(name, len, is_f16)`.
fn collect_shared_arrays(blk: &Block, out: &mut Vec<(String, i64, bool)>) {
    fn collect_in_expr(e: &Expr, out: &mut Vec<(String, i64, bool)>) {
        match &e.kind {
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                collect_shared_arrays(b, out);
            }
            ExprKind::If { cond, then_block, else_branch } => {
                collect_in_expr(cond, out);
                collect_shared_arrays(then_block, out);
                if let Some(eb) = else_branch {
                    collect_in_expr(eb, out);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                collect_in_expr(scrutinee, out);
                for a in arms {
                    if let Some(g) = &a.guard {
                        collect_in_expr(g, out);
                    }
                    collect_in_expr(&a.body, out);
                }
            }
            ExprKind::Binary { left, right, .. } => {
                collect_in_expr(left, out);
                collect_in_expr(right, out);
            }
            ExprKind::Unary { expr, .. }
            | ExprKind::Cast { expr, .. }
            | ExprKind::Field { target: expr, .. } => collect_in_expr(expr, out),
            ExprKind::Index { target, index } => {
                collect_in_expr(target, out);
                collect_in_expr(index, out);
            }
            ExprKind::Call { callee, args } => {
                collect_in_expr(callee, out);
                for a in args {
                    collect_in_expr(&a.value, out);
                }
            }
            _ => {}
        }
    }
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { name, value, .. } => {
                if let ExprKind::Call { callee, args } = &value.kind {
                    if let ExprKind::Ident(s) = &callee.kind {
                        if (s == "gpu_shared_f32" || s == "gpu_shared_f16") && args.len() == 1 {
                            if let ExprKind::Int(sz) = &args[0].value.kind {
                                out.push((name.clone(), (*sz).max(1), s == "gpu_shared_f16"));
                                continue;
                            }
                        }
                    }
                }
                collect_in_expr(value, out);
            }
            Stmt::Assign { target, value, .. } => {
                collect_in_expr(target, out);
                collect_in_expr(value, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_in_expr(cond, out);
                collect_shared_arrays(body, out);
            }
            Stmt::For { iter, body, .. } => {
                collect_in_expr(iter, out);
                collect_shared_arrays(body, out);
            }
            Stmt::Expr { expr, .. } => collect_in_expr(expr, out),
            Stmt::Return { value: Some(v), .. } => collect_in_expr(v, out),
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_in_expr(tail, out);
    }
}

fn block_uses_builtin(blk: &Block, names: &[&str]) -> bool {
    fn expr_uses(e: &Expr, names: &[&str]) -> bool {
        match &e.kind {
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(s) = &callee.kind {
                    if names.contains(&s.as_str()) {
                        return true;
                    }
                }
                expr_uses(callee, names) || args.iter().any(|a| expr_uses(&a.value, names))
            }
            ExprKind::Binary { left, right, .. } => expr_uses(left, names) || expr_uses(right, names),
            ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } | ExprKind::Field { target: expr, .. } => {
                expr_uses(expr, names)
            }
            ExprKind::Index { target, index } => expr_uses(target, names) || expr_uses(index, names),
            ExprKind::Range { start, end } => expr_uses(start, names) || expr_uses(end, names),
            ExprKind::If { cond, then_block, else_branch } => {
                expr_uses(cond, names)
                    || block_uses_builtin(then_block, names)
                    || else_branch.as_deref().is_some_and(|eb| expr_uses(eb, names))
            }
            ExprKind::Match { scrutinee, arms } => {
                expr_uses(scrutinee, names)
                    || arms.iter().any(|a| {
                        a.guard.as_ref().is_some_and(|g| expr_uses(g, names))
                            || expr_uses(&a.body, names)
                    })
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                block_uses_builtin(b, names)
            }
            _ => false,
        }
    }
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Expr { expr: value, .. } => {
                if expr_uses(value, names) {
                    return true;
                }
            }
            Stmt::Assign { target, value, .. } => {
                if expr_uses(target, names) || expr_uses(value, names) {
                    return true;
                }
            }
            Stmt::While { cond, body, .. } => {
                if expr_uses(cond, names) || block_uses_builtin(body, names) {
                    return true;
                }
            }
            Stmt::For { iter, body, .. } => {
                if expr_uses(iter, names) || block_uses_builtin(body, names) {
                    return true;
                }
            }
            Stmt::Return { value: Some(v), .. } => {
                if expr_uses(v, names) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(|e| expr_uses(e, names))
}

/// Returns `true` if lowering `expr` requires emitting statements (e.g., block statements,
/// statement-bearing `if`, `match`, or any subexpression containing one).
fn expr_has_stmts(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
            !b.stmts.is_empty() || b.tail.as_deref().is_some_and(expr_has_stmts)
        }
        ExprKind::If { cond, then_block, else_branch } => {
            expr_has_stmts(cond)
                || !then_block.stmts.is_empty()
                || then_block.tail.as_deref().is_some_and(expr_has_stmts)
                || match else_branch.as_deref() {
                    None => true,
                    Some(eb) => match &eb.kind {
                        ExprKind::Block(b) => {
                            !b.stmts.is_empty() || b.tail.as_deref().is_some_and(expr_has_stmts)
                        }
                        _ => expr_has_stmts(eb),
                    },
                }
        }
        ExprKind::Match { .. } => true,
        ExprKind::Binary { left, right, .. } => expr_has_stmts(left) || expr_has_stmts(right),
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_has_stmts(inner),
        ExprKind::Index { target, index } => expr_has_stmts(target) || expr_has_stmts(index),
        ExprKind::Call { callee, args } => {
            expr_has_stmts(callee) || args.iter().any(|a| expr_has_stmts(&a.value))
        }
        _ => false,
    }
}

fn is_pure_literal_expr(expr: &Expr) -> bool {
    matches!(expr.kind, ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_))
}

fn is_gpu_barrier_call(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Call { callee, .. } if matches!(&callee.kind, ExprKind::Ident(s) if s == "gpu_barrier")
    )
}

fn zero_init_for_msl_type(cty: &str) -> Option<&'static str> {
    match cty {
        "int" => Some("0"),
        "uint" => Some("0u"),
        "float" => Some("0.0f"),
        "half" => Some("((half)(0.0f))"),
        "bfloat" => Some("((bfloat)(0.0f))"),
        "bool" => Some("false"),
        _ => None,
    }
}

fn collect_gpu_struct_field_types(
    program: &Program,
    target: ShaderTarget,
) -> BTreeMap<(String, String), String> {
    let mut fields = BTreeMap::new();
    for item in &program.items {
        if let Item::Record(r) = item {
            if taut_syntax::has_gpu_struct(&r.attrs) {
                for f in &r.fields {
                    fields.insert((r.name.clone(), f.name.clone()), map_type_name(&f.ty, target));
                }
            }
        }
    }
    fields
}

/// Snapshots of scalar leaves, taken in source order before any match guard runs.
enum MatchValue {
    Scalar { name: String, ty: String },
    Tuple(Vec<MatchValue>),
}

impl MatchValue {
    fn pattern(&self, pat: &Pattern, conditions: &mut Vec<String>, bindings: &mut Vec<(String, String, String)>) {
        match (self, pat) {
            (_, Pattern::Wildcard(_)) => {}
            (Self::Scalar { name, ty }, Pattern::Ident(binding, _)) => {
                bindings.push((binding.clone(), ty.clone(), name.clone()));
            }
            (Self::Scalar { name, .. }, Pattern::Int(n, _)) => conditions.push(format!("({name} == {n})")),
            (Self::Scalar { name, .. }, Pattern::Bool(b, _)) => conditions.push(format!("({name} == {b})")),
            (Self::Tuple(values), Pattern::Tuple(patterns, _)) if values.len() == patterns.len() => {
                for (value, pattern) in values.iter().zip(patterns) {
                    value.pattern(pattern, conditions, bindings);
                }
            }
            _ => unreachable!("unsupported shader patterns are rejected by E0844"),
        }
    }
}

/// Stateful shader statement/expression lowering context shared across MSL, WGSL, CUDA, GLSL,
/// and AST-fused kernels. Preserves full lexical scoping, block/if/match statements, shadowing,
/// short-circuit `&&`/`||`, and left-to-right evaluation order.
struct ShaderEmitCtx<'a> {
    target: ShaderTarget,
    subst_idents: &'a BTreeMap<String, String>,
    subst_buf_reads: &'a BTreeMap<String, String>,
    struct_fields: &'a BTreeMap<(String, String), String>,
    subword_bufs: BTreeMap<String, (u8, bool)>,
    var_types: BTreeMap<String, String>,
    rename_env: BTreeMap<String, String>,
    visible_names: BTreeSet<String>,
    next_tmp: usize,
    next_shadow: usize,
}

impl<'a> ShaderEmitCtx<'a> {
    fn new(
        target: ShaderTarget,
        subst_idents: &'a BTreeMap<String, String>,
        subst_buf_reads: &'a BTreeMap<String, String>,
        struct_fields: &'a BTreeMap<(String, String), String>,
        params: &[ParamDecl],
    ) -> Self {
        let mut var_types = BTreeMap::new();
        let mut subword_bufs = BTreeMap::new();
        let mut visible_names = BTreeSet::new();
        for p in params {
            var_types.insert(p.name.clone(), map_type_name(&p.ty, target));
            if let Some(sw) = subword_buf_info(&p.ty) {
                subword_bufs.insert(p.name.clone(), sw);
            }
            visible_names.insert(p.name.clone());
        }
        visible_names.extend(subst_idents.keys().cloned());
        visible_names.extend(subst_idents.values().cloned());
        Self {
            target,
            subst_idents,
            subst_buf_reads,
            struct_fields,
            subword_bufs,
            var_types,
            rename_env: BTreeMap::new(),
            visible_names,
            next_tmp: 0,
            next_shadow: 0,
        }
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        loop {
            let candidate = format!("tn_{}_{}", prefix, self.next_tmp);
            self.next_tmp += 1;
            if self.visible_names.insert(candidate.clone()) {
                return candidate;
            }
        }
    }

    fn is_wgsl_reserved(name: &str) -> bool {
    matches!(
        name,
        "NULL" | "Self" | "abstract" | "active" | "alignas" | "alignof" | "as" | "asm"
            | "asm_fragment" | "async" | "attribute" | "auto" | "await" | "become"
            | "binding_array" | "cast" | "catch" | "class" | "co_await" | "co_return"
            | "co_yield" | "coherent" | "column_major" | "common" | "compile"
            | "compile_fragment" | "concept" | "const_cast" | "consteval" | "constexpr"
            | "constinit" | "crate" | "debugger" | "decltype" | "delete" | "demote"
            | "demote_to_helper" | "do" | "dynamic_cast" | "enum" | "explicit" | "export"
            | "extends" | "extern" | "external" | "fallthrough" | "filter" | "final"
            | "finally" | "friend" | "from" | "fxgroup" | "get" | "goto" | "groupshared"
            | "highp" | "impl" | "implements" | "import" | "inline" | "instanceof"
            | "interface" | "layout" | "lowp" | "macro" | "macro_rules" | "match"
            | "mediump" | "meta" | "mod" | "module" | "move" | "mut" | "mutable"
            | "namespace" | "new" | "nil" | "noexcept" | "noinline" | "nointerpolation"
            | "noperspective" | "null" | "nullptr" | "of" | "operator" | "package"
            | "packoffset" | "partition" | "pass" | "patch" | "pixelfragment" | "precise"
            | "precision" | "premerge" | "priv" | "protected" | "pub" | "public"
            | "readonly" | "ref" | "regardless" | "register" | "reinterpret_cast"
            | "require" | "resource" | "restrict" | "self" | "set" | "shared" | "sizeof"
            | "smooth" | "snorm" | "static" | "static_assert" | "static_cast" | "std"
            | "subroutine" | "super" | "target" | "template" | "this" | "thread_local"
            | "throw" | "trait" | "try" | "type" | "typedef" | "typeid" | "typename"
            | "typeof" | "union" | "unless" | "unorm" | "unsafe" | "unsized" | "use"
            | "using" | "varying" | "virtual" | "volatile" | "wgsl" | "where" | "with"
            | "writeonly" | "yield"
    )
}

    fn is_msl_reserved(name: &str) -> bool {
        matches!(
            name,
            "half" | "device" | "thread" | "threadgroup" | "constant" | "kernel"
                | "uchar" | "ushort" | "uint" | "ulong" | "bfloat" | "sampler"
        )
    }

    fn bind_local(&mut self, name: &str, cty: String) -> String {
        let must_mangle = self.visible_names.contains(name)
            || (self.target == ShaderTarget::Wgsl && Self::is_wgsl_reserved(name))
            || (self.target == ShaderTarget::Msl && Self::is_msl_reserved(name));
        let emit_name = if must_mangle {
            self.next_shadow += 1;
            let mut candidate = format!("{}__s{}", name, self.next_shadow);
            while self.visible_names.contains(&candidate) {
                self.next_shadow += 1;
                candidate = format!("{}__s{}", name, self.next_shadow);
            }
            candidate
        } else {
            name.to_string()
        };
        self.visible_names.insert(name.to_string());
        self.visible_names.insert(emit_name.clone());
        self.rename_env.insert(name.to_string(), emit_name.clone());
        self.var_types.insert(name.to_string(), cty);
        emit_name
    }

    fn resolve_ident(&self, name: &str) -> String {
        if let Some(renamed) = self.rename_env.get(name) {
            renamed.clone()
        } else if let Some(sub) = self.subst_idents.get(name) {
            sub.clone()
        } else {
            name.to_string()
        }
    }

    fn emit_temp_decl(&self, indent: usize, cty: &str, tmp: &str, out: &mut String) {
        let pad = " ".repeat(indent);
        match self.target {
            ShaderTarget::Msl => {
                if let Some(z) = zero_init_for_msl_type(cty) {
                    out.push_str(&format!("{}{} {} = {};\n", pad, cty, tmp, z));
                } else {
                    out.push_str(&format!("{}{} {};\n", pad, cty, tmp));
                }
            }
            ShaderTarget::Wgsl => {
                out.push_str(&format!("{}var {}: {};\n", pad, tmp, cty));
            }
        }
    }

    fn emit_snapshot_const(&mut self, indent: usize, prefix: &str, cty: &str, val: &str, out: &mut String) -> String {
        let pad = " ".repeat(indent);
        let tmp = self.fresh_tmp(prefix);
        match self.target {
            ShaderTarget::Msl => out.push_str(&format!("{}const {} {} = {};\n", pad, cty, tmp, val)),
            ShaderTarget::Wgsl => out.push_str(&format!("{}let {} = {};\n", pad, tmp, val)),
        }
        tmp
    }

    fn emit_discard(&self, indent: usize, expr_s: &str, out: &mut String) {
        let pad = " ".repeat(indent);
        match self.target {
            ShaderTarget::Msl => out.push_str(&format!("{}(void)({});\n", pad, expr_s)),
            ShaderTarget::Wgsl => out.push_str(&format!("{}_ = {};\n", pad, expr_s)),
        }
    }

    fn infer_expr_type_with_env(&self, expr: &Expr, env: &BTreeMap<String, String>) -> String {
        match &expr.kind {
            ExprKind::Float(_) => map_gpu_scalar("Float32", self.target).into(),
            ExprKind::Int(_) => map_gpu_scalar("Int32", self.target).into(),
            ExprKind::Cast { ty, .. } => map_type_name(ty, self.target),
            ExprKind::Bool(_) => "bool".into(),
            ExprKind::Ident(s) => env
                .get(s)
                .cloned()
                .unwrap_or_else(|| map_gpu_scalar("Int32", self.target).into()),
            ExprKind::Unary { op, expr: inner } => {
                if *op == UnOp::Not {
                    "bool".into()
                } else {
                    self.infer_expr_type_with_env(inner, env)
                }
            }
            ExprKind::Binary { op, left, right } => {
                if matches!(
                    op,
                    BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::And
                        | BinOp::Or
                ) {
                    "bool".into()
                } else {
                    let lt = self.infer_expr_type_with_env(left, env);
                    let rt = self.infer_expr_type_with_env(right, env);
                    if lt == "float" || lt == "f32" || rt == "float" || rt == "f32" {
                        map_gpu_scalar("Float32", self.target).into()
                    } else if lt == "half" || lt == "f16" || rt == "half" || rt == "f16" {
                        map_gpu_scalar("Float16", self.target).into()
                    } else if lt == "uint" || lt == "u32" || rt == "uint" || rt == "u32" {
                        map_gpu_scalar("UInt32", self.target).into()
                    } else {
                        lt
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(f) = &callee.kind {
                    if matches!(f.as_str(), "max" | "min" | "abs" | "clamp") {
                        if let Some(first) = args.first() {
                            return self.infer_expr_type_with_env(&first.value, env);
                        }
                    }
                    if matches!(
                        f.as_str(),
                        "gpu_exp"
                            | "gpu_sqrt"
                            | "gpu_rsqrt"
                            | "gpu_cos"
                            | "gpu_sin"
                            | "gpu_pow"
                            | "gpu_tanh"
                            | "gpu_simd_sum"
                            | "gpu_simd_max"
                            | "gpu_u16_bits_to_f32"
                            | "gpu_u8_to_i8_f32"
                            | "gpu_fma"
                            | "sqrt"
                    ) {
                        return map_gpu_scalar("Float32", self.target).into();
                    }
                    if f.as_str() == "gpu_u16_bits_to_f16" {
                        return map_gpu_scalar("Float16", self.target).into();
                    }
                }
                map_gpu_scalar("Int32", self.target).into()
            }
            ExprKind::Index { target, .. } => {
                if let ExprKind::Ident(bname) = &target.kind {
                    if let Some(elem_ty) = env.get(bname) {
                        return elem_ty.clone();
                    }
                }
                map_gpu_scalar("Float32", self.target).into()
            }
            ExprKind::Field { target, field } => {
                let rec_ty = self.infer_expr_type_with_env(target, env);
                if let Some(fty) = self.struct_fields.get(&(rec_ty, field.clone())) {
                    return fty.clone();
                }
                map_gpu_scalar("UInt32", self.target).into()
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                let mut child = env.clone();
                for s in &b.stmts {
                    if let Stmt::Let { name, ty, value, .. } = s {
                        let cty = ty
                            .as_ref()
                            .map(|t| map_type_name(t, self.target))
                            .unwrap_or_else(|| self.infer_expr_type_with_env(value, &child));
                        child.insert(name.clone(), cty);
                    }
                }
                if let Some(tail) = &b.tail {
                    self.infer_expr_type_with_env(tail, &child)
                } else {
                    map_gpu_scalar("Int32", self.target).into()
                }
            }
            ExprKind::If { then_block, else_branch, .. } => {
                if let Some(tail) = &then_block.tail {
                    let mut child = env.clone();
                    for s in &then_block.stmts {
                        if let Stmt::Let { name, ty, value, .. } = s {
                            let cty = ty
                                .as_ref()
                                .map(|t| map_type_name(t, self.target))
                                .unwrap_or_else(|| self.infer_expr_type_with_env(value, &child));
                            child.insert(name.clone(), cty);
                        }
                    }
                    self.infer_expr_type_with_env(tail, &child)
                } else if let Some(eb) = else_branch {
                    self.infer_expr_type_with_env(eb, env)
                } else {
                    map_gpu_scalar("Int32", self.target).into()
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                if let Some(arm) = arms.first() {
                    let mut arm_env = env.clone();
                    for p in &arm.patterns {
                        self.infer_pattern_bindings(p, scrutinee, env, &mut arm_env);
                    }
                    self.infer_expr_type_with_env(&arm.body, &arm_env)
                } else {
                    map_gpu_scalar("Int32", self.target).into()
                }
            }
            _ => map_gpu_scalar("Int32", self.target).into(),
        }
    }

    fn infer_expr_type(&self, expr: &Expr) -> String {
        self.infer_expr_type_with_env(expr, &self.var_types)
    }

    fn snapshot_match_value(&mut self, expr: &Expr, indent: usize, out: &mut String) -> MatchValue {
        if let ExprKind::Tuple(elements) = &expr.kind {
            return MatchValue::Tuple(elements.iter().map(|e| self.snapshot_match_value(e, indent, out)).collect());
        }
        let ty = self.infer_expr_type(expr);
        let value = self.emit_expr(expr, indent, Some(&ty), out);
        let name = self.emit_snapshot_const(indent, "match", &ty, &value, out);
        MatchValue::Scalar { name, ty }
    }

    fn infer_pattern_bindings(&self, pat: &Pattern, value: &Expr, outer: &BTreeMap<String, String>, arm: &mut BTreeMap<String, String>) {
        match (pat, &value.kind) {
            (Pattern::Ident(name, _), _) => {
                arm.insert(name.clone(), self.infer_expr_type_with_env(value, outer));
            }
            (Pattern::Tuple(ps, _), ExprKind::Tuple(xs)) => {
                for (p, x) in ps.iter().zip(xs) {
                    self.infer_pattern_bindings(p, x, outer, arm);
                }
            }
            _ => {}
        }
    }

    fn emit_expr(
        &mut self,
        expr: &Expr,
        indent: usize,
        expected_cty: Option<&str>,
        out: &mut String,
    ) -> String {
        let pad = " ".repeat(indent);
        match &expr.kind {
            ExprKind::Int(n) => format!("{}", n),
            ExprKind::Float(f) => {
                let s = format!("{}", f);
                let with_dot = if s.contains('.') || s.contains('e') {
                    s
                } else {
                    format!("{}.0", s)
                };
                match self.target {
                    ShaderTarget::Msl => format!("{}f", with_dot),
                    ShaderTarget::Wgsl => with_dot,
                }
            }
            ExprKind::Bool(b) => {
                if *b {
                    "true".into()
                } else {
                    "false".into()
                }
            }
            ExprKind::Ident(s) => self.resolve_ident(s),
            ExprKind::Field { target: t, field } => {
                let ts = self.emit_expr(t, indent, None, out);
                format!("{}.{}", ts, field)
            }
            ExprKind::Index { target: t, index } => {
                if let ExprKind::Ident(bname) = &t.kind {
                    if !self.rename_env.contains_key(bname) {
                        if let Some(rep) = self.subst_buf_reads.get(bname) {
                            // Still evaluate index side effects if index has statements!
                            if expr_has_stmts(index) {
                                let is = self.emit_expr(index, indent, None, out);
                                self.emit_discard(indent, &is, out);
                            }
                            return rep.clone();
                        }
                    }
                }
                let ts = self.emit_expr(t, indent, None, out);
                let is = self.emit_expr(index, indent, None, out);
                if self.target == ShaderTarget::Wgsl {
                    if let ExprKind::Ident(name) = &t.kind {
                        if let Some(&(bytes, signed)) = self.subword_bufs.get(name) {
                            return match (bytes, signed) {
                                (1, false) => format!(
                                    "(({ts}[u32({is}) >> 2u] >> ((u32({is}) & 3u) * 8u)) & 0xffu)"
                                ),
                                (1, true) => format!(
                                    "((i32({ts}[u32({is}) >> 2u] >> ((u32({is}) & 3u) * 8u)) << 24) >> 24)"
                                ),
                                (2, false) => format!(
                                    "(({ts}[u32({is}) >> 1u] >> ((u32({is}) & 1u) * 16u)) & 0xffffu)"
                                ),
                                (2, true) => format!(
                                    "((i32({ts}[u32({is}) >> 1u] >> ((u32({is}) & 1u) * 16u)) << 16) >> 16)"
                                ),
                                _ => format!("{}[{}]", ts, is),
                            };
                        }
                    }
                }
                format!("{}[{}]", ts, is)
            }
            ExprKind::Cast { expr: inner, ty } => {
                let ct = map_type_name(ty, self.target);
                // Fold `(gpu_u8_to_i8_f32(x) as Float16)` -> direct `((half)(char)(x))` on MSL (single instruction).
                if self.target == ShaderTarget::Msl && ct == "half" {
                    if let ExprKind::Call { callee, args } = &inner.kind {
                        if matches!(&callee.kind, ExprKind::Ident(s) if s == "gpu_u8_to_i8_f32")
                            && args.len() == 1
                        {
                            let a0 = self.emit_expr(&args[0].value, indent, None, out);
                            return format!("((half)(char)({}))", a0);
                        }
                    }
                }
                let ins = self.emit_expr(inner, indent, None, out);
                match self.target {
                    ShaderTarget::Msl => format!("(({})({}))", ct, ins),
                    ShaderTarget::Wgsl => format!("{}({})", ct, ins),
                }
            }
            ExprKind::Unary { op, expr: inner } => {
                let sym = match op {
                    UnOp::Neg => "-",
                    UnOp::Not => "!",
                    UnOp::BitNot => "~",
                };
                let ins = self.emit_expr(inner, indent, expected_cty, out);
                format!("({}{})", sym, ins)
            }
            ExprKind::Binary { op, left, right } => {
                if matches!(op, BinOp::And | BinOp::Or) && expr_has_stmts(right) {
                    let ls = self.emit_expr(left, indent, Some("bool"), out);
                    let tmp = self.fresh_tmp("sc");
                    let init_val = if *op == BinOp::And { "false" } else { "true" };
                    match self.target {
                        ShaderTarget::Msl => {
                            out.push_str(&format!("{}bool {} = {};\n", pad, tmp, init_val));
                        }
                        ShaderTarget::Wgsl => {
                            out.push_str(&format!("{}var {}: bool = {};\n", pad, tmp, init_val));
                        }
                    }
                    let cond_s = if *op == BinOp::And {
                        ls
                    } else {
                        format!("!({})", ls)
                    };
                    out.push_str(&format!("{}if ({}) {{\n", pad, cond_s));
                    let rs = self.emit_expr(right, indent + 4, Some("bool"), out);
                    out.push_str(&format!("{}    {} = {};\n", pad, tmp, rs));
                    out.push_str(&format!("{}}}\n", pad));
                    return tmp;
                }
                let mut ls = self.emit_expr(left, indent, None, out);
                if expr_has_stmts(right) && !is_pure_literal_expr(left) {
                    let lty = self.infer_expr_type(left);
                    ls = self.emit_snapshot_const(indent, "lhs", &lty, &ls, out);
                }
                let rs = self.emit_expr(right, indent, None, out);
                let sym = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                    BinOp::Mod => "%",
                    BinOp::Eq => "==",
                    BinOp::Ne => "!=",
                    BinOp::Lt => "<",
                    BinOp::Le => "<=",
                    BinOp::Gt => ">",
                    BinOp::Ge => ">=",
                    BinOp::And => "&&",
                    BinOp::Or => "||",
                    BinOp::BitAnd => "&",
                    BinOp::BitOr => "|",
                    BinOp::BitXor => "^",
                    BinOp::Shl => "<<",
                    BinOp::Shr => ">>",
                    _ => "+",
                };
                format!("({} {} {})", ls, sym, rs)
            }
            ExprKind::If { cond, then_block, else_branch } => {
                if !expr_has_stmts(expr) {
                    let c = self.emit_expr(cond, indent, Some("bool"), out);
                    let t = then_block
                        .tail
                        .as_deref()
                        .map(|e| self.emit_expr(e, indent, expected_cty, out))
                        .unwrap_or_else(|| "0".into());
                    let e = else_branch
                        .as_deref()
                        .map(|eb| match &eb.kind {
                            ExprKind::Block(b) => b
                                .tail
                                .as_deref()
                                .map(|x| self.emit_expr(x, indent, expected_cty, out))
                                .unwrap_or_else(|| "0".into()),
                            _ => self.emit_expr(eb, indent, expected_cty, out),
                        })
                        .unwrap_or_else(|| "0".into());
                    return match self.target {
                        ShaderTarget::Msl => format!("(({}) ? ({}) : ({}))", c, t, e),
                        ShaderTarget::Wgsl => format!("select({}, {}, {})", e, t, c),
                    };
                }
                let c = self.emit_expr(cond, indent, Some("bool"), out);
                let cty = expected_cty
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| self.infer_expr_type(expr));
                let tmp = self.fresh_tmp("if");
                self.emit_temp_decl(indent, &cty, &tmp, out);
                out.push_str(&format!("{}if ({}) {{\n", pad, c));
                self.emit_block_value_into(then_block, indent + 4, &cty, &tmp, out);
                if let Some(eb) = else_branch {
                    out.push_str(&format!("{}}} else {{\n", pad));
                    self.emit_expr_value_into(eb, indent + 4, &cty, &tmp, out);
                }
                out.push_str(&format!("{}}}\n", pad));
                tmp
            }
            ExprKind::Match { scrutinee, arms } => {
                let cty = expected_cty
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| self.infer_expr_type(expr));
                let tmp = self.fresh_tmp("mres");
                self.emit_temp_decl(indent, &cty, &tmp, out);
                self.emit_match_body(scrutinee, arms, indent, Some((&cty, &tmp)), out);
                tmp
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                if b.stmts.is_empty() {
                    if let Some(tail) = &b.tail {
                        return self.emit_expr(tail, indent, expected_cty, out);
                    }
                    return "0".into();
                }
                if b.tail.is_none() {
                    out.push_str(&format!("{}{{\n", pad));
                    self.emit_block_scoped(b, indent + 4, out);
                    out.push_str(&format!("{}}}\n", pad));
                    return "0".into();
                }
                let cty = expected_cty
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| self.infer_expr_type(expr));
                let tmp = self.fresh_tmp("blk");
                self.emit_temp_decl(indent, &cty, &tmp, out);
                out.push_str(&format!("{}{{\n", pad));
                self.emit_block_value_into(b, indent + 4, &cty, &tmp, out);
                out.push_str(&format!("{}}}\n", pad));
                tmp
            }
            ExprKind::Call { callee, args } => {
                let mut has_later_stmts = vec![false; args.len()];
                let mut seen_stmt = false;
                for i in (0..args.len()).rev() {
                    has_later_stmts[i] = seen_stmt;
                    if expr_has_stmts(&args[i].value) {
                        seen_stmt = true;
                    }
                }
                let eval_args = |ctx: &mut Self, out: &mut String| -> Vec<String> {
                    let mut av = Vec::with_capacity(args.len());
                    for (i, a) in args.iter().enumerate() {
                        let mut s = ctx.emit_expr(&a.value, indent, None, out);
                        if has_later_stmts[i] && !is_pure_literal_expr(&a.value) {
                            let aty = ctx.infer_expr_type(&a.value);
                            s = ctx.emit_snapshot_const(indent, "arg", &aty, &s, out);
                        }
                        av.push(s);
                    }
                    av
                };
                if let ExprKind::Ident(fname) = &callee.kind {
                    let cast_i = if self.target == ShaderTarget::Msl {
                        "(int)("
                    } else {
                        "i32("
                    };
                    match fname.as_str() {
                        "gpu_global_id_x" => return format!("{}gid.x)", cast_i),
                        "gpu_global_id_y" => return format!("{}gid.y)", cast_i),
                        "gpu_global_id_z" => return format!("{}gid.z)", cast_i),
                        "gpu_local_id_x" => return format!("{}lid.x)", cast_i),
                        "gpu_local_id_y" => return format!("{}lid.y)", cast_i),
                        "gpu_local_id_z" => return format!("{}lid.z)", cast_i),
                        "gpu_group_id_x" => {
                            return format!(
                                "{}{}.x)",
                                cast_i,
                                if self.target == ShaderTarget::Msl { "tgid" } else { "wgid" }
                            );
                        }
                        "gpu_group_id_y" => {
                            return format!(
                                "{}{}.y)",
                                cast_i,
                                if self.target == ShaderTarget::Msl { "tgid" } else { "wgid" }
                            );
                        }
                        "gpu_group_id_z" => {
                            return format!(
                                "{}{}.z)",
                                cast_i,
                                if self.target == ShaderTarget::Msl { "tgid" } else { "wgid" }
                            );
                        }
                        "gpu_lane_id" => {
                            return if self.target == ShaderTarget::Msl {
                                "(int)(lane_id)".into()
                            } else {
                                "i32(sg_lane_id)".into()
                            };
                        }
                        "gpu_simdgroup_id" => {
                            return if self.target == ShaderTarget::Msl {
                                "(int)(sg_id)".into()
                            } else {
                                "i32(sg_id)".into()
                            };
                        }
                        "gpu_simd_sum" => {
                            let av = eval_args(self, out);
                            return if self.target == ShaderTarget::Msl {
                                format!("simd_sum({})", av.join(", "))
                            } else {
                                format!("subgroupAdd({})", av.join(", "))
                            };
                        }
                        "gpu_simd_max" => {
                            let av = eval_args(self, out);
                            return if self.target == ShaderTarget::Msl {
                                format!("simd_max({})", av.join(", "))
                            } else {
                                format!("subgroupMax({})", av.join(", "))
                            };
                        }
                        "gpu_u16_bits_to_f32" => {
                            let av = eval_args(self, out);
                            let a0 = av.first().cloned().unwrap_or_else(|| "0".into());
                            return if self.target == ShaderTarget::Msl {
                                format!("((float)as_type<half>((ushort)({})))", a0)
                            } else {
                                format!("unpack2x16float(u32({})).x", a0)
                            };
                        }
                        "gpu_u16_bits_to_f16" => {
                            let av = eval_args(self, out);
                            let a0 = av.first().cloned().unwrap_or_else(|| "0".into());
                            return if self.target == ShaderTarget::Msl {
                                format!("as_type<half>((ushort)({}))", a0)
                            } else {
                                format!("f16(unpack2x16float(u32({})).x)", a0)
                            };
                        }
                        "gpu_u8_to_i8_f32" => {
                            let av = eval_args(self, out);
                            let a0 = av.first().cloned().unwrap_or_else(|| "0".into());
                            return if self.target == ShaderTarget::Msl {
                                format!("((float)(char)({}))", a0)
                            } else {
                                format!("f32((i32({}) << 24) >> 24)", a0)
                            };
                        }
                        "gpu_fma" => {
                            let av = eval_args(self, out);
                            return format!("fma({})", av.join(", "));
                        }
                        "gpu_mma_zero" => {
                            let av = eval_args(self, out);
                            let slot = av.first().cloned().unwrap_or_else(|| "0".into());
                            return if self.target == ShaderTarget::Msl {
                                format!("_tn_mma_c[{}] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f)", slot)
                            } else {
                                "0".into()
                            };
                        }
                        "gpu_mma_load_a" => {
                            let av = eval_args(self, out);
                            if av.len() == 5 && self.target == ShaderTarget::Msl {
                                return format!(
                                    "simdgroup_load(_tn_mma_a[{}], &({}[{}]), (ulong)({}), ulong2(0, 0), ({} != 0))",
                                    av[0], av[1], av[2], av[3], av[4]
                                );
                            }
                            return "0".into();
                        }
                        "gpu_mma_load_b" => {
                            let av = eval_args(self, out);
                            if av.len() == 5 && self.target == ShaderTarget::Msl {
                                return format!(
                                    "simdgroup_load(_tn_mma_b[{}], &({}[{}]), (ulong)({}), ulong2(0, 0), ({} != 0))",
                                    av[0], av[1], av[2], av[3], av[4]
                                );
                            }
                            return "0".into();
                        }
                        "gpu_mma_load_c" => {
                            let av = eval_args(self, out);
                            if av.len() == 4 && self.target == ShaderTarget::Msl {
                                return format!(
                                    "simdgroup_load(_tn_mma_c[{}], &({}[{}]), (ulong)({}))",
                                    av[0], av[1], av[2], av[3]
                                );
                            }
                            return "0".into();
                        }
                        "gpu_mma_mad" => {
                            let av = eval_args(self, out);
                            if av.len() == 3 && self.target == ShaderTarget::Msl {
                                return format!(
                                    "simdgroup_multiply_accumulate(_tn_mma_c[{}], _tn_mma_a[{}], _tn_mma_b[{}], _tn_mma_c[{}])",
                                    av[0], av[1], av[2], av[0]
                                );
                            }
                            return "0".into();
                        }
                        "gpu_mma_store_sh" => {
                            let av = eval_args(self, out);
                            if av.len() == 4 && self.target == ShaderTarget::Msl {
                                return format!(
                                    "simdgroup_store(_tn_mma_c[{}], &({}[{}]), (ulong)({}))",
                                    av[0], av[1], av[2], av[3]
                                );
                            }
                            return "0".into();
                        }
                        "gpu_barrier" => {
                            return match self.target {
                                ShaderTarget::Msl => {
                                    "threadgroup_barrier(mem_flags::mem_threadgroup)".into()
                                }
                                ShaderTarget::Wgsl => "workgroupBarrier()".into(),
                            };
                        }
                        "gpu_simd_barrier" => {
                            return match self.target {
                                ShaderTarget::Msl => {
                                    "simdgroup_barrier(mem_flags::mem_threadgroup)".into()
                                }
                                ShaderTarget::Wgsl => "workgroupBarrier()".into(),
                            };
                        }
                        "max" | "min" | "abs" | "sqrt" | "clamp" => {
                            let av = eval_args(self, out);
                            return format!("{}({})", fname, av.join(", "));
                        }
                        "gpu_exp" | "gpu_sqrt" | "gpu_rsqrt" | "gpu_cos" | "gpu_sin"
                        | "gpu_pow" | "gpu_tanh" => {
                            let av = eval_args(self, out);
                            let fn_out = match (fname.as_str(), self.target) {
                                ("gpu_exp", _) => "exp",
                                ("gpu_sqrt", _) => "sqrt",
                                ("gpu_rsqrt", ShaderTarget::Msl) => "rsqrt",
                                ("gpu_rsqrt", ShaderTarget::Wgsl) => "inverseSqrt",
                                ("gpu_cos", _) => "cos",
                                ("gpu_sin", _) => "sin",
                                ("gpu_pow", _) => "pow",
                                ("gpu_tanh", _) => "tanh",
                                _ => "exp",
                            };
                            return format!("{}({})", fn_out, av.join(", "));
                        }
                        _ => {}
                    }
                }
                let callee_s = self.emit_expr(callee, indent, None, out);
                let av = eval_args(self, out);
                format!("{}({})", callee_s, av.join(", "))
            }
            _ => "0".into(),
        }
    }

    fn emit_block_value_into(
        &mut self,
        blk: &Block,
        indent: usize,
        cty: &str,
        dst: &str,
        out: &mut String,
    ) {
        let saved_types = self.var_types.clone();
        let saved_rename = self.rename_env.clone();
        let saved_visible = self.visible_names.clone();
        for stmt in &blk.stmts {
            self.emit_stmt(stmt, indent, out);
        }
        if let Some(tail) = &blk.tail {
            if is_gpu_barrier_call(tail) {
                self.emit_expr_stmt(tail, indent, out);
            } else {
                let tv = self.emit_expr(tail, indent, Some(cty), out);
                let pad = " ".repeat(indent);
                out.push_str(&format!("{}{} = {};\n", pad, dst, tv));
            }
        }
        self.var_types = saved_types;
        self.rename_env = saved_rename;
        self.visible_names = saved_visible;
    }

    fn emit_expr_value_into(
        &mut self,
        expr: &Expr,
        indent: usize,
        cty: &str,
        dst: &str,
        out: &mut String,
    ) {
        match &expr.kind {
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                self.emit_block_value_into(b, indent, cty, dst, out);
            }
            ExprKind::If { cond, then_block, else_branch } if expr_has_stmts(expr) => {
                let pad = " ".repeat(indent);
                let c = self.emit_expr(cond, indent, Some("bool"), out);
                out.push_str(&format!("{}if ({}) {{\n", pad, c));
                self.emit_block_value_into(then_block, indent + 4, cty, dst, out);
                if let Some(eb) = else_branch {
                    out.push_str(&format!("{}}} else {{\n", pad));
                    self.emit_expr_value_into(eb, indent + 4, cty, dst, out);
                }
                out.push_str(&format!("{}}}\n", pad));
            }
            _ => {
                let ev = self.emit_expr(expr, indent, Some(cty), out);
                let pad = " ".repeat(indent);
                out.push_str(&format!("{}{} = {};\n", pad, dst, ev));
            }
        }
    }

    fn emit_match_body(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        indent: usize,
        result_dst: Option<(&str, &str)>,
        out: &mut String,
    ) {
        if arms.is_empty() {
            return;
        }
        let pad = " ".repeat(indent);
        let value = self.snapshot_match_value(scrutinee, indent, out);
        let matched = self.fresh_tmp("matched");
        self.emit_temp_decl(indent, "bool", &matched, out);
        for arm in arms {
            let mut alternatives = Vec::new();
            let mut bindings = Vec::new();
            for pattern in &arm.patterns {
                let mut conditions = Vec::new();
                value.pattern(pattern, &mut conditions, &mut bindings);
                if conditions.is_empty() {
                    alternatives.clear();
                    break;
                }
                alternatives.push(conditions.join(" && "));
            }
            let test = if alternatives.is_empty() {
                format!("!{matched}")
            } else {
                format!("!{matched} && ({})", alternatives.join(" || "))
            };
            out.push_str(&format!("{pad}if ({test}) {{\n"));
            let saved_types = self.var_types.clone();
            let saved_rename = self.rename_env.clone();
            let saved_visible = self.visible_names.clone();
            for (binding, ty, value) in bindings {
                let name = self.bind_local(&binding, ty.clone());
                match self.target {
                    ShaderTarget::Msl => out.push_str(&format!("{pad}    const {ty} {name} = {value};\n")),
                    ShaderTarget::Wgsl => out.push_str(&format!("{pad}    let {name} = {value};\n")),
                }
            }
            let mut body_indent = indent + 4;
            if let Some(guard) = &arm.guard {
                let guard = self.emit_expr(guard, body_indent, Some("bool"), out);
                out.push_str(&format!("{pad}    if ({guard}) {{\n"));
                body_indent += 4;
            }
            let body_pad = " ".repeat(body_indent);
            out.push_str(&format!("{body_pad}{matched} = true;\n"));
            if let Some((cty, dst)) = result_dst {
                self.emit_expr_value_into(&arm.body, body_indent, cty, dst, out);
            } else {
                self.emit_expr_stmt(&arm.body, body_indent, out);
            }
            if arm.guard.is_some() {
                out.push_str(&format!("{pad}    }}\n"));
            }
            self.var_types = saved_types;
            self.rename_env = saved_rename;
            self.visible_names = saved_visible;
            out.push_str(&format!("{pad}}}\n"));
        }
    }

    fn emit_if_stmt(
        &mut self,
        cond: &Expr,
        then_block: &Block,
        else_branch: Option<&Expr>,
        indent: usize,
        out: &mut String,
    ) {
        let pad = " ".repeat(indent);
        let c = self.emit_expr(cond, indent, Some("bool"), out);
        out.push_str(&format!("{}if ({}) {{\n", pad, c));
        self.emit_block_scoped(then_block, indent + 4, out);
        self.emit_else_tail(else_branch, indent, out);
    }

    fn emit_else_tail(&mut self, else_branch: Option<&Expr>, indent: usize, out: &mut String) {
        let pad = " ".repeat(indent);
        if let Some(eb) = else_branch {
            match &eb.kind {
                ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                    out.push_str(&format!("{}}} else {{\n", pad));
                    self.emit_block_scoped(b, indent + 4, out);
                    out.push_str(&format!("{}}}\n", pad));
                }
                ExprKind::If {
                    cond: ec,
                    then_block: et,
                    else_branch: ee,
                } if !expr_has_stmts(ec) => {
                    let c = self.emit_expr(ec, indent, Some("bool"), out);
                    out.push_str(&format!("{}}} else if ({}) {{\n", pad, c));
                    self.emit_block_scoped(et, indent + 4, out);
                    self.emit_else_tail(ee.as_deref(), indent, out);
                }
                _ => {
                    out.push_str(&format!("{}}} else {{\n", pad));
                    self.emit_expr_stmt(eb, indent + 4, out);
                    out.push_str(&format!("{}}}\n", pad));
                }
            }
        } else {
            out.push_str(&format!("{}}}\n", pad));
        }
    }

    fn emit_expr_stmt(&mut self, expr: &Expr, indent: usize, out: &mut String) {
        let pad = " ".repeat(indent);
        match &expr.kind {
            ExprKind::If { cond, then_block, else_branch } => {
                self.emit_if_stmt(cond, then_block, else_branch.as_deref(), indent, out);
            }
            ExprKind::Match { scrutinee, arms } => {
                self.emit_match_body(scrutinee, arms, indent, None, out);
            }
            ExprKind::Block(b) | ExprKind::Unsafe(b) | ExprKind::Comptime(b) => {
                out.push_str(&format!("{}{{\n", pad));
                self.emit_block_scoped(b, indent + 4, out);
                out.push_str(&format!("{}}}\n", pad));
            }
            _ if is_gpu_barrier_call(expr) => match self.target {
                ShaderTarget::Msl => {
                    out.push_str(&format!("{}threadgroup_barrier(mem_flags::mem_threadgroup);\n", pad));
                }
                ShaderTarget::Wgsl => {
                    out.push_str(&format!("{}workgroupBarrier();\n", pad));
                }
            },
            _ => {
                let s = self.emit_expr(expr, indent, None, out);
                let is_value_builtin = matches!(
                    &expr.kind,
                    ExprKind::Call { callee, .. } if matches!(
                        &callee.kind,
                        ExprKind::Ident(f) if matches!(
                            f.as_str(),
                            "gpu_global_id_x"
                                | "gpu_global_id_y"
                                | "gpu_global_id_z"
                                | "gpu_local_id_x"
                                | "gpu_local_id_y"
                                | "gpu_local_id_z"
                                | "gpu_group_id_x"
                                | "gpu_group_id_y"
                                | "gpu_group_id_z"
                                | "gpu_lane_id"
                                | "gpu_simdgroup_id"
                                | "gpu_simd_sum"
                                | "gpu_simd_max"
                                | "gpu_u16_bits_to_f32"
                                | "gpu_u16_bits_to_f16"
                                | "gpu_u8_to_i8_f32"
                                | "gpu_fma"
                                | "gpu_exp"
                                | "gpu_sqrt"
                                | "gpu_rsqrt"
                                | "gpu_cos"
                                | "gpu_sin"
                                | "gpu_pow"
                                | "gpu_tanh"
                                | "max"
                                | "min"
                                | "abs"
                                | "sqrt"
                                | "clamp"
                        )
                    )
                );
                if matches!(&expr.kind, ExprKind::Call { .. }) && !is_value_builtin && s != "0" {
                    out.push_str(&format!("{}{};\n", pad, s));
                } else {
                    self.emit_discard(indent, &s, out);
                }
            }
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt, indent: usize, out: &mut String) {
        let pad = " ".repeat(indent);
        match stmt {
            Stmt::Let { name, ty, value, is_mut, .. } => {
                // `let tile = gpu_shared_f32(N)` / `gpu_shared_f16(N)` -> MSL `threadgroup float/half tile[N];`
                if let ExprKind::Call { callee, args } = &value.kind {
                    if let ExprKind::Ident(s) = &callee.kind {
                        if (s == "gpu_shared_f32" || s == "gpu_shared_f16") && args.len() == 1 {
                            if let ExprKind::Int(sz) = &args[0].value.kind {
                                let elem_t = if s == "gpu_shared_f16" {
                                    map_gpu_scalar("Float16", self.target)
                                } else {
                                    map_gpu_scalar("Float32", self.target)
                                };
                                self.var_types.insert(name.clone(), elem_t.to_string());
                                self.visible_names.insert(name.clone());
                                if self.target == ShaderTarget::Msl {
                                    out.push_str(&format!(
                                        "{}threadgroup {} {}[{}];\n",
                                        pad,
                                        elem_t,
                                        name,
                                        (*sz).max(1)
                                    ));
                                }
                                return;
                            }
                        }
                    }
                    if matches!(&callee.kind, ExprKind::Ident(s) if s == "gpu_barrier") {
                        match self.target {
                            ShaderTarget::Msl => out.push_str(&format!(
                                "{}threadgroup_barrier(mem_flags::mem_threadgroup);\n",
                                pad
                            )),
                            ShaderTarget::Wgsl => {
                                out.push_str(&format!("{}workgroupBarrier();\n", pad));
                            }
                        }
                        return;
                    }
                }
                if name == "_" {
                    self.emit_expr_stmt(value, indent, out);
                    return;
                }
                let declared_cty = ty.as_ref().map(|t| map_type_name(t, self.target));
                let rhs = self.emit_expr(value, indent, declared_cty.as_deref(), out);
                let inferred_cty = declared_cty
                    .clone()
                    .unwrap_or_else(|| self.infer_expr_type(value));
                let emit_name = self.bind_local(name, inferred_cty.clone());
                match self.target {
                    ShaderTarget::Msl => {
                        let qual = if *is_mut { "" } else { "const " };
                        out.push_str(&format!(
                            "{}{}{} {} = {};\n",
                            pad, qual, inferred_cty, emit_name, rhs
                        ));
                    }
                    ShaderTarget::Wgsl => {
                        let kw = if *is_mut { "var" } else { "let" };
                        if let Some(ct) = declared_cty {
                            out.push_str(&format!(
                                "{}{} {}: {} = {};\n",
                                pad, kw, emit_name, ct, rhs
                            ));
                        } else {
                            out.push_str(&format!("{}{} {} = {};\n", pad, kw, emit_name, rhs));
                        }
                    }
                }
            }
            Stmt::Assign { target: lhs, op, value, .. } => {
                let op_s = match op {
                    AssignOp::Set => "=",
                    AssignOp::AddSet => "+=",
                    AssignOp::SubSet => "-=",
                    AssignOp::MulSet => "*=",
                    AssignOp::DivSet => "/=",
                    AssignOp::BitAndSet => "&=",
                    AssignOp::BitOrSet => "|=",
                    AssignOp::BitXorSet => "^=",
                    AssignOp::ShlSet => "<<=",
                    AssignOp::ShrSet => ">>=",
                };
                if let ExprKind::Index { target: arr, index } = &lhs.kind {
                    let arr_s = self.emit_expr(arr, indent, None, out);
                    let mut idx_s = self.emit_expr(index, indent, None, out);
                    if expr_has_stmts(value) && !is_pure_literal_expr(index) {
                        let ity = self.infer_expr_type(index);
                        idx_s = self.emit_snapshot_const(indent, "idx", &ity, &idx_s, out);
                    }
                    let elem_ty = self.infer_expr_type(lhs);
                    let val_s = self.emit_expr(value, indent, Some(&elem_ty), out);
                    out.push_str(&format!("{}{}[{}] {} {};\n", pad, arr_s, idx_s, op_s, val_s));
                } else {
                    let lhs_ty = self.infer_expr_type(lhs);
                    let lhs_s = self.emit_expr(lhs, indent, None, out);
                    let val_s = self.emit_expr(value, indent, Some(&lhs_ty), out);
                    out.push_str(&format!("{}{} {} {};\n", pad, lhs_s, op_s, val_s));
                }
            }
            Stmt::While { cond, body, .. } => {
                if !expr_has_stmts(cond) {
                    let c = self.emit_expr(cond, indent, Some("bool"), out);
                    out.push_str(&format!("{}while ({}) {{\n", pad, c));
                    self.emit_block_scoped(body, indent + 4, out);
                    out.push_str(&format!("{}}}\n", pad));
                } else {
                    out.push_str(&format!("{}while (true) {{\n", pad));
                    let c = self.emit_expr(cond, indent + 4, Some("bool"), out);
                    out.push_str(&format!("{}    if (!({})) {{\n{}        break;\n{}    }}\n", pad, c, pad, pad));
                    self.emit_block_scoped(body, indent + 4, out);
                    out.push_str(&format!("{}}}\n", pad));
                }
            }
            Stmt::For { binding, iter, body, .. } => {
                if let (ForBinding::Ident(vname), ExprKind::Range { start, end }) =
                    (binding, &iter.kind)
                {
                    let int_ty = map_gpu_scalar("Int32", self.target).to_string();
                    let s_val = self.emit_expr(start, indent, Some(&int_ty), out);
                    let s_val = if is_pure_literal_expr(start) {
                        s_val
                    } else {
                        self.emit_snapshot_const(indent, "start", &int_ty, &s_val, out)
                    };
                    let e_val = self.emit_expr(end, indent, Some(&int_ty), out);
                    let end_tmp = self.emit_snapshot_const(indent, "end", &int_ty, &e_val, out);
                    let saved_types = self.var_types.clone();
                    let saved_rename = self.rename_env.clone();
                    let saved_visible = self.visible_names.clone();
                    let emit_v = self.bind_local(vname, int_ty.clone());
                    match self.target {
                        ShaderTarget::Msl => {
                            out.push_str(&format!(
                                "{}for ({} {} = {}; {} < {}; {} += 1) {{\n",
                                pad, int_ty, emit_v, s_val, emit_v, end_tmp, emit_v
                            ));
                        }
                        ShaderTarget::Wgsl => {
                            out.push_str(&format!(
                                "{}for (var {}: {} = {}; {} < {}; {} += 1) {{\n",
                                pad, emit_v, int_ty, s_val, emit_v, end_tmp, emit_v
                            ));
                        }
                    }
                    self.emit_block_scoped(body, indent + 4, out);
                    out.push_str(&format!("{}}}\n", pad));
                    self.var_types = saved_types;
                    self.rename_env = saved_rename;
                    self.visible_names = saved_visible;
                }
            }
            Stmt::Expr { expr, .. } => {
                self.emit_expr_stmt(expr, indent, out);
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    let vs = self.emit_expr(v, indent, None, out);
                    out.push_str(&format!("{}return {};\n", pad, vs));
                } else {
                    out.push_str(&format!("{}return;\n", pad));
                }
            }
            Stmt::Break { .. } => out.push_str(&format!("{}break;\n", pad)),
            Stmt::Continue { .. } => out.push_str(&format!("{}continue;\n", pad)),
            _ => {}
        }
    }

    fn emit_block_scoped(&mut self, blk: &Block, indent: usize, out: &mut String) {
        let saved_types = self.var_types.clone();
        let saved_rename = self.rename_env.clone();
        let saved_visible = self.visible_names.clone();
        for stmt in &blk.stmts {
            self.emit_stmt(stmt, indent, out);
        }
        if let Some(tail) = &blk.tail {
            self.emit_expr_stmt(tail, indent, out);
        }
        self.var_types = saved_types;
        self.rename_env = saved_rename;
        self.visible_names = saved_visible;
    }

    fn emit_block_inline(&mut self, blk: &Block, indent: usize, out: &mut String) {
        for stmt in &blk.stmts {
            self.emit_stmt(stmt, indent, out);
        }
        if let Some(tail) = &blk.tail {
            self.emit_expr_stmt(tail, indent, out);
        }
    }
}

/// Extracts the inner elementwise computation statements & stored RHS expression targeting `out_buf`
/// from a `@gpu.kernel("elementwise")` function body (unwrapping its outer `if i < n { ... }` guard).
fn extract_elementwise_stage<'a>(
    blk: &'a Block,
    out_buf: &str,
) -> (Vec<&'a Stmt>, Option<&'a Expr>, Option<String>) {
    let mut idx_var = None;
    let mut inner_blk = blk;
    for s in &blk.stmts {
        if let Stmt::Let { name, value, .. } = s {
            if matches!(&value.kind, ExprKind::Call { callee, .. } if matches!(&callee.kind, ExprKind::Ident(f) if f == "gpu_global_id_x"))
            {
                idx_var = Some(name.clone());
            }
        }
        if let Stmt::Expr { expr, .. } = s {
            if let ExprKind::If { then_block, else_branch: None, .. } = &expr.kind {
                inner_blk = then_block;
            }
        }
    }
    if let Some(tail) = &blk.tail {
        if let ExprKind::If { then_block, else_branch: None, .. } = &tail.kind {
            inner_blk = then_block;
        }
    }
    let mut pre_stmts = Vec::new();
    let mut out_rhs = None;
    for s in &inner_blk.stmts {
        if let Stmt::Assign { target, op: AssignOp::Set, value, .. } = s {
            if let ExprKind::Index { target: arr, .. } = &target.kind {
                if matches!(&arr.kind, ExprKind::Ident(nm) if nm == out_buf) {
                    out_rhs = Some(value);
                    continue;
                }
            }
        }
        pre_stmts.push(s);
    }
    (pre_stmts, out_rhs, idx_var)
}

// Generated buffers and workgroup arrays share the module namespace with entry
// points and structures. A separator alone cannot distinguish all source names.
fn wgsl_global_name(used: &mut BTreeSet<String>, owner: &str, field: &str) -> String {
    let base = format!("{owner}__{field}");
    let base = if base.starts_with("__") { format!("tn{base}") } else { base };
    let mut candidate = base.clone();
    let mut suffix = 0usize;
    while !used.insert(candidate.clone()) {
        suffix += 1;
        candidate = format!("{base}_{suffix}");
    }
    candidate
}

fn fusion_temp_prefix(params: &[(String, TypeExpr, bool)]) -> String {
    let mut prefix = String::from("tn_fused_tmp");
    while params.iter().any(|(name, _, _)| name.starts_with(&prefix)) {
        prefix.push('_');
    }
    prefix
}

/// Emits a REAL AST-fused producer-consumer compute kernel in MSL or WGSL (zero stub comments,
/// zero intermediate VRAM traffic: producer output stays in a GPU register `tn_fused_tmp`).
fn emit_ast_fused_kernel(
    plan_fn: &str,
    fused_name: &str,
    eliminated_buf: &str,
    k1: &FnDecl,
    k2: &FnDecl,
    target: ShaderTarget,
    wgsl_group: usize,
    wgsl_globals: &mut BTreeSet<String>,
    out: &mut String,
) {
    let k1_out = k1
        .params
        .iter()
        .find(|p| p.is_inout && is_buffer_param(&p.ty))
        .map(|p| p.name.clone())
        .unwrap_or_else(|| "out".into());
    let k2_in = k2
        .params
        .iter()
        .find(|p| !p.is_inout && is_buffer_param(&p.ty))
        .map(|p| p.name.clone())
        .unwrap_or_else(|| "x".into());
    let k2_out = k2
        .params
        .iter()
        .find(|p| p.is_inout && is_buffer_param(&p.ty))
        .map(|p| p.name.clone())
        .unwrap_or_else(|| "out".into());

    let k1_read_bufs: Vec<_> = k1
        .params
        .iter()
        .filter(|p| !p.is_inout && is_buffer_param(&p.ty))
        .collect();
    let k2_extra_read_bufs: Vec<_> = k2
        .params
        .iter()
        .filter(|p| !p.is_inout && is_buffer_param(&p.ty) && p.name != k2_in)
        .collect();

    // Build unified fused parameter list: all k1 inputs + extra k2 inputs + k2 output + `total: u32`
    let mut fused_params: Vec<(String, TypeExpr, bool)> = Vec::new();
    let mut k1_subst = BTreeMap::new();
    let mut k2_subst = BTreeMap::new();
    let mut used_names = std::collections::BTreeSet::new();

    for p in &k1_read_bufs {
        let mut nm = p.name.clone();
        while !used_names.insert(nm.clone()) {
            nm = format!("p1_{}", nm);
        }
        k1_subst.insert(p.name.clone(), nm.clone());
        fused_params.push((nm, p.ty.clone(), false));
    }
    for p in &k2_extra_read_bufs {
        let mut nm = p.name.clone();
        while !used_names.insert(nm.clone()) {
            nm = format!("p2_{}", nm);
        }
        k2_subst.insert(p.name.clone(), nm.clone());
        fused_params.push((nm, p.ty.clone(), false));
    }
    let out_nm = if used_names.insert("out".into()) {
        "out".to_string()
    } else {
        "fused_out".to_string()
    };
    k2_subst.insert(k2_out.clone(), out_nm.clone());
    let out_ty = k2
        .params
        .iter()
        .find(|p| p.name == k2_out)
        .map(|p| p.ty.clone())
        .unwrap_or_else(|| TypeExpr::Named {
            name: "List".into(),
            version: None,
            args: vec![TypeExpr::Named {
                name: "Float32".into(),
                version: None,
                args: vec![],
                span: k2.span,
            }],
            span: k2.span,
        });
    fused_params.push((out_nm.clone(), out_ty, true));

    let total_nm = "total".to_string();
    fused_params.push((
        total_nm.clone(),
        TypeExpr::Named {
            name: "UInt32".into(),
            version: None,
            args: vec![],
            span: k2.span,
        },
        false,
    ));

    let (k1_pre, k1_rhs, k1_idx) = extract_elementwise_stage(&k1.body, &k1_out);
    let (k2_pre, k2_rhs, k2_idx) = extract_elementwise_stage(&k2.body, &k2_out);
    if let Some(iv) = k1_idx {
        k1_subst.insert(iv, "idx".into());
    }
    if let Some(iv) = k2_idx {
        k2_subst.insert(iv, "idx".into());
    }

    let fused_tmp = fusion_temp_prefix(&fused_params);
    let mut k2_buf_reads = BTreeMap::new();
    k2_buf_reads.insert(k2_in.clone(), fused_tmp.clone());

    out.push_str(&format!(
        "// Auto-fused (AST inlined) by @gpu.graph `{}`: `{}` + `{}` (eliminates transient VRAM buffer `{}`)\n",
        plan_fn, k1.name, k2.name, eliminated_buf
    ));

    match target {
        ShaderTarget::Msl => {
            out.push_str(&format!("kernel void {}(\n", fused_name));
            let mut pstrs = Vec::new();
            for (idx, (nm, ty, is_io)) in fused_params.iter().enumerate() {
                let bt = map_type_name(ty, target);
                if is_buffer_param(ty) {
                    let qual = if *is_io { "device" } else { "device const" };
                    pstrs.push(format!("    {} {}* {} [[buffer({})]]", qual, bt, nm, idx));
                } else {
                    pstrs.push(format!("    constant {}& {} [[buffer({})]]", bt, nm, idx));
                }
            }
            pstrs.push("    uint3 gid [[thread_position_in_grid]]".into());
            out.push_str(&pstrs.join(",\n"));
            out.push_str("\n) {\n    const int idx = (int)(gid.x);\n    if (idx < (int)(total)) {\n");
            let empty = BTreeMap::new();
            let empty_fields = BTreeMap::new();
            let mut ctx1 = ShaderEmitCtx::new(target, &k1_subst, &empty, &empty_fields, &k1.params);
            ctx1.visible_names.insert("idx".into());
            ctx1.visible_names.insert(fused_tmp.clone());
            for s in k1_pre {
                ctx1.emit_stmt(s, 8, out);
            }
            let prod_expr = k1_rhs
                .map(|e| ctx1.emit_expr(e, 8, Some("float"), out))
                .unwrap_or_else(|| "0.0f".into());
            out.push_str(&format!("        const float {fused_tmp} = {};\n", prod_expr));
            let mut ctx2 = ShaderEmitCtx::new(target, &k2_subst, &k2_buf_reads, &empty_fields, &k2.params);
            ctx2.visible_names.extend(ctx1.visible_names);
            ctx2.next_tmp = ctx1.next_tmp;
            ctx2.next_shadow = ctx1.next_shadow;
            for s in k2_pre {
                ctx2.emit_stmt(s, 8, out);
            }
            let cons_expr = k2_rhs
                .map(|e| ctx2.emit_expr(e, 8, Some("float"), out))
                .unwrap_or_else(|| fused_tmp.clone());
            out.push_str(&format!("        {}[idx] = {};\n    }}\n}}\n\n", out_nm, cons_expr));
        }
        ShaderTarget::Wgsl => {
            let mut wgsl_k1_subst = k1_subst.clone();
            let mut wgsl_k2_subst = k2_subst.clone();
            let mut wgsl_out_nm = out_nm.clone();
            let mut wgsl_total_nm = total_nm.clone();
            for (idx, (nm, ty, is_io)) in fused_params.iter().enumerate() {
                let gnm = wgsl_global_name(wgsl_globals, fused_name, nm);
                let bt = map_type_name(ty, target);
                for v in wgsl_k1_subst.values_mut() {
                    if v == nm {
                        *v = gnm.clone();
                    }
                }
                for v in wgsl_k2_subst.values_mut() {
                    if v == nm {
                        *v = gnm.clone();
                    }
                }
                if nm == &out_nm {
                    wgsl_out_nm = gnm.clone();
                }
                if nm == &total_nm {
                    wgsl_total_nm = gnm.clone();
                }
                if is_buffer_param(ty) {
                    let acc = if *is_io { "read_write" } else { "read" };
                    out.push_str(&format!(
                        "@group({}) @binding({}) var<storage, {}> {}: array<{}>;\n",
                        wgsl_group, idx, acc, gnm, bt
                    ));
                } else {
                    out.push_str(&format!(
                        "@group({}) @binding({}) var<uniform> {}: {};\n",
                        wgsl_group, idx, gnm, bt
                    ));
                }
            }
            out.push_str(&format!(
                "@compute @workgroup_size(64, 1, 1)\nfn {}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let idx = i32(gid.x);\n    if (idx < i32({})) {{\n",
                fused_name, wgsl_total_nm
            ));
            let empty = BTreeMap::new();
            let empty_fields = BTreeMap::new();
            let mut ctx1 = ShaderEmitCtx::new(target, &wgsl_k1_subst, &empty, &empty_fields, &k1.params);
            ctx1.visible_names.insert("idx".into());
            ctx1.visible_names.insert(fused_tmp.clone());
            for s in k1_pre {
                ctx1.emit_stmt(s, 8, out);
            }
            let prod_expr = k1_rhs
                .map(|e| ctx1.emit_expr(e, 8, Some("f32"), out))
                .unwrap_or_else(|| "0.0".into());
            out.push_str(&format!("        let {fused_tmp}: f32 = {};\n", prod_expr));
            let mut ctx2 = ShaderEmitCtx::new(target, &wgsl_k2_subst, &k2_buf_reads, &empty_fields, &k2.params);
            ctx2.visible_names.extend(ctx1.visible_names);
            ctx2.next_tmp = ctx1.next_tmp;
            ctx2.next_shadow = ctx1.next_shadow;
            for s in k2_pre {
                ctx2.emit_stmt(s, 8, out);
            }
            let cons_expr = k2_rhs
                .map(|e| ctx2.emit_expr(e, 8, Some("f32"), out))
                .unwrap_or_else(|| fused_tmp.clone());
            out.push_str(&format!("        {}[idx] = {};\n    }}\n}}\n\n", wgsl_out_nm, cons_expr));
        }
    }
}

/// Emits a general N-stage (`k0 -> k1 -> ... -> km`, N >= 3) AST-inlined fused compute kernel
/// in MSL or WGSL, keeping every intermediate value in a GPU register (`tn_fused_tmp_0`, `tn_fused_tmp_1`, ...).
fn emit_ast_fused_chain(
    plan_fn: &str,
    fused_name: &str,
    eliminated_bufs: &[String],
    stages: &[&FnDecl],
    target: ShaderTarget,
    wgsl_group: usize,
    wgsl_globals: &mut BTreeSet<String>,
    out: &mut String,
) {
    let mut fused_params: Vec<(String, TypeExpr, bool)> = Vec::new();
    let mut stage_substs: Vec<BTreeMap<String, String>> = Vec::new();
    let mut stage_in_bufs: Vec<String> = Vec::new();
    let mut stage_out_bufs: Vec<String> = Vec::new();
    let mut used_names = std::collections::BTreeSet::new();

    for (si, k) in stages.iter().enumerate() {
        let mut ksub = BTreeMap::new();
        let k_out = k
            .params
            .iter()
            .find(|p| p.is_inout && is_buffer_param(&p.ty))
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "out".into());
        let k_in = k
            .params
            .iter()
            .find(|p| !p.is_inout && is_buffer_param(&p.ty))
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "x".into());
        for p in &k.params {
            if !is_buffer_param(&p.ty) || p.is_inout {
                continue;
            }
            if si > 0 && p.name == k_in {
                continue;
            }
            let mut nm = p.name.clone();
            while !used_names.insert(nm.clone()) {
                nm = format!("p{}_{}", si, nm);
            }
            ksub.insert(p.name.clone(), nm.clone());
            fused_params.push((nm, p.ty.clone(), false));
        }
        stage_substs.push(ksub);
        stage_in_bufs.push(k_in);
        stage_out_bufs.push(k_out);
    }

    let last = *stages.last().unwrap();
    let last_out_name = stage_out_bufs.last().unwrap();
    let out_nm = if used_names.insert("out".into()) {
        "out".to_string()
    } else {
        "fused_out".to_string()
    };
    let out_ty = last
        .params
        .iter()
        .find(|p| &p.name == last_out_name)
        .map(|p| p.ty.clone())
        .unwrap_or_else(|| TypeExpr::Named {
            name: "List".into(),
            version: None,
            args: vec![TypeExpr::Named { name: "Float32".into(), version: None, args: vec![], span: last.span }],
            span: last.span,
        });
    fused_params.push((out_nm.clone(), out_ty, true));
    let total_nm = "total".to_string();
    fused_params.push((
        total_nm.clone(),
        TypeExpr::Named { name: "UInt32".into(), version: None, args: vec![], span: last.span },
        false,
    ));

    let fused_tmp = fusion_temp_prefix(&fused_params);
    let names_joined: Vec<&str> = stages.iter().map(|s| s.name.as_str()).collect();
    out.push_str(&format!(
        "// Auto-fused {}-stage chain by @gpu.graph `{}`: `{}` (eliminates VRAM buffers: {})\n",
        stages.len(),
        plan_fn,
        names_joined.join(" -> "),
        eliminated_bufs.join(", ")
    ));

    match target {
        ShaderTarget::Msl => {
            out.push_str(&format!("kernel void {}(\n", fused_name));
            let mut pstrs = Vec::new();
            for (idx, (nm, ty, is_io)) in fused_params.iter().enumerate() {
                let bt = map_type_name(ty, target);
                if is_buffer_param(ty) {
                    let qual = if *is_io { "device" } else { "device const" };
                    pstrs.push(format!("    {} {}* {} [[buffer({})]]", qual, bt, nm, idx));
                } else {
                    pstrs.push(format!("    constant {}& {} [[buffer({})]]", bt, nm, idx));
                }
            }
            pstrs.push("    uint3 gid [[thread_position_in_grid]]".into());
            out.push_str(&pstrs.join(",\n"));
            out.push_str("\n) {\n    const int idx = (int)(gid.x);\n    if (idx < (int)(total)) {\n");
            let empty_fields = BTreeMap::new();
            let mut chain_visible: BTreeSet<String> = (0..stages.len() - 1)
                .map(|i| format!("{fused_tmp}_{}", i)).collect();
            chain_visible.insert("idx".into());
            let mut chain_next_tmp = 0usize;
            let mut chain_next_shadow = 0usize;
            for (si, k) in stages.iter().enumerate() {
                let (pre, rhs, iv) = extract_elementwise_stage(&k.body, &stage_out_bufs[si]);
                let mut sub = stage_substs[si].clone();
                if let Some(ivn) = iv {
                    sub.insert(ivn, "idx".into());
                }
                let mut reads = BTreeMap::new();
                if si > 0 {
                    reads.insert(stage_in_bufs[si].clone(), format!("{fused_tmp}_{}", si - 1));
                }
                let mut ctx = ShaderEmitCtx::new(target, &sub, &reads, &empty_fields, &k.params);
                ctx.visible_names.extend(chain_visible.iter().cloned());
                ctx.next_tmp = chain_next_tmp;
                ctx.next_shadow = chain_next_shadow;
                for s in pre {
                    ctx.emit_stmt(s, 8, out);
                }
                let expr_s = rhs
                    .map(|e| ctx.emit_expr(e, 8, Some("float"), out))
                    .unwrap_or_else(|| "0.0f".into());
                chain_visible.extend(ctx.visible_names);
                chain_next_tmp = ctx.next_tmp;
                chain_next_shadow = ctx.next_shadow;
                if si + 1 < stages.len() {
                    let tmp_nm = format!("{fused_tmp}_{}", si);
                    chain_visible.insert(tmp_nm.clone());
                    out.push_str(&format!("        const float {} = {};\n", tmp_nm, expr_s));
                } else {
                    out.push_str(&format!("        {}[idx] = {};\n", out_nm, expr_s));
                }
            }
            out.push_str("    }\n}\n\n");
        }
        ShaderTarget::Wgsl => {
            let mut wgsl_substs = stage_substs.clone();
            let mut wgsl_out_nm = out_nm.clone();
            let mut wgsl_total_nm = total_nm.clone();
            for (idx, (nm, ty, is_io)) in fused_params.iter().enumerate() {
                let gnm = wgsl_global_name(wgsl_globals, fused_name, nm);
                let bt = map_type_name(ty, target);
                for s in &mut wgsl_substs {
                    for v in s.values_mut() {
                        if v == nm {
                            *v = gnm.clone();
                        }
                    }
                }
                if nm == &out_nm {
                    wgsl_out_nm = gnm.clone();
                }
                if nm == &total_nm {
                    wgsl_total_nm = gnm.clone();
                }
                if is_buffer_param(ty) {
                    let acc = if *is_io { "read_write" } else { "read" };
                    out.push_str(&format!(
                        "@group({}) @binding({}) var<storage, {}> {}: array<{}>;\n",
                        wgsl_group, idx, acc, gnm, bt
                    ));
                } else {
                    out.push_str(&format!(
                        "@group({}) @binding({}) var<uniform> {}: {};\n",
                        wgsl_group, idx, gnm, bt
                    ));
                }
            }
            out.push_str(&format!(
                "@compute @workgroup_size(64, 1, 1)\nfn {}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n    let idx = i32(gid.x);\n    if (idx < i32({})) {{\n",
                fused_name, wgsl_total_nm
            ));
            let empty_fields = BTreeMap::new();
            let mut chain_visible: BTreeSet<String> = (0..stages.len() - 1)
                .map(|i| format!("{fused_tmp}_{}", i)).collect();
            chain_visible.insert("idx".into());
            let mut chain_next_tmp = 0usize;
            let mut chain_next_shadow = 0usize;
            for (si, k) in stages.iter().enumerate() {
                let (pre, rhs, iv) = extract_elementwise_stage(&k.body, &stage_out_bufs[si]);
                let mut sub = wgsl_substs[si].clone();
                if let Some(ivn) = iv {
                    sub.insert(ivn, "idx".into());
                }
                let mut reads = BTreeMap::new();
                if si > 0 {
                    reads.insert(stage_in_bufs[si].clone(), format!("{fused_tmp}_{}", si - 1));
                }
                let mut ctx = ShaderEmitCtx::new(target, &sub, &reads, &empty_fields, &k.params);
                ctx.visible_names.extend(chain_visible.iter().cloned());
                ctx.next_tmp = chain_next_tmp;
                ctx.next_shadow = chain_next_shadow;
                for s in pre {
                    ctx.emit_stmt(s, 8, out);
                }
                let expr_s = rhs
                    .map(|e| ctx.emit_expr(e, 8, Some("f32"), out))
                    .unwrap_or_else(|| "0.0".into());
                chain_visible.extend(ctx.visible_names);
                chain_next_tmp = ctx.next_tmp;
                chain_next_shadow = ctx.next_shadow;
                if si + 1 < stages.len() {
                    let tmp_nm = format!("{fused_tmp}_{}", si);
                    chain_visible.insert(tmp_nm.clone());
                    out.push_str(&format!("        let {}: f32 = {};\n", tmp_nm, expr_s));
                } else {
                    out.push_str(&format!("        {}[idx] = {};\n", wgsl_out_nm, expr_s));
                }
            }
            out.push_str("    }\n}\n\n");
        }
    }
}

/// Emits Apple Metal Shading Language (`.metal`) for all `@gpu.struct` records,
/// `@gpu.kernel` compute functions (including `threadgroup` shared memory & barriers),
/// and AST-fused `@gpu.graph` kernels in `program`.
pub fn emit_msl(program: &Program, verified: &VerifiedMir) -> String {
    let msl = emit_shaders(program, verified, ShaderTarget::Msl);
    let wants_mma = msl.contains("_tn_mma_c")
        || program.items.iter().any(|it| match it {
        Item::Fn(f) => f.attrs.iter().any(|a| {
            a.name == "gpu.kernel"
                && a.args.iter().any(|arg| {
                    arg.key.as_deref() == Some("simdgroup_mma")
                        || arg.key.as_deref() == Some("mma")
                        || matches!(&arg.value.kind, ExprKind::Str(s) | ExprKind::Ident(s) if s == "simdgroup_mma" || s == "mma")
                })
        }),
        _ => false,
    });
    let mut msl_out = if wants_mma {
        let mma_helper = "\n#include <metal_simdgroup_matrix>\n// Hardware Apple Silicon SIMD-Group 8x8 FP16 Matrix Multiply-Accumulate Tile\ninline void taut_simdgroup_mma_8x8_f16(\n    device const half* a, int lda,\n    device const half* b, int ldb,\n    device float* c, int ldc\n) {\n    simdgroup_half8x8 ma;\n    simdgroup_half8x8 mb;\n    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n    simdgroup_load(ma, a, (ulong)lda);\n    simdgroup_load(mb, b, (ulong)ldb);\n    simdgroup_multiply_accumulate(mc, ma, mb, mc);\n    simdgroup_store(mc, c, (ulong)ldc);\n}\n\n";
        msl.replacen("using namespace metal;\n\n", &format!("using namespace metal;{}", mma_helper), 1)
    } else {
        msl
    };
    for tg in crate::tensor_graph::compile_tensor_graphs(program) {
        msl_out.push_str(&crate::tensor_graph::emit_tensor_graph_msl(&tg));
    }
    let contracts = bounded_contracts(program, verified);
    if !contracts.is_empty() {
        msl_out.push_str(&format!("\n// @taut.dispatch.v1 {}\n", serde_json::to_string(&contracts).unwrap()));
    }
    msl_out
}

/// Emits NVIDIA CUDA C++ / PTX-ready compute kernels (`.cu`) with native `__half` / `__nv_bfloat16`,
/// warp shuffle reductions (`__shfl_xor_sync`), `__dp4a`, `__shared__` memory, `__syncthreads()`,
/// and Tensor Core `mma.sync.aligned.m16n8k16` / `nvcuda::wmma::mma_sync`!
pub fn emit_cuda(program: &Program, verified: &VerifiedMir) -> String {
    let msl = emit_msl(program, verified);
    let tgraphs = crate::tensor_graph::compile_tensor_graphs(program);
    let mut out = String::new();
    out.push_str("// Auto-generated by Taut Single-Source GPU Compiler (NVIDIA CUDA C++ / PTX / NVRTC)\n");
    if !tgraphs.is_empty() {
        out.push_str("#include <cuda_fp16.h>\n");
    }
    out.push_str("#if !defined(__CUDACC_RTC__)\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <math.h>\n#else\ntypedef unsigned int uint32_t;\ntypedef int int32_t;\ntypedef unsigned long long uint64_t;\ntypedef long long int64_t;\ntypedef unsigned short uint16_t;\ntypedef unsigned char uint8_t;\n#endif\n");
    // Standalone NVRTC-safe device helpers (zero external CUDA header dependencies required):
    // - IEEE-754 FP16 bits -> FP32 (`taut_u16_bits_to_f32`)
    // - Full-warp butterfly reductions (`taut_simd_sum`, `taut_simd_max`) via `__shfl_xor_sync`
    // - Hardware INT8x4 dot-product accumulate (`taut_dp4a`) via `__dp4a`
    out.push_str(
        "#if defined(__CUDACC_RTC__)\n\
         struct __align__(2) __half {\n\
             uint16_t raw;\n\
             __device__ __forceinline__ __half() {}\n\
             __device__ __forceinline__ explicit __half(uint16_t bits) : raw(bits) {}\n\
             __device__ __forceinline__ operator float() const {\n\
                 float out;\n\
                 asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(out) : \"h\"(raw));\n\
                 return out;\n\
             }\n\
         };\n\
         __device__ __forceinline__ __half __float2half(float f) {\n\
             uint16_t out;\n\
             asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(out) : \"f\"(f));\n\
             return __half(out);\n\
         }\n\
         __device__ __forceinline__ __half operator+(__half a, __half b) { return __float2half((float)a + (float)b); }\n\
         __device__ __forceinline__ __half operator-(__half a, __half b) { return __float2half((float)a - (float)b); }\n\
         __device__ __forceinline__ __half operator*(__half a, __half b) { return __float2half((float)a * (float)b); }\n\
         __device__ __forceinline__ __half operator/(__half a, __half b) { return __float2half((float)a / (float)b); }\n\
         __device__ __forceinline__ __half __ushort_as_half(uint16_t u) { return __half(u); }\n\
         __device__ __forceinline__ float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }\n\
         __device__ __forceinline__ int32_t clamp(int32_t x, int32_t lo, int32_t hi) { return x < lo ? lo : (x > hi ? hi : x); }\n\
         #endif\n\
         __device__ __forceinline__ float taut_u16_bits_to_f32(uint16_t h) {\n\
         #if !defined(__CUDACC_RTC__)\n\
             return __half2float(__ushort_as_half(h));\n\
         #else\n\
             float out;\n\
             asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(out) : \"h\"(h));\n\
             return out;\n\
         #endif\n\
         }\n\
         __device__ __forceinline__ float taut_simd_sum(float v) {\n\
             v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);\n\
             v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);\n\
             v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);\n\
             v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);\n\
             v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n\
             return v;\n\
         }\n\
         __device__ __forceinline__ float taut_simd_max(float v) {\n\
             v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));\n\
             v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));\n\
             v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));\n\
             v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));\n\
             v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));\n\
             return v;\n\
         }\n\
         __device__ __forceinline__ int32_t taut_dp4a(int32_t a, int32_t b, int32_t c) {\n\
         #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610\n\
             return __dp4a(a, b, c);\n\
         #else\n\
             int32_t s = c;\n\
             s += (int32_t)(signed char)(a & 0xFF) * (int32_t)(signed char)(b & 0xFF);\n\
             s += (int32_t)(signed char)((a >> 8) & 0xFF) * (int32_t)(signed char)((b >> 8) & 0xFF);\n\
             s += (int32_t)(signed char)((a >> 16) & 0xFF) * (int32_t)(signed char)((b >> 16) & 0xFF);\n\
             s += (int32_t)(signed char)((a >> 24) & 0xFF) * (int32_t)(signed char)((b >> 24) & 0xFF);\n\
             return s;\n\
         #endif\n\
         }\n",
    );
    if msl.contains("metal_simdgroup_matrix") {
        out.push_str("#if !defined(__CUDACC_RTC__)\n#include <mma.h>\nusing namespace nvcuda;\n");
        out.push_str("__device__ inline void taut_wmma_mma_16x16_f16(const half* a, int lda, const half* b, int ldb, float* c, int ldc) {\n");
        out.push_str("    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;\n");
        out.push_str("    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;\n");
        out.push_str("    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;\n");
        out.push_str("    wmma::fill_fragment(fc, 0.0f);\n    wmma::load_matrix_sync(fa, a, lda);\n    wmma::load_matrix_sync(fb, b, ldb);\n");
        out.push_str("    wmma::mma_sync(fc, fa, fb, fc);\n    wmma::store_matrix_sync(fc, c, ldc, wmma::mem_row_major);\n}\n#endif\n");
        out.push_str(
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n\
             __device__ __forceinline__ void taut_ptx_mma_m16n8k16_f16(\n\
                 float& d0, float& d1, float& d2, float& d3,\n\
                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n\
                 uint32_t b0, uint32_t b1,\n\
                 float c0, float c1, float c2, float c3) {\n\
                 asm volatile(\n\
                     \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n\
                     \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\"\n\
                     : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n\
                     : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n\
                       \"f\"(c0), \"f\"(c1), \"f\"(c2), \"f\"(c3));\n\
             }\n\
             #endif\n\n",
        );
    } else {
        out.push('\n');
    }

    // Emit `@gpu.struct` POD definitions
    for item in &program.items {
        if let Item::Record(r) = item {
            if taut_syntax::has_gpu_struct(&r.attrs) {
                out.push_str(&format!("struct __align__(16) {} {{\n", r.name));
                for f in &r.fields {
                    let ct = match map_type_name(&f.ty, ShaderTarget::Msl).as_str() {
                        "half" => "__half",
                        "bfloat" => "__nv_bfloat16",
                        "uchar" => "uint8_t",
                        "ushort" => "uint16_t",
                        "uint" => "uint32_t",
                        "int" => "int32_t",
                        "float" => "float",
                        "bool" => "bool",
                        _ => "float",
                    };
                    out.push_str(&format!("    {} {};\n", ct, f.name));
                }
                out.push_str("};\n\n");
            }
        }
    }

    let empty_reads = BTreeMap::new();
    let empty_id = BTreeMap::new();
    let struct_fields = collect_gpu_struct_field_types(program, ShaderTarget::Msl);
    for item in &program.items {
        if let Item::Fn(f) = item {
            if !f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                continue;
            }
            // Metal `simdgroup_half8x8` AMX kernels are Apple-Silicon-specific; skip cleanly in portable NVRTC output.
            let uses_metal_mma = block_uses_builtin(
                &f.body,
                &[
                    "gpu_mma_zero",
                    "gpu_mma_load_a",
                    "gpu_mma_load_b",
                    "gpu_mma_load_c",
                    "gpu_mma_mad",
                    "gpu_mma_store_sh",
                ],
            );
            if uses_metal_mma {
                out.push_str(&format!(
                    "// Skipped Metal simdgroup_half8x8 kernel `{}` in NVRTC CUDA output\n\n",
                    f.name
                ));
                continue;
            }
            out.push_str(&format!("extern \"C\" __global__ void {}(\n", f.name));
            let mut pstrs = Vec::new();
            for p in &f.params {
                let mt = map_type_name(&p.ty, ShaderTarget::Msl);
                let bt = match mt.as_str() {
                    "half" => "__half",
                    "bfloat" => "__nv_bfloat16",
                    "uchar" => "uint8_t",
                    "ushort" => "uint16_t",
                    "uint" => "uint32_t",
                    "int" => "int32_t",
                    other => other,
                };
                if is_buffer_param(&p.ty) {
                    let qual = if p.is_inout { "" } else { "const " };
                    pstrs.push(format!("    {}{}* __restrict__ {}", qual, bt, p.name));
                } else {
                    pstrs.push(format!("    {} {}", bt, p.name));
                }
            }
            out.push_str(&pstrs.join(",\n"));
            out.push_str("\n) {\n");
            out.push_str("    const uint3 gid = make_uint3(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z);\n");
            out.push_str("    const uint3 lid = make_uint3(threadIdx.x, threadIdx.y, threadIdx.z);\n");
            out.push_str("    const uint3 tgid = make_uint3(blockIdx.x, blockIdx.y, blockIdx.z);\n");
            if block_uses_builtin(&f.body, &["gpu_lane_id"]) {
                out.push_str("    const uint32_t lane_id = threadIdx.x & 31u;\n");
            }
            if block_uses_builtin(&f.body, &["gpu_simdgroup_id"]) {
                out.push_str("    const uint32_t sg_id = threadIdx.x >> 5;\n");
            }
            let mut body_s = String::new();
            let mut ctx = ShaderEmitCtx::new(
                ShaderTarget::Msl,
                &empty_id,
                &empty_reads,
                &struct_fields,
                &f.params,
            );
            ctx.emit_block_inline(&f.body, 4, &mut body_s);
            let cuda_body = body_s
                .replace("threadgroup half ", "__shared__ __half ")
                .replace("threadgroup float ", "__shared__ float ")
                .replace("threadgroup_barrier(mem_flags::mem_threadgroup);", "__syncthreads();")
                .replace("threadgroup_barrier(mem_flags::mem_threadgroup)", "__syncthreads()")
                .replace("simdgroup_barrier(mem_flags::mem_threadgroup);", "__syncwarp();")
                .replace("simdgroup_barrier(mem_flags::mem_threadgroup)", "__syncwarp()")
                .replace("simd_sum(", "taut_simd_sum(")
                .replace("simd_max(", "taut_simd_max(")
                .replace("((float)as_type<half>((ushort)(", "(taut_u16_bits_to_f32((uint16_t)(")
                .replace("as_type<half>((ushort)(", "__ushort_as_half((uint16_t)(")
                .replace("((float)(char)(", "((float)(signed char)(")
                .replace("((half)(char)(", "__float2half((float)(signed char)(")
                .replace("fma(", "fmaf(")
                .replace("rsqrt(", "rsqrtf(")
                .replace("exp(", "expf(")
                .replace("sqrt(", "sqrtf(")
                .replace("cos(", "cosf(")
                .replace("sin(", "sinf(")
                .replace("pow(", "powf(")
                .replace("tanh(", "tanhf(")
                .replace("((half)(", "__float2half((float)(")
                .replace(" half ", " __half ");
            out.push_str(&cuda_body);
            out.push_str("}\n\n");
        }
    }
    for tg in &tgraphs {
        out.push_str(&crate::tensor_graph::emit_tensor_graph_cuda(tg));
    }
    out
}

/// Export a tensor graph, or straight-line Float32 kernels that fully overwrite
/// a single one-dimensional output. Other raw kernels require dispatch semantics
/// (for example barriers or partial writes) that this tensor ABI cannot express.
pub fn emit_stablehlo(program: &Program, _verified: &VerifiedMir) -> Result<String, String> {
    let graphs = crate::tensor_graph::compile_tensor_graphs(program);
    if let Some(graph) = graphs.first() {
        return Ok(crate::tensor_graph::emit_tensor_graph_stablehlo(graph));
    }

    let mut module = String::from("module @taut_tpu {\n");
    let mut has_entry = false;
    for item in &program.items {
        if let Item::Fn(f) = item {
            if f.attrs.iter().any(|attr| attr.name == "gpu.kernel") {
                let body = pointwise_hlo::emit(f).ok_or_else(|| format!(
                    "StableHLO cannot lower @gpu.kernel `{}` as a full one-dimensional Float32 elementwise write", f.name
                ))?;
                module.push_str(&body);
                has_entry = true;
            }
        }
    }
    if !has_entry {
        return Err("no supported @gpu.graph or @gpu.kernel for StableHLO export".into());
    }
    module.push_str("}\n");
    Ok(module)
}

fn bounded_workgroup(f: &FnDecl) -> Option<[i64; 3]> {
    if let Some(attr) = taut_verify::gpu_writes::bounded_attribute(f) {
        if let Ok((_, group)) = taut_verify::gpu_writes::wgsl_geometry(attr) {
            return Some(group);
        }
    }
    for attr in &f.attrs {
        if attr.name != "gpu.kernel" {
            continue;
        }
        for arg in &attr.args {
            if arg.key.as_deref() == Some("workgroup_size") {
                match &arg.value.kind {
                    ExprKind::Int(x) if *x > 0 => return Some([*x, 1, 1]),
                    ExprKind::Tuple(elems) if !elems.is_empty() && elems.len() <= 3 => {
                        let mut dims = [1i64; 3];
                        let mut ok = true;
                        for (i, e) in elems.iter().enumerate() {
                            if let ExprKind::Int(v) = e.kind {
                                if v > 0 {
                                    dims[i] = v;
                                } else {
                                    ok = false;
                                }
                            } else {
                                ok = false;
                            }
                        }
                        if ok {
                            return Some(dims);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

/// Emits Vulkan 1.3 GLSL 460 compute shader source (`.comp`, directly compilable to SPIR-V via `glslc`)!
pub fn emit_spirv_glsl(program: &Program, _verified: &VerifiedMir) -> String {
    let mut body = String::new();
    let mut uses_f16 = false;
    for item in &program.items {
        if let Item::Record(r) = item {
            if taut_syntax::has_gpu_struct(&r.attrs) {
                body.push_str(&format!("struct {} {{\n", r.name));
                for f in &r.fields {
                    let gt = match map_type_name(&f.ty, ShaderTarget::Msl).as_str() {
                        "half" => { uses_f16 = true; "float16_t" }
                        "uint" => "uint",
                        "int" => "int",
                        "bool" => "bool",
                        _ => "float",
                    };
                    body.push_str(&format!("    {} {};\n", gt, f.name));
                }
                body.push_str("};\n\n");
            }
        }
    }
    let empty_reads = BTreeMap::new();
    let struct_fields = collect_gpu_struct_field_types(program, ShaderTarget::Msl);
    for item in &program.items {
        if let Item::Fn(f) = item {
            if !f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                continue;
            }
            body.push_str(&format!("// Vulkan Compute Entry: `{}`\n", f.name));
            let [x, y, z] = bounded_workgroup(f).unwrap_or([64, 1, 1]);
            body.push_str(&format!("layout(local_size_x = {x}, local_size_y = {y}, local_size_z = {z}) in;\n"));
            // Interface members must also be legal GLSL identifiers (e.g. Taut `out`).
            let mut bindings = BTreeMap::new();
            for (idx, p) in f.params.iter().enumerate() {
                let member = format!("tn_arg_{idx}");
                bindings.insert(p.name.clone(), member.clone());
                let mt = map_type_name(&p.ty, ShaderTarget::Msl);
                let gt = match mt.as_str() {
                    "half" => { uses_f16 = true; "float16_t" }
                    "uint" => "uint",
                    "int" => "int",
                    "bool" => "bool",
                    other => other,
                };
                if is_buffer_param(&p.ty) {
                    let qual = if p.is_inout { "" } else { "readonly " };
                    body.push_str(&format!(
                        "layout(std430, set = 0, binding = {}) {}buffer Buf_{}_{} {{ {} {}[]; }};\n",
                        idx, qual, f.name, p.name, gt, member
                    ));
                } else {
                    body.push_str(&format!(
                        "layout(std140, set = 0, binding = {}) uniform Ubo_{}_{} {{ {} {}; }};\n",
                        idx, f.name, p.name, gt, member
                    ));
                }
            }
            let mut sh = Vec::new();
            collect_shared_arrays(&f.body, &mut sh);
            for (sn, sz, is_h) in &sh {
                if *is_h { uses_f16 = true; }
                let st = if *is_h { "float16_t" } else { "float" };
                body.push_str(&format!("shared {} {}[{}];\n", st, sn, sz));
            }
            body.push_str("void main() {\n");
            body.push_str("    uvec3 gid = gl_GlobalInvocationID;\n");
            body.push_str("    uvec3 lid = gl_LocalInvocationID;\n");
            body.push_str("    uvec3 tgid = gl_WorkGroupID;\n");
            let mut kbody = String::new();
            let mut ctx = ShaderEmitCtx::new(
                ShaderTarget::Msl,
                &bindings,
                &empty_reads,
                &struct_fields,
                &f.params,
            );
            ctx.emit_block_inline(&f.body, 4, &mut kbody);
            let glsl_body = kbody
                .lines()
                .filter(|l| !l.trim_start().starts_with("threadgroup "))
                .collect::<Vec<_>>()
                .join("\n");
            let glsl_body = glsl_body
                .replace("threadgroup_barrier(mem_flags::mem_threadgroup);", "barrier();")
                .replace("rsqrt(", "inversesqrt(")
                .replace("(void)(", "(")
                .replace("((half)(", "float16_t(")
                .replace("((float)(", "float(")
                .replace("((int)(", "int(")
                .replace("((uint)(", "uint(")
                .replace("(int)(", "int(");
            if glsl_body.contains("float16_t") { uses_f16 = true; }
            body.push_str(&glsl_body);
            body.push_str("\n}\n\n");
        }
    }
    let mut out = String::new();
    out.push_str("// Auto-generated by Taut Single-Source GPU Compiler (Vulkan 1.3 GLSL 460 -> SPIR-V)\n");
    out.push_str("#version 460\n");
    if uses_f16 {
        out.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n");
    }
    out.push('\n');
    out.push_str(&body);
    out
}

/// The graph shader ABIs currently expose binary16, bfloat16 and binary32 activations.
pub fn validate_graph_export_precision(mir: &VerifiedMir) -> Result<(), String> {
    if let Some(name) = mir.f64_shader_items.first() {
        return Err(format!("E0844: GPU shader export cannot preserve Float64 in `{name}`; use host evaluation or explicitly convert the graph inputs to Float32"));
    }
    Ok(())
}

/// Emits portable WebGPU Shading Language (`.wgsl`) for all `@gpu.struct` records,
/// `@gpu.kernel` compute functions (including `var<workgroup>` shared memory & `workgroupBarrier()`),
/// and AST-fused `@gpu.graph` kernels in `program`.
pub fn emit_wgsl(program: &Program, verified: &VerifiedMir) -> Result<String, String> {
    let checked;
    let mir = if verified.bf16_shader_items.is_some() { verified } else {
        checked = taut_verify::check_program(program);
        &checked.mir
    };
    validate_graph_export_precision(mir)?;
    if let Some(name) = mir.bf16_shader_items.iter().flatten().next() {
        return Err(format!("WGSL cannot preserve the 2-byte BFloat16 representation in `{name}`; use Float32 buffers with an explicit conversion or export native Metal"));
    }
    let wgsl = emit_shaders(program, verified, ShaderTarget::Wgsl);
    let mut enables = String::new();
    if wgsl.contains("<f16>") || wgsl.contains("<f16,") || wgsl.contains(": f16") || wgsl.contains("f16(") {
        enables.push_str("enable f16;\n");
    }
    if wgsl.contains("subgroupAdd(")
        || wgsl.contains("subgroupMax(")
        || wgsl.contains("@builtin(subgroup_invocation_id)")
        || wgsl.contains("@builtin(subgroup_id)")
    {
        enables.push_str("enable subgroups;\n");
    }
    if !enables.is_empty() {
        if let Some(rest) = wgsl.strip_prefix("// Auto-generated by Taut Single-Source GPU Compiler (WebGPU WGSL)\n") {
            return Ok(format!(
                "// Auto-generated by Taut Single-Source GPU Compiler (WebGPU WGSL)\n{}{}",
                enables, rest
            ));
        }
        return Ok(format!("{}{}", enables, wgsl));
    }
    Ok(wgsl)
}

fn emit_shaders(program: &Program, verified: &VerifiedMir, target: ShaderTarget) -> String {
    let mut out = String::new();
    match target {
        ShaderTarget::Msl => {
            out.push_str("// Auto-generated by Taut Single-Source GPU Compiler (Apple Metal MSL)\n");
            out.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
        }
        ShaderTarget::Wgsl => {
            out.push_str("// Auto-generated by Taut Single-Source GPU Compiler (WebGPU WGSL)\n\n");
        }
    }

    let mut kernel_fns: BTreeMap<String, &FnDecl> = BTreeMap::new();
    for item in &program.items {
        if let Item::Fn(f) = item {
            if f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                kernel_fns.insert(f.name.clone(), f);
            }
        }
    }

    let mut wgsl_globals: BTreeSet<String> = kernel_fns.keys().cloned().collect();
    for plan in &verified.gpu_graphs {
        wgsl_globals.extend(plan.fusions.iter().map(|fusion| fusion.fused_name.clone()));
    }
    // 1. Emit `@gpu.struct` POD definitions
    for item in &program.items {
        if let Item::Record(r) = item {
            if taut_syntax::has_gpu_struct(&r.attrs) {
                wgsl_globals.insert(r.name.clone());
                out.push_str(&format!("struct {} {{\n", r.name));
                for f in &r.fields {
                    let ft = map_type_name(&f.ty, target);
                    match target {
                        ShaderTarget::Msl => out.push_str(&format!("    {} {};\n", ft, f.name)),
                        ShaderTarget::Wgsl => out.push_str(&format!("    {}: {},\n", f.name, ft)),
                    }
                }
                match target {
                    ShaderTarget::Msl => out.push_str("};\n\n"),
                    ShaderTarget::Wgsl => out.push_str("}\n\n"),
                }
            }
        }
    }

    // 2. Emit `@gpu.kernel` compute functions
    let empty_reads = BTreeMap::new();
    let struct_fields = collect_gpu_struct_field_types(program, target);
    for item in &program.items {
        if let Item::Fn(f) = item {
            if !f.attrs.iter().any(|a| a.name == "gpu.kernel") {
                continue;
            }
            let uses_local =
                block_uses_builtin(&f.body, &["gpu_local_id_x", "gpu_local_id_y", "gpu_local_id_z"]);
            let uses_group =
                block_uses_builtin(&f.body, &["gpu_group_id_x", "gpu_group_id_y", "gpu_group_id_z"]);
            let uses_lane = block_uses_builtin(&f.body, &["gpu_lane_id"]);
            let uses_sg = block_uses_builtin(&f.body, &["gpu_simdgroup_id"]);
            let uses_mma = block_uses_builtin(
                &f.body,
                &[
                    "gpu_mma_zero",
                    "gpu_mma_load_a",
                    "gpu_mma_load_b",
                    "gpu_mma_load_c",
                    "gpu_mma_mad",
                    "gpu_mma_store_sh",
                ],
            );
            let mut shared_arrs = Vec::new();
            collect_shared_arrays(&f.body, &mut shared_arrs);

            match target {
                ShaderTarget::Msl => {
                    out.push_str(&format!("kernel void {}(\n", f.name));
                    let mut pstrs = Vec::new();
                    for (idx, p) in f.params.iter().enumerate() {
                        let base_t = map_type_name(&p.ty, target);
                        if is_buffer_param(&p.ty) {
                            let qual = if p.is_inout { "device" } else { "device const" };
                            pstrs.push(format!("    {} {}* {} [[buffer({})]]", qual, base_t, p.name, idx));
                        } else {
                            pstrs.push(format!("    constant {}& {} [[buffer({})]]", base_t, p.name, idx));
                        }
                    }
                    pstrs.push("    uint3 gid [[thread_position_in_grid]]".to_string());
                    if uses_local {
                        pstrs.push("    uint3 lid [[thread_position_in_threadgroup]]".to_string());
                    }
                    if uses_group {
                        pstrs.push("    uint3 tgid [[threadgroup_position_in_grid]]".to_string());
                    }
                    if uses_lane {
                        pstrs.push("    uint lane_id [[thread_index_in_simdgroup]]".to_string());
                    }
                    if uses_sg {
                        pstrs.push("    uint sg_id [[simdgroup_index_in_threadgroup]]".to_string());
                    }
                    out.push_str(&pstrs.join(",\n"));
                    out.push_str("\n) {\n");
                    if uses_mma {
                        out.push_str("    simdgroup_float8x8 _tn_mma_c[16];\n");
                        out.push_str("    simdgroup_half8x8 _tn_mma_a[4];\n");
                        out.push_str("    simdgroup_half8x8 _tn_mma_b[4];\n");
                    }
                    let empty_id = BTreeMap::new();
                    let mut ctx = ShaderEmitCtx::new(
                        target,
                        &empty_id,
                        &empty_reads,
                        &struct_fields,
                        &f.params,
                    );
                    ctx.emit_block_inline(&f.body, 4, &mut out);
                    out.push_str("}\n\n");
                }
                ShaderTarget::Wgsl => {
                    if uses_mma {
                        continue;
                    }
                    let mut subst = BTreeMap::new();
                    for (sname, sz, is_f16) in &shared_arrs {
                        let mname = wgsl_global_name(&mut wgsl_globals, &f.name, sname);
                        let wt = if *is_f16 { "f16" } else { "f32" };
                        out.push_str(&format!("var<workgroup> {}: array<{}, {}>;\n", mname, wt, sz));
                        subst.insert(sname.clone(), mname);
                    }
                    for (idx, p) in f.params.iter().enumerate() {
                        let global = wgsl_global_name(&mut wgsl_globals, &f.name, &p.name);
                        subst.insert(p.name.clone(), global.clone());
                        let base_t = if subword_buf_info(&p.ty).is_some() {
                            "u32".to_string()
                        } else {
                            map_type_name(&p.ty, target)
                        };
                        if is_buffer_param(&p.ty) {
                            let acc = if p.is_inout { "read_write" } else { "read" };
                            out.push_str(&format!(
                                "@group(0) @binding({}) var<storage, {}> {}: array<{}>;\n",
                                idx, acc, global, base_t
                            ));
                        } else {
                            out.push_str(&format!(
                                "@group(0) @binding({}) var<uniform> {}: {};\n",
                                idx, global, base_t
                            ));
                        }
                    }
                    let mut bparams = vec!["@builtin(global_invocation_id) gid: vec3<u32>".to_string()];
                    if uses_local {
                        bparams.push("@builtin(local_invocation_id) lid: vec3<u32>".to_string());
                    }
                    if uses_group {
                        bparams.push("@builtin(workgroup_id) wgid: vec3<u32>".to_string());
                    }
                    if uses_lane {
                        bparams.push("@builtin(subgroup_invocation_id) sg_lane_id: u32".to_string());
                    }
                    if uses_sg {
                        bparams.push("@builtin(subgroup_id) sg_id: u32".to_string());
                    }
                    let [x, y, z] = bounded_workgroup(f).unwrap_or_else(|| {
                        if uses_local || !shared_arrs.is_empty() { [4, 4, 1] } else { [64, 1, 1] }
                    });
                    out.push_str(&format!(
                        "@compute @workgroup_size({x}, {y}, {z})\nfn {}({}) {{\n",
                        f.name,
                        bparams.join(", ")
                    ));
                    let mut ctx = ShaderEmitCtx::new(
                        target,
                        &subst,
                        &empty_reads,
                        &struct_fields,
                        &f.params,
                    );
                    ctx.emit_block_inline(&f.body, 4, &mut out);
                    out.push_str("}\n\n");
                }
            }
        }
    }

    // 3. Emit REAL AST-Fused `@gpu.graph` Kernels (BOTH MSL and WGSL, 2-stage and multi-stage N-kernel chains!)
    let mut wgsl_group = 0usize;
    for plan in &verified.gpu_graphs {
        for fusion in &plan.fusions {
            if fusion.chain_kernels.len() > 2 {
                let stages: Vec<&FnDecl> = fusion
                    .chain_kernels
                    .iter()
                    .filter_map(|kn| kernel_fns.get(kn).copied())
                    .collect();
                if stages.len() == fusion.chain_kernels.len() {
                    emit_ast_fused_chain(
                        &plan.fn_name,
                        &fusion.fused_name,
                        &fusion.eliminated_buffers,
                        &stages,
                        target,
                        wgsl_group,
                        &mut wgsl_globals,
                        &mut out,
                    );
                    wgsl_group += 1;
                }
            } else if let (Some(&k1), Some(&k2)) = (
                kernel_fns.get(&fusion.first_kernel),
                kernel_fns.get(&fusion.second_kernel),
            ) {
                emit_ast_fused_kernel(
                    &plan.fn_name,
                    &fusion.fused_name,
                    &fusion.eliminated_buffer,
                    k1,
                    k2,
                    target,
                    wgsl_group,
                    &mut wgsl_globals,
                    &mut out,
                );
                wgsl_group += 1;
            }
        }
    }

    out
}

fn bounded_contracts(program: &Program, verified: &VerifiedMir) -> BTreeMap<String, serde_json::Value> {
    let mut contracts = BTreeMap::<String, serde_json::Value>::new();
    for item in &program.items {
        let Item::Fn(f) = item else { continue };
        let Some(attr) = taut_verify::gpu_writes::bounded_attribute(f) else { continue };
        let (diagnostics, proofs) = taut_verify::gpu_graph::verify_gpu_kernel_safety(f);
        let contract = if diagnostics.is_empty() && proofs.iter().any(|p| p.obligation.starts_with("E0843 disjoint-write")) {
            taut_verify::gpu_writes::dispatch_contract(f, attr)
        } else { Err("kernel lacks its bounded write proof".into()) };
        contracts.insert(f.name.clone(), match contract {
            Ok(c) => serde_json::json!(c),
            Err(reason) => serde_json::json!({"error":reason}),
        });
    }
    for plan in &verified.gpu_graphs {
        for fusion in &plan.fusions {
            if fusion.chain_kernels.iter().chain([&fusion.first_kernel,&fusion.second_kernel]).any(|name| contracts.contains_key(name)) {
                contracts.insert(fusion.fused_name.clone(),serde_json::json!({"error":"fused entry needs a separate bounded proof"}));
            }
        }
    }
    contracts
}

/// Emits a zero-boilerplate Browser WebGPU ESM Host Dispatcher (`--emit-webgpu <file.mjs>`)
/// embedding the compiled WGSL module, typed kernel dispatchers, and auto-fused `@gpu.graph` runners!
pub fn emit_webgpu_host_mjs(program: &Program, verified: &VerifiedMir) -> Result<String, String> {
    let wgsl = emit_wgsl(program, verified)?;
    let escaped_wgsl = wgsl.replace('\\', "\\\\").replace('`', "\\`").replace("${", "\\${");
    let mut out = String::new();
    out.push_str("// Auto-generated by Taut Single-Source GPU Compiler (Browser WebGPU ESM Host Bridge)\n");
    out.push_str(&format!("export const TAUT_WGSL = `{}`;\n\n", escaped_wgsl));
    let contracts = bounded_contracts(program, verified);
    out.push_str(&format!("const dispatchContracts = new Map(Object.entries({}));\n", serde_json::to_string(&contracts).unwrap()));
    out.push_str(
        r#"export async function createTautWebGpu(existingDevice = null) {
  const needsF16 = TAUT_WGSL.split("\n").includes("enable f16;");
  let device = existingDevice;
  if (!device) {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      throw new Error("WebGPU (navigator.gpu) is unavailable in this environment");
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("No WebGPU GPUAdapter found");
    if (needsF16 && !adapter.features.has("shader-f16")) throw new Error("Taut shader requires WebGPU feature shader-f16");
    device = await adapter.requestDevice({requiredFeatures: needsF16 ? ["shader-f16"] : []});
  }
  if (needsF16 && !device.features.has("shader-f16")) throw new Error("Taut shader requires WebGPU device feature shader-f16");
  const module = device.createShaderModule({ code: TAUT_WGSL });
  const pipelines = new Map();
  function getPipeline(entryPoint) {
    if (!pipelines.has(entryPoint)) {
      pipelines.set(entryPoint, device.createComputePipeline({
        layout: "auto",
        compute: { module, entryPoint },
      }));
    }
    return pipelines.get(entryPoint);
  }
  function makeBuffer(typedArr, usage) {
    const buf = device.createBuffer({ size: Math.max(16, Math.ceil(typedArr.byteLength / 4) * 4), usage, mappedAtCreation: true });
    new Uint8Array(buf.getMappedRange()).set(new Uint8Array(typedArr.buffer, typedArr.byteOffset, typedArr.byteLength));
    buf.unmap();
    return buf;
  }
  async function dispatch(entryPoint, buffers, wgX, wgY = 1, wgZ = 1) {
    const views = buffers.map(binding => {
      if (!binding.buffer) return {buffer: binding, offset: 0, size: binding.size};
      const {buffer, offset = 0, size = buffer.size - offset} = binding;
      return {buffer, offset, size};
    });
    const contract = dispatchContracts.get(entryPoint);
    if (contract) {
      if (contract.error) throw new Error(contract.error);
      const limits = device.limits;
      const axes = [limits.maxComputeWorkgroupSizeX, limits.maxComputeWorkgroupSizeY, limits.maxComputeWorkgroupSizeZ];
      if (contract.group.some((n,i) => n > axes[i]) ||
          contract.group.reduce((a,b) => a*b, 1) > limits.maxComputeInvocationsPerWorkgroup)
        throw new Error("verified workgroup exceeds device limits");
      const counts = [wgX, wgY, wgZ];
      if (!counts.every((n,i) => Number.isSafeInteger(n) && n > 0 && n <= limits.maxComputeWorkgroupsPerDimension && n * contract.group[i] === contract.grid[i]))
        throw new Error("dispatch grid differs from verified grid");
      if (views.length !== contract.bindings.length) throw new Error("binding count mismatch");
      for (let i = 0; i < views.length; ++i) {
        const {buffer, offset, size} = views[i];
        if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(size) || offset < 0 ||
            size < contract.bindings[i].bytes || offset + size > buffer.size)
          throw new Error("insufficient verified binding extent at binding " + i);
        const storage = contract.bindings[i].storage;
        const required = storage ? GPUBufferUsage.STORAGE : GPUBufferUsage.UNIFORM;
        const alignment = storage ? limits.minStorageBufferOffsetAlignment : limits.minUniformBufferOffsetAlignment;
        const maximum = storage ? limits.maxStorageBufferBindingSize : limits.maxUniformBufferBindingSize;
        if (!(buffer.usage & required) || offset % alignment || size > maximum || (storage && size % 4))
          throw new Error("incompatible buffer usage, alignment or size at binding " + i);
        for (let j = 0; j < i; ++j) {
          const other = views[j];
          if ((contract.bindings[i].writable || contract.bindings[j].writable) && buffer === other.buffer &&
              offset < other.offset + other.size && other.offset < offset + size)
            throw new Error("overlapping exclusive bindings " + j + " and " + i);
        }
      }
    }
    if (contract) device.pushErrorScope("validation");
    try {
      const pipeline = getPipeline(entryPoint);
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: views.map((resource, binding) => ({ binding, resource })),
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(wgX, wgY, wgZ);
      pass.end();
      device.queue.submit([enc.finish()]);
    } finally {
      if (contract) {
        // Pop synchronously before yielding so concurrent dispatches retain their own scope.
        const error = await device.popErrorScope();
        if (error) throw new Error("WebGPU validation failed: " + error.message);
      }
    }
    await device.queue.onSubmittedWorkDone();
  }
  async function readFloat32(gpuBuf, byteLen) {
    const stage = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(gpuBuf, 0, stage, 0, byteLen);
    device.queue.submit([enc.finish()]);
    await stage.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(stage.getMappedRange().slice(0));
    stage.unmap();
    stage.destroy();
    return copy;
  }
  return {
    device,
    module,
    makeBuffer,
    dispatch,
    readFloat32,
"#,
    );
    // Emit zero-boilerplate `@gpu.graph` DAG descriptors & auto-fused runners
    for plan in &verified.gpu_graphs {
        let passes_json: Vec<String> = plan
            .nodes
            .iter()
            .filter(|n| n.fused_into.is_none())
            .map(|n| {
                let fused = plan
                    .fusions
                    .iter()
                    .find(|f| f.second_kernel == n.kernel_name)
                    .map(|f| f.fused_name.clone())
                    .unwrap_or_else(|| n.kernel_name.clone());
                format!(
                    "{{ kernel: {:?}, barrierBefore: {}, vramSlot: {:?} }}",
                    fused, n.barrier_before, n.vram_slot
                )
            })
            .collect();
        out.push_str(&format!(
            "    graph_{name}: {{ passes: [{passes}], barriers: {barriers}, vramSlots: {slots}, fusedCount: {fused} }},\n",
            name = plan.fn_name,
            passes = passes_json.join(", "),
            barriers = plan.barriers,
            slots = plan.vram_slots_used,
            fused = plan.fusions.len()
        ));
    }
    out.push_str("  };\n}\n");
    Ok(out)
}

/// Emits Universal Tile-IR Metal MSL + Execution Plan under `cfg` for all `@gpu.graph` functions.
pub fn emit_universal_msl_and_plan(program: &Program, cfg: crate::tile_ir::GpuOptConfig) -> (String, String) {
    let graphs = crate::tile_ir::compile_universal_graphs(program, cfg);
    let mut msl = String::from(
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n\
         // Exact zero-branch IEEE-754 half4 ALU bit-synthesis for OCP MXFP4 E2M1 (4 nibbles -> half4 * 2^-14)!\n\
         // mag=0->0.0, 1->0.5*2^-14 (exact IEEE-754 half subnormal 0x0200), 2..7->1.0..6.0*2^-14; *2^14 folds into E8M0 scale!\n\
         inline half4 mxfp4_e2m1_x4(uint p16) {\n\
         \tushort4 nib = ushort4(p16, p16 >> 4, p16 >> 8, p16 >> 12);\n\
         \treturn as_type<half4>(((nib & 8u) << 12) | ((nib & 7u) << 9));\n\
         }\n\
         inline float mxfp4_e2m1(uint n) {\n\
         \treturn (float)as_type<half>((ushort)(((n & 8u) << 12) | ((n & 7u) << 9))) * 16384.0f;\n\
         }\n\n",
    );
    let mut plan = String::new();
    for g in &graphs {
        let (m, p) = crate::tile_ir::emit_metal::emit_metal_graph_and_plan(g);
        msl.push_str(&m);
        plan.push_str(&p);
    }
    (msl, plan)
}

pub fn emit_universal_cuda_opt(program: &Program, cfg: crate::tile_ir::GpuOptConfig) -> String {
    let graphs = crate::tile_ir::compile_universal_graphs(program, cfg);
    let mut out = String::from("// Auto-generated by Taut Universal Tile-IR CUDA/PTX Compiler\n#if !defined(__CUDACC_RTC__)\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#else\ntypedef unsigned int uint32_t;\ntypedef int int32_t;\ntypedef unsigned char uint8_t;\ntypedef signed char int8_t;\ntypedef unsigned short uint16_t;\n#endif\n");
    if graphs.iter().any(|g| g.graph.tensors.values().any(|d| matches!(d.dtype, crate::tile_ir::IrDType::F16 | crate::tile_ir::IrDType::BF16))) {
        out.push_str("#ifdef __CUDACC_RTC__\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#endif\n");
    }
    for g in &graphs {
        out.push_str(&crate::tile_ir::emit_cuda_tpu::emit_universal_cuda(g));
    }
    out
}

pub fn emit_universal_stablehlo_opt(program: &Program, cfg: crate::tile_ir::GpuOptConfig) -> String {
    let graphs = crate::tile_ir::compile_universal_graphs(program, cfg);
    let mut out = String::new();
    for g in &graphs {
        out.push_str(&crate::tile_ir::emit_cuda_tpu::emit_universal_stablehlo(g));
    }
    out
}

/// Replaces zero-argument `gpu_embedded_msl()` / `gpu_embedded_wgsl()` / `gpu_embedded_cuda()` /
/// `gpu_embedded_stablehlo()` / `gpu_embedded_plan()` AND 1-argument opt-spec variants
/// `gpu_embedded_{msl,plan,cuda,stablehlo}_opt("...")` with compile-time synthesized sources!
pub fn inline_embedded_gpu_shaders(prog: &mut Program) -> Result<(), String> {
    inline_embedded_gpu_shaders_with_mir(prog, None)
}

/// Same as [`inline_embedded_gpu_shaders`], reusing a precomputed [`taut_verify::VerifiedMir`]
/// when available to avoid re-running full program verification inside lowering.
pub fn inline_embedded_gpu_shaders_with_mir(
    prog: &mut Program,
    precomputed_mir: Option<&taut_verify::VerifiedMir>,
) -> Result<(), String> {
    let mut needs = [false; 5]; // [msl, wgsl, cuda, stablehlo, plan]
    let mut opt_specs: std::collections::BTreeSet<(u8, String)> = std::collections::BTreeSet::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) => scan_block_for_embedded_gpu(&f.body, &mut needs, &mut opt_specs),
            Item::Impl(imp) => {
                for m in &imp.methods {
                    scan_block_for_embedded_gpu(&m.body, &mut needs, &mut opt_specs);
                }
            }
            _ => {}
        }
    }
    if !needs.iter().any(|&b| b) && opt_specs.is_empty() {
        return Ok(());
    }

    let owned_mir;
    let mir = match precomputed_mir {
        Some(m) => m,
        None => {
            owned_mir = taut_verify::check_program(prog).mir;
            &owned_mir
        }
    };
    validate_graph_export_precision(mir)?;

    let msl_src = if needs[0] { Some(emit_msl(prog, mir)) } else { None };
    let wgsl_src = if needs[1] { Some(emit_wgsl(prog, mir)?) } else { None };
    let cuda_src = if needs[2] { Some(emit_cuda(prog, mir)) } else { None };
    let shlo_src = if needs[3] { Some(emit_stablehlo(prog, mir)?) } else { None };
    let plan_src = if needs[4] {
        Some(emit_universal_msl_and_plan(prog, crate::tile_ir::GpuOptConfig::from_env()).1)
    } else {
        None
    };
    let srcs: [Option<&str>; 5] = [
        msl_src.as_deref(),
        wgsl_src.as_deref(),
        cuda_src.as_deref(),
        shlo_src.as_deref(),
        plan_src.as_deref(),
    ];

    // Compile each unique opt-spec once via the Universal Tile-IR Compiler
    let mut opt_cache: std::collections::BTreeMap<(u8, String), String> = std::collections::BTreeMap::new();
    let mut msl_plan_memo: std::collections::BTreeMap<String, (String, String)> = std::collections::BTreeMap::new();
    for (kind, spec) in &opt_specs {
        let cfg = crate::tile_ir::GpuOptConfig::parse_spec(spec);
        let val = match *kind {
            0 | 1 => {
                let entry = msl_plan_memo
                    .entry(spec.clone())
                    .or_insert_with(|| emit_universal_msl_and_plan(prog, cfg));
                if *kind == 0 { entry.0.clone() } else { entry.1.clone() }
            }
            2 => emit_universal_cuda_opt(prog, cfg),
            3 => emit_universal_stablehlo_opt(prog, cfg),
            _ => String::new(),
        };
        opt_cache.insert((*kind, spec.clone()), val);
    }

    for item in &mut prog.items {
        match item {
            Item::Fn(f) => replace_block_embedded_gpu(&mut f.body, &srcs, &opt_cache),
            Item::Impl(imp) => {
                for m in &mut imp.methods {
                    replace_block_embedded_gpu(&mut m.body, &srcs, &opt_cache);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn scan_block_for_embedded_gpu(
    blk: &Block,
    needs: &mut [bool; 5],
    opt_specs: &mut std::collections::BTreeSet<(u8, String)>,
) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Expr { expr: value, .. } => {
                scan_expr_for_embedded_gpu(value, needs, opt_specs);
            }
            Stmt::Assign { target, value, .. } => {
                scan_expr_for_embedded_gpu(target, needs, opt_specs);
                scan_expr_for_embedded_gpu(value, needs, opt_specs);
            }
            Stmt::Return { value: Some(v), .. } => scan_expr_for_embedded_gpu(v, needs, opt_specs),
            Stmt::Assert { cond, .. } => scan_expr_for_embedded_gpu(cond, needs, opt_specs),
            Stmt::While { cond, body, .. } => {
                scan_expr_for_embedded_gpu(cond, needs, opt_specs);
                scan_block_for_embedded_gpu(body, needs, opt_specs);
            }
            Stmt::For { iter, body, .. } => {
                scan_expr_for_embedded_gpu(iter, needs, opt_specs);
                scan_block_for_embedded_gpu(body, needs, opt_specs);
            }
            Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } | Stmt::Defer { body, .. } => {
                scan_block_for_embedded_gpu(body, needs, opt_specs);
            }
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        scan_expr_for_embedded_gpu(t, needs, opt_specs);
    }
}

fn scan_expr_for_embedded_gpu(
    expr: &Expr,
    needs: &mut [bool; 5],
    opt_specs: &mut std::collections::BTreeSet<(u8, String)>,
) {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            if args.is_empty() {
                if let ExprKind::Ident(name) = &callee.kind {
                    match name.as_str() {
                        "gpu_embedded_msl" => { needs[0] = true; return; }
                        "gpu_embedded_wgsl" => { needs[1] = true; return; }
                        "gpu_embedded_cuda" => { needs[2] = true; return; }
                        "gpu_embedded_stablehlo" => { needs[3] = true; return; }
                        "gpu_embedded_plan" => { needs[4] = true; return; }
                        _ => {}
                    }
                }
            } else if args.len() == 1 {
                if let (ExprKind::Ident(name), ExprKind::Str(spec)) = (&callee.kind, &args[0].value.kind) {
                    let kind = match name.as_str() {
                        "gpu_embedded_msl_opt" => Some(0u8),
                        "gpu_embedded_plan_opt" => Some(1u8),
                        "gpu_embedded_cuda_opt" => Some(2u8),
                        "gpu_embedded_stablehlo_opt" => Some(3u8),
                        _ => None,
                    };
                    if let Some(k) = kind {
                        opt_specs.insert((k, spec.clone()));
                        return;
                    }
                }
            }
            scan_expr_for_embedded_gpu(callee, needs, opt_specs);
            for a in args {
                scan_expr_for_embedded_gpu(&a.value, needs, opt_specs);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            scan_expr_for_embedded_gpu(left, needs, opt_specs);
            scan_expr_for_embedded_gpu(right, needs, opt_specs);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. } => scan_expr_for_embedded_gpu(e, needs, opt_specs),
        ExprKind::Index { target, index } => {
            scan_expr_for_embedded_gpu(target, needs, opt_specs);
            scan_expr_for_embedded_gpu(index, needs, opt_specs);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            scan_expr_for_embedded_gpu(cond, needs, opt_specs);
            scan_block_for_embedded_gpu(then_block, needs, opt_specs);
            if let Some(eb) = else_branch {
                scan_expr_for_embedded_gpu(eb, needs, opt_specs);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            scan_expr_for_embedded_gpu(scrutinee, needs, opt_specs);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    scan_expr_for_embedded_gpu(g, needs, opt_specs);
                }
                scan_expr_for_embedded_gpu(&arm.body, needs, opt_specs);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => scan_block_for_embedded_gpu(b, needs, opt_specs),
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                scan_expr_for_embedded_gpu(e, needs, opt_specs);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                scan_expr_for_embedded_gpu(v, needs, opt_specs);
            }
        }
        _ => {}
    }
}

fn replace_block_embedded_gpu(
    blk: &mut Block,
    srcs: &[Option<&str>; 5],
    opt_cache: &std::collections::BTreeMap<(u8, String), String>,
) {
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Expr { expr: value, .. } => {
                replace_expr_embedded_gpu(value, srcs, opt_cache);
            }
            Stmt::Assign { target, value, .. } => {
                replace_expr_embedded_gpu(target, srcs, opt_cache);
                replace_expr_embedded_gpu(value, srcs, opt_cache);
            }
            Stmt::Return { value: Some(v), .. } => replace_expr_embedded_gpu(v, srcs, opt_cache),
            Stmt::Assert { cond, .. } => replace_expr_embedded_gpu(cond, srcs, opt_cache),
            Stmt::While { cond, body, .. } => {
                replace_expr_embedded_gpu(cond, srcs, opt_cache);
                replace_block_embedded_gpu(body, srcs, opt_cache);
            }
            Stmt::For { iter, body, .. } => {
                replace_expr_embedded_gpu(iter, srcs, opt_cache);
                replace_block_embedded_gpu(body, srcs, opt_cache);
            }
            Stmt::Mutate { body, .. } | Stmt::Phase { body, .. } | Stmt::Defer { body, .. } => {
                replace_block_embedded_gpu(body, srcs, opt_cache);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        replace_expr_embedded_gpu(t, srcs, opt_cache);
    }
}

fn replace_expr_embedded_gpu(
    expr: &mut Expr,
    srcs: &[Option<&str>; 5],
    opt_cache: &std::collections::BTreeMap<(u8, String), String>,
) {
    if let ExprKind::Call { callee, args } = &expr.kind {
        if args.is_empty() {
            if let ExprKind::Ident(name) = &callee.kind {
                let idx = match name.as_str() {
                    "gpu_embedded_msl" => Some(0),
                    "gpu_embedded_wgsl" => Some(1),
                    "gpu_embedded_cuda" => Some(2),
                    "gpu_embedded_stablehlo" => Some(3),
                    "gpu_embedded_plan" => Some(4),
                    _ => None,
                };
                if let Some(k) = idx {
                    if let Some(s) = srcs[k] {
                        expr.kind = ExprKind::Str(s.to_string());
                        return;
                    }
                }
            }
        } else if args.len() == 1 {
            if let (ExprKind::Ident(name), ExprKind::Str(spec)) = (&callee.kind, &args[0].value.kind) {
                let kind = match name.as_str() {
                    "gpu_embedded_msl_opt" => Some(0u8),
                    "gpu_embedded_plan_opt" => Some(1u8),
                    "gpu_embedded_cuda_opt" => Some(2u8),
                    "gpu_embedded_stablehlo_opt" => Some(3u8),
                    _ => None,
                };
                if let Some(k) = kind {
                    if let Some(s) = opt_cache.get(&(k, spec.clone())) {
                        expr.kind = ExprKind::Str(s.clone());
                        return;
                    }
                }
            }
        }
    }
    match &mut expr.kind {
        ExprKind::Call { callee, args } => {
            replace_expr_embedded_gpu(callee, srcs, opt_cache);
            for a in args {
                replace_expr_embedded_gpu(&mut a.value, srcs, opt_cache);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            replace_expr_embedded_gpu(left, srcs, opt_cache);
            replace_expr_embedded_gpu(right, srcs, opt_cache);
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Try(e)
        | ExprKind::Field { target: e, .. }
        | ExprKind::TupleIndex { target: e, .. } => replace_expr_embedded_gpu(e, srcs, opt_cache),
        ExprKind::Index { target, index } => {
            replace_expr_embedded_gpu(target, srcs, opt_cache);
            replace_expr_embedded_gpu(index, srcs, opt_cache);
        }
        ExprKind::If { cond, then_block, else_branch } => {
            replace_expr_embedded_gpu(cond, srcs, opt_cache);
            replace_block_embedded_gpu(then_block, srcs, opt_cache);
            if let Some(eb) = else_branch {
                replace_expr_embedded_gpu(eb, srcs, opt_cache);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            replace_expr_embedded_gpu(scrutinee, srcs, opt_cache);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    replace_expr_embedded_gpu(g, srcs, opt_cache);
                }
                replace_expr_embedded_gpu(&mut arm.body, srcs, opt_cache);
            }
        }
        ExprKind::Block(b) | ExprKind::Unsafe(b) => replace_block_embedded_gpu(b, srcs, opt_cache),
        ExprKind::List(es) | ExprKind::Tuple(es) => {
            for e in es {
                replace_expr_embedded_gpu(e, srcs, opt_cache);
            }
        }
        ExprKind::RecordLit { fields, .. } => {
            for (_, v) in fields {
                replace_expr_embedded_gpu(v, srcs, opt_cache);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl(source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));
    }

    #[test]
    fn validates_wgsl_block_temps_range_snapshots_and_tuple_match() {
        let source = r#"
import std.nn.gpu
@gpu.kernel
pub fn load(x__y UInt32, inout sink List[Float32]) { sink[gpu_global_id_x()] = x__y as Float32 }
@gpu.kernel
pub fn load__x(y UInt32, inout sink List[Float32]) { sink[gpu_global_id_x()] = y as Float32 }
@gpu.kernel
pub fn load__x__y() {}
@gpu.kernel
pub fn bound(inout out List[Float32]) {
    var start = 0
    let tn_blk_0 = 7
    let x = { let y = tn_blk_0; y + 1 }
    for j in start..{ start = gpu_local_id_x() as Int; 4 } {
        let _ = gpu_barrier()
    }
    out[gpu_global_id_x()] = x as Float32
}
@gpu.kernel
pub fn pairs(inout out List[Float32]) {
    let x = gpu_local_id_x() as Int
    let v = match (x, (true, 3)) {
        (0, (true, n)) if n == 3 => n
        _ => 5
    }
    out[gpu_global_id_x()] = v as Float32
}
"#;
        let program = taut_syntax::parse(source).unwrap();
        let rep = taut_verify::check_program(&program);
        assert!(rep.ok, "{:?}", rep.diagnostics);
        let wgsl = emit_wgsl(&program, &rep.mir).unwrap();
        validate_wgsl(&wgsl);
        let msl = emit_msl(&program, &rep.mir);
        assert!(msl.find(" = start;").unwrap() < msl.find("start = ((int)").unwrap());
        assert!(msl.contains(" == 0)") && msl.contains(" == true)"));
    }

    #[test]
    fn compiles_single_source_kernel_and_gpu_graph_to_msl_and_wgsl() {
        let src = r#"
import std.nn.gpu
@gpu.struct("std430")
pub record MatMulDims {
    m UInt32
    n UInt32
    k UInt32
    _pad UInt32
}

@gpu.kernel
pub fn matmul_kernel(
    a List[Float32],
    b List[Float32],
    inout c List[Float32],
    dims MatMulDims,
) {
    let row = gpu_global_id_y()
    let col = gpu_global_id_x()
    if row < (dims.m as Int) && col < (dims.n as Int) {
        var acc Float32 = 0.0 as Float32
        var p = 0
        while p < (dims.k as Int) {
            acc = acc + a[row * (dims.k as Int) + p] * b[p * (dims.n as Int) + col]
            p += 1
        }
        c[row * (dims.n as Int) + col] = acc
    }
}

@gpu.kernel
pub fn tiled_shared_matmul(
    a List[Float32],
    b List[Float32],
    inout c List[Float32],
    dims MatMulDims,
) {
    var tile_a = gpu_shared_f32(16)
    var tile_b = gpu_shared_f32(16)
    let lx = gpu_local_id_x()
    let ly = gpu_local_id_y()
    let row = gpu_group_id_y() * 4 + ly
    let col = gpu_group_id_x() * 4 + lx
    tile_a[ly * 4 + lx] = a[row * (dims.k as Int) + lx]
    tile_b[ly * 4 + lx] = b[ly * (dims.n as Int) + col]
    let _ = gpu_barrier()
    var acc Float32 = 0.0 as Float32
    var p = 0
    while p < 4 {
        acc = acc + tile_a[ly * 4 + p] * tile_b[p * 4 + lx]
        p += 1
    }
    c[row * (dims.n as Int) + col] = acc
}

@gpu.kernel("elementwise")
pub fn scale_bias(x List[Float32], bias List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        out[i] = x[i] * (2.0 as Float32) + bias[i]
    }
}

@gpu.kernel("elementwise")
pub fn relu_act(x List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        let v = x[i]
        out[i] = if v > (0.0 as Float32) { v } else { 0.0 as Float32 }
    }
}

@gpu.graph
pub fn mlp_layer(a List[Float32], b List[Float32], bias List[Float32], dims MatMulDims, n UInt32) List[Float32] {
    var mm List[Float32] = list_filled(16, 0.0 as Float32)
    var biased List[Float32] = list_filled(16, 0.0 as Float32)
    var act List[Float32] = list_filled(16, 0.0 as Float32)
    matmul_kernel(a, b, mm, dims)
    scale_bias(mm, bias, biased, n)
    relu_act(biased, act, n)
    act
}
"#;
        let prog = taut_syntax::parse(src).unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        assert_eq!(rep.mir.gpu_graphs.len(), 1);
        let plan = &rep.mir.gpu_graphs[0];
        assert_eq!(plan.nodes.len(), 3);
        assert_eq!(plan.fusions.len(), 1);
        assert_eq!(plan.fusions[0].fused_name, "scale_bias__fused__relu_act");

        let msl = emit_msl(&prog, &rep.mir);
        assert!(msl.contains("threadgroup float tile_a[16];"), "missing MSL shared memory:\n{}", msl);
        assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"), "missing MSL barrier:\n{}", msl);
        assert!(msl.contains("kernel void scale_bias__fused__relu_act("));
        // Real AST fusion must inline `* 2.0f + bias[idx]` rather than hardcoded `a[idx] + b[idx]`!
        assert!(msl.contains("2.0f") && msl.contains("const float tn_fused_tmp ="), "expected AST-inlined MSL fusion:\n{}", msl);

        let wgsl = emit_wgsl(&prog, &rep.mir).unwrap();
        validate_wgsl(&wgsl);
        assert!(wgsl.contains("var<workgroup> tiled_shared_matmul__tile_a: array<f32, 16>;"), "missing WGSL workgroup:\n{}", wgsl);
        assert!(wgsl.contains("workgroupBarrier();"), "missing WGSL barrier:\n{}", wgsl);
        assert!(wgsl.contains("fn scale_bias__fused__relu_act("));
        assert!(wgsl.contains("let tn_fused_tmp: f32 =") && wgsl.contains("select("), "expected real AST-inlined WGSL fusion:\n{}", wgsl);

        let webgpu = emit_webgpu_host_mjs(&prog, &rep.mir).unwrap();
        assert!(webgpu.contains("export async function createTautWebGpu"));
        assert!(webgpu.contains("graph_mlp_layer:") && webgpu.contains("scale_bias__fused__relu_act"));

        // Negative control 1: Divergent `gpu_barrier()` inside thread-dependent branch -> E0842!
        let bad_barrier = r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_div_barrier(inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        let _ = gpu_barrier()
        out[i] = 1.0 as Float32
    }
}
"#;
        let rep_div = taut_verify::check_program(&taut_syntax::parse(bad_barrier).unwrap());
        assert!(
            !rep_div.ok && rep_div.diagnostics.iter().any(|d| d.code == "E0842"),
            "expected E0842 divergent barrier error, got: {:?}",
            rep_div.diagnostics
        );

        // Negative control 2: Data race writing thread-invariant index `out[0]` -> E0843!
        let bad_race = r#"
import std.nn.gpu
@gpu.kernel
pub fn bad_race_write(x List[Float32], inout out List[Float32]) {
    let i = gpu_global_id_x()
    out[0] = x[i]
}
"#;
        let rep_race = taut_verify::check_program(&taut_syntax::parse(bad_race).unwrap());
        assert!(
            !rep_race.ok && rep_race.diagnostics.iter().any(|d| d.code == "E0843"),
            "expected E0843 GPU data race error, got: {:?}",
            rep_race.diagnostics
        );

        // Zero-glue `gpu_embedded_msl()` / `gpu_embedded_wgsl()` compile-time shader inlining
        let emb_src = format!(
            "{}\npub fn get_msl() Text {{ gpu_embedded_msl() }}\npub fn get_wgsl() Text {{ gpu_embedded_wgsl() }}\n",
            src
        );
        let mut emb_prog = taut_syntax::parse(&emb_src).unwrap();
        inline_embedded_gpu_shaders(&mut emb_prog).unwrap();
        let has_inlined_msl = emb_prog.items.iter().any(|it| match it {
            Item::Fn(f) if f.name == "get_msl" => matches!(
                f.body.tail.as_deref().map(|e| &e.kind),
                Some(ExprKind::Str(s)) if s.contains("scale_bias__fused__relu_act")
            ),
            _ => false,
        });
        assert!(has_inlined_msl, "expected gpu_embedded_msl() to inline AST-fused MSL");

        // FP16 (`Float16` -> Metal `half` / WGSL `enable f16;` + `f16`) & BF16 (`BFloat16` -> Metal `bfloat`) shader emission
        let fp16_src = r#"
import std.nn.gpu
@gpu.kernel(workgroup_size = (8, 8, 1))
pub fn fp16_mixed_dot(a List[Float16], b List[BFloat16], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        out[i] = (a[i] as Float32) + (b[i] as Float32)
    }
}
"#;
        let fp16_prog = taut_syntax::parse(fp16_src).unwrap();
        let fp16_rep = taut_verify::check_program(&fp16_prog);
        assert!(fp16_rep.ok, "fp16 kernel verify failed: {:?}", fp16_rep.diagnostics);
        let fp16_msl = emit_msl(&fp16_prog, &fp16_rep.mir);
        assert!(
            fp16_msl.contains("device const half* a") && fp16_msl.contains("device const bfloat* b"),
            "expected native Metal half & bfloat buffers:\n{}",
            fp16_msl
        );
        assert!(emit_wgsl(&fp16_prog, &fp16_rep.mir).unwrap_err().contains("BFloat16"));
        assert!(emit_webgpu_host_mjs(&fp16_prog, &fp16_rep.mir).is_err());

        for source in [
            "type Weight = BFloat16\n@gpu.kernel\npub fn copy(inout out List[Weight]) { let i = gpu_global_id_x(); out[i] = i as BFloat16 }",
            "@gpu.struct\npub record Pair { a BFloat16, b BFloat16 }\n@gpu.kernel\npub fn read(xs List[Pair]) {}",
            "@gpu.kernel\npub fn narrow(inout out List[Float32]) { let i = gpu_global_id_x(); out[i] = (i as BFloat16) as Float32 }",
        ] {
            let prog = taut_syntax::parse(source).unwrap();
            let mir = taut_verify::check_program(&prog).mir;
            assert!(emit_wgsl(&prog, &mir).unwrap_err().contains("2-byte BFloat16"));
            let mut embedded = taut_syntax::parse(&format!("{source}\npub fn get_shader() Text {{ gpu_embedded_wgsl() }}")).unwrap();
            assert!(inline_embedded_gpu_shaders(&mut embedded).unwrap_err().contains("BFloat16"));
        }
        let half_only = taut_syntax::parse(&fp16_src.replace("BFloat16", "Float16")).unwrap();
        let source = emit_wgsl(&half_only, &taut_verify::check_program(&half_only).mir).unwrap();
        assert!(source.contains("enable f16;") && source.contains("array<f16>"));

        // J3: `gpu_shared_f16` (`threadgroup half` / `var<workgroup> array<f16>`) + GPU math (`gpu_rsqrt`, `gpu_exp`) + 3-stage `@gpu.graph` fusion!
        let j3_src = r#"
import std.nn.gpu
@gpu.kernel
pub fn tiled_f16_norm(x List[Float16], inout out List[Float16], n UInt32) {
    var tile = gpu_shared_f16(16)
    let tid = gpu_global_id_x()
    let lx = gpu_local_id_x()
    if lx < 16 {
        tile[lx] = x[tid]
    }
    let _ = gpu_barrier()
    if tid < (n as Int) {
        let v Float32 = (tile[lx] as Float32) * gpu_rsqrt(4.0 as Float32)
        out[tid] = (v / ((1.0 as Float32) + gpu_exp(-v))) as Float16
    }
}

@gpu.kernel("elementwise")
pub fn st_scale(x List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        out[i] = x[i] * (2.0 as Float32)
    }
}

@gpu.kernel("elementwise")
pub fn st_bias(x List[Float32], b List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        out[i] = x[i] + b[i]
    }
}

@gpu.kernel("elementwise")
pub fn st_silu(x List[Float32], inout out List[Float32], n UInt32) {
    let i = gpu_global_id_x()
    if i < (n as Int) {
        let v = x[i]
        out[i] = v / ((1.0 as Float32) + gpu_exp(-v))
    }
}

@gpu.graph
pub fn three_stage_chain(x List[Float32], b List[Float32], n UInt32) List[Float32] {
    var t1 List[Float32] = list_filled(16, 0.0 as Float32)
    var t2 List[Float32] = list_filled(16, 0.0 as Float32)
    var out List[Float32] = list_filled(16, 0.0 as Float32)
    st_scale(x, t1, n)
    st_bias(t1, b, t2, n)
    st_silu(t2, out, n)
    out
}
"#;
        let j3_prog = taut_syntax::parse(j3_src).unwrap();
        let j3_rep = taut_verify::check_program(&j3_prog);
        assert!(j3_rep.ok, "J3 GPU verify failed: {:?}", j3_rep.diagnostics);
        assert_eq!(j3_rep.mir.gpu_graphs.len(), 1);
        assert_eq!(j3_rep.mir.gpu_graphs[0].fusions.len(), 1);
        assert_eq!(
            j3_rep.mir.gpu_graphs[0].fusions[0].fused_name,
            "st_scale__fused__st_bias__fused__st_silu"
        );
        let j3_msl = emit_msl(&j3_prog, &j3_rep.mir);
        assert!(
            j3_msl.contains("threadgroup half tile[16];")
                && j3_msl.contains("rsqrt(")
                && j3_msl.contains("kernel void st_scale__fused__st_bias__fused__st_silu(")
                && j3_msl.contains("tn_fused_tmp_0")
                && j3_msl.contains("tn_fused_tmp_1"),
            "expected J3 MSL shared_f16 + rsqrt + 3-stage fusion:\n{}",
            j3_msl
        );
        let j3_wgsl = emit_wgsl(&j3_prog, &j3_rep.mir).unwrap();
        assert!(
            j3_wgsl.contains("enable f16;")
                && j3_wgsl.contains("array<f16, 16>")
                && j3_wgsl.contains("inverseSqrt(")
                && j3_wgsl.contains("fn st_scale__fused__st_bias__fused__st_silu("),
            "expected J3 WGSL enable f16 + array<f16, 16> + inverseSqrt + 3-stage fusion:\n{}",
            j3_wgsl
        );
    }

    #[test]
    fn emits_cuda_spirv_glsl_and_metal_simdgroup_mma_kernels() {
        let src = r#"
import std.nn.gpu
@gpu.kernel(simdgroup_mma = true)
pub fn mma_tile_f16(x List[Float16], inout out List[Float16], n UInt32) {
    var tile = gpu_shared_f16(16)
    let tid = gpu_global_id_x()
    let lx = gpu_local_id_x()
    if lx < 16 {
        tile[lx] = x[tid]
    }
    let _ = gpu_barrier()
    if tid < (n as Int) {
        let v Float32 = (tile[lx] as Float32) * gpu_rsqrt(4.0 as Float32)
        out[tid] = (v / ((1.0 as Float32) + gpu_exp(-v))) as Float16
    }
}
"#;
        let prog = taut_syntax::parse(src).unwrap();
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "MMA kernel verify failed: {:?}", rep.diagnostics);

        let msl = emit_msl(&prog, &rep.mir);
        assert!(
            msl.contains("#include <metal_simdgroup_matrix>")
                && msl.contains("simdgroup_half8x8")
                && msl.contains("simdgroup_multiply_accumulate"),
            "expected Metal simdgroup_matrix MMA helper in MSL:\n{}",
            msl
        );

        let cuda = emit_cuda(&prog, &rep.mir);
        assert!(
            cuda.contains("#include <cuda_fp16.h>")
                && cuda.contains("#include <mma.h>")
                && cuda.contains("wmma::mma_sync")
                && cuda.contains("extern \"C\" __global__ void mma_tile_f16(")
                && cuda.contains("__shared__ __half tile[16];")
                && cuda.contains("__syncthreads();"),
            "expected NVIDIA CUDA C++/WMMA kernel output:\n{}",
            cuda
        );

        let glsl = emit_spirv_glsl(&prog, &rep.mir);
        assert!(
            glsl.contains("#version 460")
                && glsl.contains("GL_EXT_shader_explicit_arithmetic_types_float16")
                && glsl.contains("shared float16_t tile[16];")
                && glsl.contains("barrier();")
                && glsl.contains("inversesqrt("),
            "expected Vulkan 1.3 GLSL/SPIR-V compute kernel output:\n{}",
            glsl
        );

        let mma_src = r#"
import std.nn.gpu
@gpu.kernel
pub fn k_test_mma(a List[Float32], b List[Float16], inout out List[Float32], n UInt32) {
    var sa = gpu_shared_f16(64)
    var sb = gpu_shared_f16(64)
    var sc = gpu_shared_f32(64)
    let tid = gpu_local_id_x()
    if tid < 64 {
        sa[tid] = a[tid] as Float16
        sb[tid] = b[tid]
    }
    let _ = gpu_barrier()
    let _ = gpu_mma_zero(0)
    let _ = gpu_mma_load_a(0, sa, 0, 8, 0)
    let _ = gpu_mma_load_b(0, b, 0, 8, 1)
    let _ = gpu_mma_mad(0, 0, 0)
    let _ = gpu_mma_store_sh(0, sc, 0, 8)
    let _ = gpu_simd_barrier()
    let _ = gpu_mma_load_c(0, sc, 0, 8)
    let _ = gpu_mma_store_sh(0, sc, 0, 8)
    let _ = gpu_barrier()
    let _h = gpu_u16_bits_to_f16(15360)
    let gid = gpu_group_id_x() * 64 + tid
    if gid < (n as Int) && tid < 64 {
        out[gid] = sc[tid]
    }
}
"#;
        let mma_prog = taut_syntax::parse(mma_src).unwrap();
        let mma_rep = taut_verify::check_program(&mma_prog);
        assert!(mma_rep.ok, "MMA intrinsic kernel failed: {:?}", mma_rep.diagnostics);
        let mma_msl = emit_msl(&mma_prog, &mma_rep.mir);
        assert!(
            mma_msl.contains("#include <metal_simdgroup_matrix>")
                && mma_msl.contains("simdgroup_float8x8 _tn_mma_c[16];")
                && mma_msl.contains("simdgroup_load(_tn_mma_a[0], &(sa[0]), (ulong)(8), ulong2(0, 0), (0 != 0));")
                && mma_msl.contains("simdgroup_load(_tn_mma_b[0], &(b[0]), (ulong)(8), ulong2(0, 0), (1 != 0));")
                && mma_msl.contains("simdgroup_multiply_accumulate(_tn_mma_c[0], _tn_mma_a[0], _tn_mma_b[0], _tn_mma_c[0]);")
                && mma_msl.contains("simdgroup_store(_tn_mma_c[0], &(sc[0]), (ulong)(8));")
                && mma_msl.contains("simdgroup_barrier(mem_flags::mem_threadgroup);")
                && mma_msl.contains("simdgroup_load(_tn_mma_c[0], &(sc[0]), (ulong)(8));")
                && mma_msl.contains("as_type<half>((ushort)(15360))"),
            "expected hardware MMA intrinsics in MSL:\n{}",
            mma_msl
        );

        let err = emit_stablehlo(&prog, &rep.mir).unwrap_err();
        assert!(err.contains("mma_tile_f16"), "{err}");
    }

    #[test]
    fn preserves_block_expr_statements_shadowing_and_mutations_across_backends() {
        let src = r#"
import std.nn.gpu
@gpu.kernel
pub fn shadow_block_barrier(inout out List[Float32]) {
    let lane = gpu_local_id_x() as Int
    let v Int = {
        let lane = 0
        lane
    }
    if v == 0 {
        let _ = gpu_barrier()
    }
    out[gpu_global_id_x()] = (v + lane) as Float32
}

@gpu.kernel
pub fn block_outer_mutation(inout out List[Float32]) {
    var x = 0
    let v Int = {
        x = 7
        x
    }
    let y Int = x + {
        x = 1
        x
    }
    out[gpu_global_id_x()] = (v + y + x) as Float32
}

@gpu.kernel
pub fn control_flow_exprs(flag UInt32, inout out List[Float32]) {
    var acc = 0
    let chosen Int = if flag == (0 as UInt32) {
        let tmp = 10
        acc = tmp
        tmp
    } else if flag == (1 as UInt32) {
        let tmp = 20
        acc = tmp
        tmp
    } else {
        30
    }
    let mval Int = match flag as Int {
        0 => {
            let k = 3
            k
        }
        _ => {
            let k = 4
            k
        }
    }
    for j in 0..3 {
        acc += j
    }
    if flag == (0 as UInt32) {
        acc += 1
    } else if flag == (1 as UInt32) {
        acc += 2
    } else {
        acc += 3
    }
    let cond_ok = (flag == (0 as UInt32)) && {
        acc += 5
        true
    }
    if cond_ok {
        acc += 1
    }
    out[gpu_global_id_x()] = (chosen + mval + acc) as Float32
}
"#;
        let prog = taut_syntax::parse(src).expect("parse shader block expr tests");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);
        assert!(
            rep.proofs
                .iter()
                .any(|p| p.obligation.contains("shadow_block_barrier") && p.obligation.contains("barrier-uniformity")),
            "expected uniform barrier proof for shadow_block_barrier, got: {:?}",
            rep.proofs
        );

        let msl = emit_msl(&prog, &rep.mir);
        // 1. shadow_block_barrier MUST NOT drop `let lane = 0` or bind `v = lane`!
        assert!(
            !msl.contains("const int v = lane;"),
            "MSL dropped inner block shadow and read outer `lane`:\n{}",
            msl
        );
        assert!(
            msl.contains("const int lane__s1 = 0;")
                && msl.contains("tn_blk_0 = lane__s1;")
                && msl.contains("const int v = tn_blk_0;")
                && msl.contains("((float)((v + lane)))"),
            "expected scoped block shadow temp in MSL:\n{}",
            msl
        );
        // 2. block_outer_mutation MUST emit `x = 7;` AND snapshot `x` before `x = 1;`!
        assert!(
            msl.contains("x = 7;")
                && msl.contains("const int tn_lhs_")
                && msl.contains("x = 1;"),
            "expected outer mutation and LHS snapshot in MSL:\n{}",
            msl
        );
        // 3. control_flow_exprs MUST preserve if/else-if/match/for/short-circuit statements!
        assert!(
            msl.contains("const int tmp = 10;")
                && msl.contains("const int tmp = 20;")
                && msl.contains("const int k = 3;")
                && msl.contains("const int k = 4;")
                && msl.contains("} else if (")
                && msl.contains("for (int j = 0;")
                && msl.contains("bool tn_sc_")
                && msl.contains("acc += 5;"),
            "expected all statement-bearing control flow preserved in MSL:\n{}",
            msl
        );

        let wgsl = emit_wgsl(&prog, &rep.mir).unwrap();
        assert!(
            !wgsl.contains("let v: i32 = lane;"),
            "WGSL dropped inner block shadow and read outer `lane`:\n{}",
            wgsl
        );
        assert!(
            wgsl.contains("let lane__s1 = 0;")
                && wgsl.contains("tn_blk_0 = lane__s1;")
                && wgsl.contains("let v: i32 = tn_blk_0;")
                && wgsl.contains("f32((v + lane))"),
            "expected scoped block shadow temp in WGSL:\n{}",
            wgsl
        );
        assert!(
            wgsl.contains("x = 7;")
                && wgsl.contains("let tn_lhs_")
                && wgsl.contains("x = 1;"),
            "expected outer mutation and LHS snapshot in WGSL:\n{}",
            wgsl
        );
        assert!(
            wgsl.contains("let tmp = 10;")
                && wgsl.contains("let tmp = 20;")
                && wgsl.contains("let k = 3;")
                && wgsl.contains("let k = 4;")
                && wgsl.contains("} else if (")
                && wgsl.contains("for (var j: i32 = 0;")
                && wgsl.contains("var tn_sc_")
                && wgsl.contains("acc += 5;"),
            "expected all statement-bearing control flow preserved in WGSL:\n{}",
            wgsl
        );

        let cuda = emit_cuda(&prog, &rep.mir);
        assert!(
            cuda.contains("const int lane__s1 = 0;") && cuda.contains("x = 7;"),
            "expected CUDA backend to preserve block statements:\n{}",
            cuda
        );
        let glsl = emit_spirv_glsl(&prog, &rep.mir);
        assert!(
            glsl.contains("const int lane__s1 = 0;") && glsl.contains("x = 7;"),
            "expected SPIR-V GLSL backend to preserve block statements:\n{}",
            glsl
        );
    }

    #[test]
    fn wgsl_supports_subword_unpacking_subgroups_workgroup_size_and_reserved_words() {
        let src = r#"
import std.nn.gpu
@gpu.kernel(workgroup_size = (128, 1, 1))
pub fn k_subword_subgroup_demo(
    w_u8 List[UInt8],
    w_u16 List[UInt16],
    inout out List[Float32],
    n Int,
) {
    let row = gpu_group_id_x() * 4 + gpu_simdgroup_id()
    let lane = gpu_lane_id()
    let patch = (w_u8[lane] as Int) + (w_u16[lane] as Int)
    let sum = gpu_simd_sum(patch as Float32)
    if row < n && lane == 0 {
        out[row] = sum
    }
}
"#;
        let prog = taut_syntax::parse(src).expect("parse wgsl subword/subgroup kernel");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "verify failed: {:?}", rep.diagnostics);

        let wgsl = emit_wgsl(&prog, &rep.mir).expect("emit wgsl");
        assert!(
            wgsl.contains("enable subgroups;"),
            "expected `enable subgroups;` in WGSL:\n{}",
            wgsl
        );
        assert!(
            wgsl.contains("@workgroup_size(128, 1, 1)"),
            "expected `@workgroup_size(128, 1, 1)` from `@gpu.kernel(workgroup_size = ...)`: \n{}",
            wgsl
        );
        assert!(
            wgsl.contains("@builtin(subgroup_invocation_id)")
                && wgsl.contains("@builtin(subgroup_id)")
                && wgsl.contains("subgroupAdd("),
            "expected hardware subgroup builtins & subgroupAdd in WGSL:\n{}",
            wgsl
        );
        assert!(
            wgsl.contains("var<storage, read> k_subword_subgroup_demo__w_u8: array<u32>;")
                && wgsl.contains("var<storage, read> k_subword_subgroup_demo__w_u16: array<u32>;")
                && wgsl.contains("& 0xffu")
                && wgsl.contains("& 0xffffu"),
            "expected automatic UInt8/UInt16 packed array<u32> unpacking in WGSL:\n{}",
            wgsl
        );
        assert!(
            wgsl.contains("let patch__s") && !wgsl.contains("let patch ="),
            "expected WGSL reserved word `patch` to be escaped:\n{}",
            wgsl
        );
    }

    #[test]
    fn std_ai_single_source_kernels_emit_valid_msl_cuda_and_wgsl() {
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let kpath = repo_root.join("std/ai/kernels.taut");
        let prog = taut_syntax::load_program_with_imports(&kpath).expect("load std/ai/kernels.taut");
        let rep = taut_verify::check_program(&prog);
        assert!(rep.ok, "std/ai/kernels.taut verify failed: {:?}", rep.diagnostics);

        let msl = emit_msl(&prog, &rep.mir);
        assert!(msl.contains("kernel void k_q4_0_gemv(") && msl.contains("kernel void k_moe_topk_router("));
        assert!(msl.contains("kernel void k_q4_0_gemv_qkv(") && msl.contains("kernel void k_q8_0_gemv_qkv("));
        assert!(msl.contains("kernel void k_q4_0_gate_up_swiglu(") && msl.contains("kernel void k_q8_0_gate_up_swiglu("));
        assert!(msl.contains("kernel void k_rope_gqa_decode(") && msl.contains("kernel void k_q4_0_gemm_small_b("));
        assert!(msl.contains("kernel void k_q4_0_gemm_batch_mma(") && msl.contains("kernel void k_q4_1_gemm_batch_mma("));
        assert!(msl.contains("simdgroup_multiply_accumulate"));

        let cuda = emit_cuda(&prog, &rep.mir);
        assert!(cuda.contains("extern \"C\" __global__ void k_q4_0_gemv("));
        assert!(cuda.contains("extern \"C\" __global__ void k_q4_0_gemv_qkv("));
        assert!(cuda.contains("extern \"C\" __global__ void k_q4_0_gate_up_swiglu("));
        assert!(cuda.contains("extern \"C\" __global__ void k_rope_gqa_decode("));
        assert!(cuda.contains("extern \"C\" __global__ void k_q4_0_gemm_small_b("));
        assert!(cuda.contains("extern \"C\" __global__ void k_q8_0_gemm_small_b("));
        assert!(cuda.contains("extern \"C\" __global__ void k_moe_topk_router("));
        assert!(cuda.contains("extern \"C\" __global__ void k_gqa_attn("));
        assert!(cuda.contains("extern \"C\" __global__ void k_rope_kv_write("));
        assert!(cuda.contains("taut_simd_sum(") && cuda.contains("taut_u16_bits_to_f32(") && cuda.contains("taut_dp4a("));
        assert!(cuda.contains("cvt.f32.f16") && cuda.contains("cvt.rn.f16.f32"));
        assert!(
            !cuda.contains("threadgroup_barrier")
                && !cuda.contains("as_type<half>")
                && !cuda.contains("const half ")
                && !cuda.contains("((half)("),
            "leaked Metal token in CUDA output"
        );

        let wgsl = emit_wgsl(&prog, &rep.mir).expect("emit wgsl for std/ai/kernels.taut");
        assert!(wgsl.contains("enable subgroups;"));
        assert!(wgsl.contains("fn k_q4_0_gemv(") && wgsl.contains("fn k_moe_topk_router("));
        assert!(wgsl.contains("fn k_rope_gqa_decode(") && wgsl.contains("fn k_q4_0_gemm_small_b("));
    }
}
