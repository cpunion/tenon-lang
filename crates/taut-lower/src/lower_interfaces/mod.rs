//! Shared pre-codegen lowering pass for Interfaces, Methods, Static Monomorphization, and `dyn` Vtables.
//!
//! Runs identically before BOTH Cranelift JIT and LLVM 22 AOT so both backends share
//! 100% identical semantics for:
//! - Inherent methods (`impl Type { ... }` -> direct static functions `__m__Type__method`)
//! - Interface implementations (`impl Iface for Type { ... }` + default methods -> `__i__Type__Iface__method`)
//! - Static generic dispatch (`fn f[T Tool](t T)`, `decode[Order](raw)`, `opt.unwrap_or(...)` -> true monomorphization)
//! - Dynamic dispatch (`dyn Iface` -> Perceus 2-field fat object `(data, vtable_ptr)` with `__box_dyn` coercion)

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use taut_syntax::*;

#[derive(Debug, Clone)]
pub struct VtableSpec {
    pub sym_name: String,
    pub interface: String,
    pub target_type: String,
    pub fn_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DynMethodLayout {
    pub name: String,
    pub slot_idx: usize,
    pub is_inout_self: bool,
    pub params_inout: Vec<bool>,  // excludes `self`
    pub param_tys: Vec<TypeExpr>, // excludes `self`
    pub ret_ty: Option<TypeExpr>,
    pub returns_rc: bool,
}

#[derive(Debug, Clone)]
pub struct DynInterfaceLayout {
    pub name: String,
    pub methods: Vec<DynMethodLayout>,
}

#[derive(Debug, Clone)]
pub struct DropSpec {
    pub target_type: String,
    pub fn_name: String,
    pub is_inout_self: bool,
}

#[derive(Debug, Clone)]
pub struct PreparedProgram {
    pub program: Program,
    pub vtables: Vec<VtableSpec>,
    pub dyn_interfaces: BTreeMap<String, DynInterfaceLayout>,
    pub drop_impls: Vec<DropSpec>,
    pub c_callbacks: BTreeSet<String>,
}

fn named_ty(name: &str) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args: Vec::new(),
        span: Span::default(),
    }
}

fn generic_ty(name: &str, args: Vec<TypeExpr>) -> TypeExpr {
    TypeExpr::Named {
        name: name.to_string(),
        version: None,
        args,
        span: Span::default(),
    }
}

fn type_head_name(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { name, .. } => name.clone(),
        TypeExpr::Dyn { interface, .. } => format!("dyn {}", interface),
        TypeExpr::Tuple(_, _) => "Tuple".into(),
        TypeExpr::Fn { .. } => "Fn".into(),
        TypeExpr::Array { .. } => "Array".into(),
    }
}

fn mangle_ty(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named { name, args, .. } => {
            if args.is_empty() {
                name.clone()
            } else {
                let parts: Vec<String> = args.iter().map(mangle_ty).collect();
                format!("{}__{}", name, parts.join("_"))
            }
        }
        TypeExpr::Dyn { interface, .. } => format!("dyn_{}", interface),
        TypeExpr::Tuple(es, _) => {
            let parts: Vec<String> = es.iter().map(mangle_ty).collect();
            format!("tup_{}", parts.join("_"))
        }
        TypeExpr::Fn { params, ret, .. } => {
            let parts: Vec<String> = params.iter().map(mangle_ty).collect();
            let r = ret
                .as_ref()
                .map(|t| mangle_ty(t))
                .unwrap_or_else(|| "Unit".into());
            format!("fn_{}__to_{}", parts.join("_"), r)
        }
        TypeExpr::Array { elem, len, .. } => {
            format!("arr_{}_{}", mangle_ty(elem), len)
        }
    }
}

fn subst_type(ty: &TypeExpr, subst: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    match ty {
        TypeExpr::Named {
            name,
            version,
            args,
            span,
        } => {
            if args.is_empty() {
                if let Some(rep) = subst.get(name) {
                    return rep.clone();
                }
                if let Some((head, assoc)) = name.split_once('.') {
                    if let Some(TypeExpr::Named {
                        name: hname,
                        args: hargs,
                        ..
                    }) = subst.get(head)
                    {
                        if hargs.is_empty() {
                            return TypeExpr::Named {
                                name: format!("{hname}.{assoc}"),
                                version: None,
                                args: Vec::new(),
                                span: *span,
                            };
                        }
                    }
                }
            }
            TypeExpr::Named {
                name: name.clone(),
                version: version.clone(),
                args: args.iter().map(|a| subst_type(a, subst)).collect(),
                span: *span,
            }
        }
        TypeExpr::Dyn {
            interface,
            args,
            span,
        } => TypeExpr::Dyn {
            interface: interface.clone(),
            args: args.iter().map(|a| subst_type(a, subst)).collect(),
            span: *span,
        },
        TypeExpr::Tuple(es, span) => TypeExpr::Tuple(
            es.iter().map(|e| subst_type(e, subst)).collect(),
            *span,
        ),
        TypeExpr::Fn { params, ret, span } => TypeExpr::Fn {
            params: params.iter().map(|p| subst_type(p, subst)).collect(),
            ret: ret.as_ref().map(|r| Box::new(subst_type(r, subst))),
            span: *span,
        },
        TypeExpr::Array { elem, len, span } => TypeExpr::Array {
            elem: Box::new(subst_type(elem, subst)),
            len: *len,
            span: *span,
        },
    }
}

fn subst_expr_types(expr: &Expr, subst: &BTreeMap<String, TypeExpr>) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Field { target, field } => {
            // Rewrite static generic calls `T.from_json(v)` -> `Concrete.from_json(v)`
            let new_target = if let ExprKind::Ident(s) = &target.kind {
                if let Some(rep) = subst.get(s) {
                    Box::new(Expr {
                        kind: ExprKind::Ident(type_head_name(rep)),
                        span: target.span,
                    })
                } else {
                    Box::new(subst_expr_types(target, subst))
                }
            } else {
                Box::new(subst_expr_types(target, subst))
            };
            ExprKind::Field {
                target: new_target,
                field: field.clone(),
            }
        }
        ExprKind::GenericInst { expr: inner, type_args } => ExprKind::GenericInst {
            expr: Box::new(subst_expr_types(inner, subst)),
            type_args: type_args.iter().map(|t| subst_type(t, subst)).collect(),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(subst_expr_types(callee, subst)),
            args: args
                .iter()
                .map(|a| CallArg {
                    name: a.name.clone(),
                    value: subst_expr_types(&a.value, subst),
                })
                .collect(),
        },
        ExprKind::Binary { op, left, right } => ExprKind::Binary {
            op: *op,
            left: Box::new(subst_expr_types(left, subst)),
            right: Box::new(subst_expr_types(right, subst)),
        },
        ExprKind::Unary { op, expr: inner } => ExprKind::Unary {
            op: *op,
            expr: Box::new(subst_expr_types(inner, subst)),
        },
        ExprKind::Index { target, index } => ExprKind::Index {
            target: Box::new(subst_expr_types(target, subst)),
            index: Box::new(subst_expr_types(index, subst)),
        },
        ExprKind::RecordLit {
            name,
            version,
            fields,
        } => {
            let new_name = subst
                .get(name)
                .map(type_head_name)
                .unwrap_or_else(|| name.clone());
            ExprKind::RecordLit {
                name: new_name,
                version: version.clone(),
                fields: fields
                    .iter()
                    .map(|(k, v)| (k.clone(), subst_expr_types(v, subst)))
                    .collect(),
            }
        }
        ExprKind::Tuple(es) => ExprKind::Tuple(es.iter().map(|e| subst_expr_types(e, subst)).collect()),
        ExprKind::TupleIndex { target, index } => ExprKind::TupleIndex {
            target: Box::new(subst_expr_types(target, subst)),
            index: *index,
        },
        ExprKind::Try(inner) => ExprKind::Try(Box::new(subst_expr_types(inner, subst))),
        ExprKind::Range { start, end } => ExprKind::Range {
            start: Box::new(subst_expr_types(start, subst)),
            end: Box::new(subst_expr_types(end, subst)),
        },
        ExprKind::Lambda {
            params,
            ret_ty,
            body,
        } => ExprKind::Lambda {
            params: params
                .iter()
                .map(|p| LambdaParam {
                    name: p.name.clone(),
                    ty: p.ty.as_ref().map(|t| subst_type(t, subst)),
                    span: p.span,
                })
                .collect(),
            ret_ty: ret_ty.as_ref().map(|t| subst_type(t, subst)),
            body: Box::new(subst_expr_types(body, subst)),
        },
        ExprKind::List(es) => ExprKind::List(es.iter().map(|e| subst_expr_types(e, subst)).collect()),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => ExprKind::If {
            cond: Box::new(subst_expr_types(cond, subst)),
            then_block: subst_block_types(then_block, subst),
            else_branch: else_branch
                .as_ref()
                .map(|e| Box::new(subst_expr_types(e, subst))),
        },
        ExprKind::Match { scrutinee, arms } => ExprKind::Match {
            scrutinee: Box::new(subst_expr_types(scrutinee, subst)),
            arms: arms
                .iter()
                .map(|a| MatchArm {
                    patterns: a.patterns.clone(),
                    guard: a.guard.as_ref().map(|g| subst_expr_types(g, subst)),
                    body: subst_expr_types(&a.body, subst),
                    span: a.span,
                })
                .collect(),
        },
        ExprKind::Block(b) => ExprKind::Block(subst_block_types(b, subst)),
        ExprKind::Unsafe(b) => ExprKind::Unsafe(subst_block_types(b, subst)),
        ExprKind::Comptime(b) => ExprKind::Comptime(subst_block_types(b, subst)),
        ExprKind::ComptimeIf {
            cond,
            then_block,
            else_branch,
        } => ExprKind::ComptimeIf {
            cond: Box::new(subst_expr_types(cond, subst)),
            then_block: subst_block_types(then_block, subst),
            else_branch: else_branch
                .as_ref()
                .map(|e| Box::new(subst_expr_types(e, subst))),
        },
        ExprKind::ComptimeFor {
            binding,
            iter,
            body,
        } => ExprKind::ComptimeFor {
            binding: binding.clone(),
            iter: Box::new(subst_expr_types(iter, subst)),
            body: subst_block_types(body, subst),
        },
        ExprKind::MacroCall { name, args } => ExprKind::MacroCall {
            name: name.clone(),
            args: args.iter().map(|a| subst_expr_types(a, subst)).collect(),
        },
        ExprKind::Ident(s) => {
            if let Some(rep) = subst.get(s) {
                ExprKind::Ident(type_head_name(rep))
            } else {
                ExprKind::Ident(s.clone())
            }
        }
        ExprKind::Cast { expr: inner, ty } => ExprKind::Cast {
            expr: Box::new(subst_expr_types(inner, subst)),
            ty: subst_type(ty, subst),
        },
        ExprKind::TryCast { expr: inner, ty } => ExprKind::TryCast {
            expr: Box::new(subst_expr_types(inner, subst)),
            ty: subst_type(ty, subst),
        },
        ExprKind::ArrayRepeat { value, len } => ExprKind::ArrayRepeat {
            value: Box::new(subst_expr_types(value, subst)),
            len: *len,
        },
        ExprKind::Await(inner) => ExprKind::Await(Box::new(subst_expr_types(inner, subst))),
        ExprKind::Old(inner) => ExprKind::Old(Box::new(subst_expr_types(inner, subst))),
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

fn subst_block_types(blk: &Block, subst: &BTreeMap<String, TypeExpr>) -> Block {
    Block {
        stmts: blk
            .stmts
            .iter()
            .map(|s| match s {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    is_mut,
                    span,
                } => Stmt::Let {
                    name: name.clone(),
                    ty: ty.as_ref().map(|t| subst_type(t, subst)),
                    value: subst_expr_types(value, subst),
                    is_mut: *is_mut,
                    span: *span,
                },
                Stmt::LetTuple {
                    names,
                    ty,
                    value,
                    is_mut,
                    span,
                } => Stmt::LetTuple {
                    names: names.clone(),
                    ty: ty.as_ref().map(|t| subst_type(t, subst)),
                    value: subst_expr_types(value, subst),
                    is_mut: *is_mut,
                    span: *span,
                },
                Stmt::For {
                    binding,
                    iter,
                    body,
                    span,
                } => Stmt::For {
                    binding: binding.clone(),
                    iter: subst_expr_types(iter, subst),
                    body: subst_block_types(body, subst),
                    span: *span,
                },
                Stmt::Assign {
                    target,
                    op,
                    value,
                    span,
                } => Stmt::Assign {
                    target: subst_expr_types(target, subst),
                    op: *op,
                    value: subst_expr_types(value, subst),
                    span: *span,
                },
                Stmt::Return { value, span } => Stmt::Return {
                    value: value.as_ref().map(|e| subst_expr_types(e, subst)),
                    span: *span,
                },
                Stmt::Assert { cond, span } => Stmt::Assert {
                    cond: subst_expr_types(cond, subst),
                    span: *span,
                },
                Stmt::Mutate { target, body, span } => Stmt::Mutate {
                    target: target.clone(),
                    body: subst_block_types(body, subst),
                    span: *span,
                },
                Stmt::Phase { target, body, span } => Stmt::Phase {
                    target: target.clone(),
                    body: subst_block_types(body, subst),
                    span: *span,
                },
                Stmt::Defer { body, span } => Stmt::Defer {
                    body: subst_block_types(body, subst),
                    span: *span,
                },
                Stmt::Ghost { body, span } => Stmt::Ghost {
                    body: subst_block_types(body, subst),
                    span: *span,
                },
                Stmt::While {
                    cond,
                    invariants,
                    decreases,
                    body,
                    span,
                } => Stmt::While {
                    cond: subst_expr_types(cond, subst),
                    invariants: invariants
                        .iter()
                        .map(|e| subst_expr_types(e, subst))
                        .collect(),
                    decreases: decreases.as_ref().map(|e| subst_expr_types(e, subst)),
                    body: subst_block_types(body, subst),
                    span: *span,
                },
                Stmt::Expr {
                    expr,
                    is_discard,
                    span,
                } => Stmt::Expr {
                    expr: subst_expr_types(expr, subst),
                    is_discard: *is_discard,
                    span: *span,
                },
                other => other.clone(),
            })
            .collect(),
        tail: blk
            .tail
            .as_ref()
            .map(|t| Box::new(subst_expr_types(t, subst))),
        span: blk.span,
    }
}

fn subst_fn_types(f: &FnDecl, subst: &BTreeMap<String, TypeExpr>) -> FnDecl {
    let mut out = f.clone();
    for p in &mut out.params {
        p.ty = subst_type(&p.ty, subst);
        if let Some(def) = &mut p.default {
            *def = subst_expr_types(def, subst);
        }
    }
    if let Some(rt) = &out.ret_ty {
        out.ret_ty = Some(subst_type(rt, subst));
    }
    out.body = subst_block_types(&f.body, subst);
    out
}

struct LowerCtx {
    alias_bases: BTreeMap<String, TypeExpr>,
    type_aliases: BTreeMap<String, TypeAliasDecl>,
    ghost_fns: BTreeSet<String>,
    ghost_fields: BTreeMap<String, BTreeSet<String>>,
    ghost_only_field_names: BTreeSet<String>,
    erased_ghost_locals: BTreeSet<String>,
    infallible_casts: BTreeSet<usize>,
    orig_program: Program,
    records: BTreeMap<String, RecordDecl>,
    generic_records: BTreeMap<String, RecordDecl>,
    mono_records: Vec<RecordDecl>,
    enums: BTreeMap<String, EnumDecl>,
    generic_enums: BTreeMap<String, EnumDecl>,
    mono_enums: Vec<EnumDecl>,
    /// Tracks `(base_type_name, resolved_type_args, mono_type_name)` for monomorphized generic records/enums.
    mono_type_origins: Vec<(String, Vec<TypeExpr>, String)>,
    enum_names: BTreeSet<String>,
    enum_variants: BTreeMap<String, (String, Vec<TypeExpr>)>,
    unions: BTreeMap<String, UnionDecl>,
    bitfields: BTreeMap<String, BitfieldLayout>,
    extern_fns: BTreeMap<String, ExternFnDecl>,
    consts: BTreeMap<String, (TypeExpr, Expr)>,
    layout: LayoutEngine,
    defer_stack: Vec<Vec<Block>>,
    interfaces: BTreeMap<String, InterfaceDecl>,
    /// Inherent methods: `(TypeName, method_name) -> Vec<mangled_fn_name>` (1 entry if not overloaded)
    inherent_methods: BTreeMap<(String, String), Vec<String>>,
    /// Interface impl methods: `(TypeName, method_name) -> Vec<(IfaceName, mangled_fn_name)>`
    impl_methods: BTreeMap<(String, String), Vec<(String, String)>>,
    /// Associated type bindings: `(TypeName, assoc_name) -> (impl_type_params, raw_assoc_ty)`
    impl_assoc_types: BTreeMap<(String, String), (Vec<String>, TypeExpr)>,
    /// Exact `(IfaceName, TypeName) -> vtable_sym_name`
    vtable_syms: BTreeMap<(String, String), String>,
    /// Top-level function overload groups: `orig_name -> Vec<lowered_name>` (unmangled if len == 1)
    fn_overloads: BTreeMap<String, Vec<String>>,
    /// Generic function templates (not emitted directly; monomorphized on demand)
    generic_templates: BTreeMap<String, FnDecl>,
    /// Concrete function signatures (including flattened methods & monomorphized copies)
    fn_sigs: BTreeMap<String, FnDecl>,
    /// Monomorphized queue & deduplication set
    mono_emitted: BTreeSet<String>,
    mono_queue: VecDeque<FnDecl>,
    /// Lifted top-level closure functions synthesized during lowering
    lifted_closures: Vec<FnDecl>,
    /// Top-level function names converted to C ABI function pointers via `c_fn_ptr(f)`.
    c_callbacks: BTreeSet<String>,
    /// Counter for unique synthetic temporary / closure names
    next_tmp_id: usize,
    /// Interface dynamic layouts
    dyn_interfaces: BTreeMap<String, DynInterfaceLayout>,
    /// Comptime & reflection context for evaluating generic `comptime if` / `comptime for` on monomorphization
    comptime_ctx: ComptimeContext,
    /// Active mutable variables boxed into shared Perceus `Cell[T]` for mutable closure capture
    boxed_cells: BTreeMap<String, TypeExpr>,
    /// Strict per-file visibility metadata (mirrors `taut-verify` for qualified vs unqualified overload resolution)
    file_packages: Vec<u32>,
    file_visibility: Vec<FileVisibility>,
    cur_file_id: u32,
}


mod exprs;
mod stmts;
mod types;
use exprs::{collect_free_vars_expr, find_mutably_captured_vars_in_block, program_uses_refinement_casts};


pub fn prepare_program_for_codegen(program: &Program) -> Result<PreparedProgram, String> {
    prepare_program_for_codegen_with_mir(program, None, |_| Ok(()))
}

pub fn prepare_program_for_codegen_with<F>(
    program: &Program,
    pre_lower: F,
) -> Result<PreparedProgram, String>
where
    F: FnOnce(&mut Program) -> Result<(), String>,
{
    prepare_program_for_codegen_with_mir(program, None, pre_lower)
}

/// Prepares a program for codegen, reusing precomputed [`taut_verify::VerifiedMir`] facts
/// (such as statically proved `infallible_casts`) to avoid re-running full verification inside lowering.
pub fn prepare_program_for_codegen_with_mir<F>(
    program: &Program,
    precomputed_mir: Option<&taut_verify::VerifiedMir>,
    pre_lower: F,
) -> Result<PreparedProgram, String>
where
    F: FnOnce(&mut Program) -> Result<(), String>,
{
    let mut expanded = program.clone();
    // Idempotent check: expand `@derive` if the caller used `parse(...)` directly instead of `load_program_with_imports`
    let existing_impl_keys: BTreeSet<(String, String)> = expanded
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Impl(imp) => Some((
                imp.interface.as_ref().map(type_head_name).unwrap_or_default(),
                type_head_name(&imp.target_ty),
            )),
            _ => None,
        })
        .collect();
    let has_unexpanded_derive = expanded.items.iter().any(|it| match it {
        Item::Record(r) => r.attrs.iter().any(|a| a.name == "derive")
            && !existing_impl_keys.contains(&("ToJson".into(), r.name.clone()))
            && !existing_impl_keys.contains(&("FromJson".into(), r.name.clone()))
            && !existing_impl_keys.contains(&("JsonSchema".into(), r.name.clone()))
            && !existing_impl_keys.contains(&("Eq".into(), r.name.clone()))
            && !existing_impl_keys.contains(&("Hash".into(), r.name.clone())),
        Item::Enum(e) => e.attrs.iter().any(|a| a.name == "derive")
            && !existing_impl_keys.contains(&("ToJson".into(), e.name.clone()))
            && !existing_impl_keys.contains(&("FromJson".into(), e.name.clone())),
        _ => false,
    });
    if has_unexpanded_derive {
        expand_derives(&mut expanded);
    }
    crate::linear_graph::lower(&mut expanded);
    pre_lower(&mut expanded)?;
    let ghost_plan = taut_verify::ghost::collect_ghost_erasure_plan(&expanded)?;
    let mut non_ghost_field_names: BTreeSet<String> = BTreeSet::new();
    let mut all_ghost_field_names: BTreeSet<String> = BTreeSet::new();
    for item in &expanded.items {
        if let Item::Record(r) = item {
            for f in &r.fields {
                if f.is_ghost {
                    all_ghost_field_names.insert(f.name.clone());
                } else {
                    non_ghost_field_names.insert(f.name.clone());
                }
            }
        }
    }
    let ghost_only_field_names: BTreeSet<String> = all_ghost_field_names
        .difference(&non_ghost_field_names)
        .cloned()
        .collect();

    let layout = LayoutEngine::from_program(&expanded);
    let comptime_ctx = ComptimeContext::from_program(&expanded);
    let infallible_casts = if let Some(mir) = precomputed_mir {
        mir.infallible_casts.clone()
    } else if program_uses_refinement_casts(&expanded) {
        taut_verify::check_program(&expanded).infallible_casts
    } else {
        BTreeSet::new()
    };
    let mut ctx = LowerCtx {
        alias_bases: BTreeMap::new(),
        type_aliases: BTreeMap::new(),
        ghost_fns: ghost_plan.erased_spec_fns,
        ghost_fields: ghost_plan.ghost_fields,
        ghost_only_field_names,
        erased_ghost_locals: BTreeSet::new(),
        infallible_casts,
        orig_program: expanded.clone(),
        records: BTreeMap::new(),
        generic_records: BTreeMap::new(),
        mono_records: Vec::new(),
        enums: BTreeMap::new(),
        generic_enums: BTreeMap::new(),
        mono_enums: Vec::new(),
        mono_type_origins: Vec::new(),
        enum_names: BTreeSet::new(),
        enum_variants: BTreeMap::new(),
        unions: BTreeMap::new(),
        bitfields: BTreeMap::new(),
        extern_fns: BTreeMap::new(),
        consts: BTreeMap::new(),
        layout,
        interfaces: BTreeMap::new(),
        inherent_methods: BTreeMap::new(),
        impl_methods: BTreeMap::new(),
        impl_assoc_types: BTreeMap::new(),
        vtable_syms: BTreeMap::new(),
        fn_overloads: BTreeMap::new(),
        generic_templates: BTreeMap::new(),
        fn_sigs: BTreeMap::new(),
        mono_emitted: BTreeSet::new(),
        mono_queue: VecDeque::new(),
        lifted_closures: Vec::new(),
        c_callbacks: BTreeSet::new(),
        next_tmp_id: 0,
        dyn_interfaces: BTreeMap::new(),
        defer_stack: Vec::new(),
        comptime_ctx,
        boxed_cells: BTreeMap::new(),
        file_packages: expanded.file_packages.clone(),
        file_visibility: expanded.file_visibility.clone(),
        cur_file_id: 0,
    };

    // Pre-pass: collect type aliases & non-ghost top-level fn counts so overload sig keys see all aliases
    let mut top_fn_counts: BTreeMap<String, usize> = BTreeMap::new();
    for item in &expanded.items {
        match item {
            Item::TypeAlias(ta) => {
                ctx.alias_bases.insert(ta.name.clone(), ta.base.clone());
                ctx.type_aliases.insert(ta.name.clone(), ta.clone());
            }
            Item::Fn(f) => {
                if f.is_ghost || f.is_evolution_lens_fn() || ctx.ghost_fns.contains(&f.name) {
                    ctx.ghost_fns.insert(f.name.clone());
                } else {
                    *top_fn_counts.entry(f.name.clone()).or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }

    // Pass 1: collect types, interfaces, unions, bitfields, externs, consts, and top-level fns
    let mut concrete_top_fns: Vec<FnDecl> = Vec::new();
    for item in &expanded.items {
        match item {
            Item::TypeAlias(_) => {} // collected in pre-pass
            Item::Record(r) => {
                if r.type_params.is_empty() {
                    ctx.records.insert(r.name.clone(), r.clone());
                } else {
                    ctx.generic_records.insert(r.name.clone(), r.clone());
                }
            }
            Item::Enum(e) => {
                if e.type_params.is_empty() {
                    ctx.enums.insert(e.name.clone(), e.clone());
                } else {
                    ctx.generic_enums.insert(e.name.clone(), e.clone());
                }
                ctx.enum_names.insert(e.name.clone());
                for v in &e.variants {
                    let ptys: Vec<TypeExpr> = v.fields.iter().map(|f| f.ty.clone()).collect();
                    ctx.enum_variants.insert(v.name.clone(), (e.name.clone(), ptys.clone()));
                    ctx.enum_variants
                        .insert(format!("{}.{}", e.name, v.name), (e.name.clone(), ptys));
                }
            }
            Item::Union(u) => {
                ctx.unions.insert(u.name.clone(), u.clone());
            }
            Item::Bitfield(bf) => {
                if let Some(bl) = ctx.layout.bitfield_layout(&bf.name) {
                    ctx.bitfields.insert(bf.name.clone(), bl);
                }
            }
            Item::ExternFn(ef) => {
                ctx.extern_fns.insert(ef.name.clone(), ef.clone());
            }
            Item::Const(c) => {
                ctx.consts.insert(c.name.clone(), (c.ty.clone(), c.value.clone()));
            }
            Item::Interface(iface) => {
                ctx.interfaces.insert(iface.name.clone(), iface.clone());
            }
            Item::Fn(f) => {
                if f.is_ghost || f.is_evolution_lens_fn() || ctx.ghost_fns.contains(&f.name) {
                    ctx.ghost_fns.insert(f.name.clone());
                } else {
                    let is_overloaded = top_fn_counts.get(&f.name).copied().unwrap_or(0) > 1;
                    let lowered_name = if is_overloaded {
                        let sig_key = overload_sig_key(&f.params, &f.type_params, &ctx.type_aliases);
                        mangled_overload_name(&f.name, &sig_key)
                    } else {
                        f.name.clone()
                    };
                    let mut stored = f.clone();
                    stored.name = lowered_name.clone();
                    ctx.fn_overloads
                        .entry(f.name.clone())
                        .or_default()
                        .push(lowered_name.clone());
                    if stored.type_params.is_empty() {
                        ctx.fn_sigs.insert(lowered_name, stored.clone());
                        concrete_top_fns.push(stored);
                    } else {
                        ctx.generic_templates.insert(lowered_name, stored);
                    }
                }
            }
            _ => {}
        }
    }

    // Build canonical DynInterfaceLayout for every object-safe interface
    for (iname, idecl) in &ctx.interfaces {
        let object_safe = idecl
            .methods
            .iter()
            .all(|m| m.params.first().is_some_and(|p| p.name == "self") && m.type_params.is_empty());
        if object_safe {
            let mut dmethods = Vec::new();
            for (slot_idx, m) in idecl.methods.iter().enumerate() {
                let is_inout_self = m.params.first().is_some_and(|p| p.is_inout);
                let params_inout: Vec<bool> = m.params.iter().skip(1).map(|p| p.is_inout).collect();
                let param_tys: Vec<TypeExpr> = m.params.iter().skip(1).map(|p| p.ty.clone()).collect();
                let returns_rc = m.ret_ty.as_ref().is_some_and(|t| ctx.type_is_rc(t));
                dmethods.push(DynMethodLayout {
                    name: m.name.clone(),
                    slot_idx,
                    is_inout_self,
                    params_inout,
                    param_tys,
                    ret_ty: m.ret_ty.clone(),
                    returns_rc,
                });
            }
            ctx.dyn_interfaces.insert(
                iname.clone(),
                DynInterfaceLayout {
                    name: iname.clone(),
                    methods: dmethods,
                },
            );
        }
    }

    // Pass 2: flatten `impl` blocks (inherent + interface impls + default methods) & build vtables!
    let mut inherent_method_counts: BTreeMap<(String, String), usize> = BTreeMap::new();
    for item in &expanded.items {
        if let Item::Impl(imp) = item {
            if imp.interface.is_none() {
                let tname = type_head_name(&imp.target_ty);
                for m in &imp.methods {
                    *inherent_method_counts
                        .entry((tname.clone(), m.name.clone()))
                        .or_insert(0) += 1;
                }
            }
        }
    }
    let mut flattened_fns: Vec<FnDecl> = Vec::new();
    let mut vtables: Vec<VtableSpec> = Vec::new();
    let mut drop_impls: Vec<DropSpec> = Vec::new();
    let mut generic_drop_impls: Vec<(String, Vec<String>, String, bool)> = Vec::new();

    for item in &expanded.items {
        if let Item::Impl(imp) = item {
            let tname = type_head_name(&imp.target_ty);
            let mut self_subst = BTreeMap::new();
            self_subst.insert("Self".into(), imp.target_ty.clone());
            for (aname, aty) in &imp.assoc_bindings {
                self_subst.insert(format!("Self.{aname}"), aty.clone());
                self_subst.insert(format!("{tname}.{aname}"), aty.clone());
                ctx.impl_assoc_types.insert(
                    (tname.clone(), aname.clone()),
                    (imp.type_params.clone(), aty.clone()),
                );
            }

            if let Some(iface_ty) = &imp.interface {
                let iname = type_head_name(iface_ty);
                let mut method_fn_map: BTreeMap<String, String> = BTreeMap::new();
                for m in &imp.methods {
                    let mangled = format!("__i__{}__{}__{}", tname, iname, m.name);
                    let mut f = subst_fn_types(m, &self_subst);
                    f.name = mangled.clone();
                    let is_inout_self = f.params.first().is_some_and(|p| p.is_inout);
                    if f.type_params.is_empty() && imp.type_params.is_empty() {
                        ctx.fn_sigs.insert(mangled.clone(), f.clone());
                        flattened_fns.push(f);
                        if iname == "Drop" && m.name == "drop" {
                            drop_impls.push(DropSpec {
                                target_type: tname.clone(),
                                fn_name: mangled.clone(),
                                is_inout_self,
                            });
                        }
                    } else {
                        let mut combined_tps = Vec::new();
                        for tp in &imp.type_params {
                            if !combined_tps.contains(tp) {
                                combined_tps.push(tp.clone());
                            }
                        }
                        for tp in &f.type_params {
                            if !combined_tps.contains(tp) {
                                combined_tps.push(tp.clone());
                            }
                        }
                        f.type_params = combined_tps;
                        ctx.generic_templates.insert(mangled.clone(), f);
                        if iname == "Drop" && m.name == "drop" {
                            generic_drop_impls.push((
                                tname.clone(),
                                imp.type_params.clone(),
                                mangled.clone(),
                                is_inout_self,
                            ));
                        }
                    }
                    method_fn_map.insert(m.name.clone(), mangled.clone());
                    ctx.impl_methods
                        .entry((tname.clone(), m.name.clone()))
                        .or_default()
                        .push((iname.clone(), mangled));
                }
                // Synthesize any default methods from `interface` not overridden in this `impl`
                if let Some(idecl) = ctx.interfaces.get(&iname).cloned() {
                    for im in &idecl.methods {
                        if !method_fn_map.contains_key(&im.name) {
                            if let Some(body) = &im.default_body {
                                let mangled = format!("__i__{}__{}__{}", tname, iname, im.name);
                                let raw = FnDecl {
                                    attrs: im.attrs.clone(),
                                    is_pub: true,
                                    is_pure: im.is_pure,
                                    is_async: im.is_async,
                                    is_unsafe: false,
                                    is_comptime: false,
                                    is_ghost: false,
                                    is_test: false,
                                    name: mangled.clone(),
                                    type_params: imp.type_params.clone(),
                                    type_param_bounds: imp.type_param_bounds.clone(),
                                    params: im.params.clone(),
                                    ret_ty: im.ret_ty.clone(),
                                    requires: im.requires.clone(),
                                    ensures: im.ensures.clone(),
                                    body: body.clone(),
                                    span: im.span,
                                };
                                let f = subst_fn_types(&raw, &self_subst);
                                ctx.fn_sigs.insert(mangled.clone(), f.clone());
                                flattened_fns.push(f);
                                method_fn_map.insert(im.name.clone(), mangled.clone());
                                ctx.impl_methods
                                    .entry((tname.clone(), im.name.clone()))
                                    .or_default()
                                    .push((iname.clone(), mangled));
                            }
                        }
                    }
                    // Build vtable if interface is object-safe and impl is non-generic
                    if imp.type_params.is_empty() && ctx.dyn_interfaces.contains_key(&iname) {
                        let mut fn_names = Vec::new();
                        let mut complete = true;
                        for im in &idecl.methods {
                            if let Some(fn_name) = method_fn_map.get(&im.name) {
                                fn_names.push(fn_name.clone());
                            } else {
                                complete = false;
                            }
                        }
                        if complete {
                            let sym = format!("__vtable__{}__{}", tname, iname);
                            ctx.vtable_syms
                                .insert((iname.clone(), tname.clone()), sym.clone());
                            vtables.push(VtableSpec {
                                sym_name: sym,
                                interface: iname,
                                target_type: tname,
                                fn_names,
                            });
                        }
                    }
                }
            } else {
                // Inherent `impl Target { ... }`
                for m in &imp.methods {
                    let mut f = subst_fn_types(m, &self_subst);
                    let mut combined_tps = Vec::new();
                    for tp in &imp.type_params {
                        if !combined_tps.contains(tp) {
                            combined_tps.push(tp.clone());
                        }
                    }
                    for tp in &f.type_params {
                        if !combined_tps.contains(tp) {
                            combined_tps.push(tp.clone());
                        }
                    }
                    let base_mangled = format!("__m__{}__{}", tname, m.name);
                    let is_overloaded = inherent_method_counts
                        .get(&(tname.clone(), m.name.clone()))
                        .copied()
                        .unwrap_or(0)
                        > 1;
                    let mangled = if is_overloaded {
                        let sig_key = overload_sig_key(&f.params, &combined_tps, &ctx.type_aliases);
                        mangled_overload_name(&base_mangled, &sig_key)
                    } else {
                        base_mangled
                    };
                    f.name = mangled.clone();
                    if f.type_params.is_empty() && imp.type_params.is_empty() {
                        ctx.fn_sigs.insert(mangled.clone(), f.clone());
                        flattened_fns.push(f);
                    } else {
                        f.type_params = combined_tps;
                        ctx.generic_templates.insert(mangled.clone(), f);
                    }
                    ctx.inherent_methods
                        .entry((tname.clone(), m.name.clone()))
                        .or_default()
                        .push(mangled);
                }
            }
        }
    }

    // Pass 3: lower all concrete functions, drain monomorphization worklist & collect lifted closures!
    let mut final_items: Vec<Item> = Vec::new();
    for item in &expanded.items {
        match item {
            Item::Fn(_) | Item::Impl(_) | Item::Bitfield(_) | Item::Const(_) => {} // lowered/inlined
            other => final_items.push(other.clone()),
        }
    }
    for f in concrete_top_fns {
        final_items.push(Item::Fn(ctx.lower_fn(&f)));
    }
    for f in flattened_fns {
        final_items.push(Item::Fn(ctx.lower_fn(&f)));
    }
    while let Some(mono_f) = ctx.mono_queue.pop_front() {
        final_items.push(Item::Fn(ctx.lower_fn(&mono_f)));
    }
    for cf in ctx.lifted_closures.drain(..) {
        final_items.push(Item::Fn(cf));
    }

    // Pass 4: Monomorphize all concrete generic record & generic enum types, and lower bitfield types
    // (e.g. `Map[Text, Text]` -> `Map__Text_Text`, `Tree[Int]` -> `Tree__Int`, `Flags` -> `UInt8`)
    if !ctx.generic_records.is_empty()
        || !ctx.generic_enums.is_empty()
        || !ctx.bitfields.is_empty()
        || ctx.type_aliases.values().any(|t| !t.type_params.is_empty())
    {
        let mut rewritten_items: Vec<Item> = Vec::with_capacity(final_items.len());
        for mut item in final_items {
            match &mut item {
                Item::Record(r) => {
                    if !r.type_params.is_empty() {
                        continue;
                    }
                    for f in &mut r.fields {
                        f.ty = ctx.rewrite_generic_record_ty(&f.ty);
                    }
                }
                Item::Union(u) => {
                    for f in &mut u.fields {
                        f.ty = ctx.rewrite_generic_record_ty(&f.ty);
                    }
                }
                Item::ExternFn(ef) => {
                    for p in &mut ef.params {
                        p.ty = ctx.rewrite_generic_record_ty(&p.ty);
                    }
                    if let Some(rt) = &mut ef.ret_ty {
                        *rt = ctx.rewrite_generic_record_ty(rt);
                    }
                }
                Item::Enum(e) => {
                    if !e.type_params.is_empty() {
                        continue;
                    }
                    for v in &mut e.variants {
                        for f in &mut v.fields {
                            f.ty = ctx.rewrite_generic_record_ty(&f.ty);
                        }
                    }
                }
                Item::TypeAlias(ta) => {
                    if ta.type_params.is_empty() {
                        ta.base = ctx.rewrite_generic_record_ty(&ta.base);
                    }
                }
                Item::Fn(f) => {
                    let mut vt = BTreeMap::new();
                    for p in &f.params {
                        vt.insert(p.name.clone(), p.ty.clone());
                    }
                    let orig_ret = f.ret_ty.clone();
                    ctx.rewrite_block_generic_records(&mut f.body, &mut vt, orig_ret.as_ref());
                    for p in &mut f.params {
                        p.ty = ctx.rewrite_generic_record_ty(&p.ty);
                    }
                    if let Some(rt) = &mut f.ret_ty {
                        *rt = ctx.rewrite_generic_record_ty(rt);
                    }
                }
                _ => {}
            }
            rewritten_items.push(item);
        }
        let mut out_items: Vec<Item> = Vec::with_capacity(
            rewritten_items.len() + ctx.mono_records.len() + ctx.mono_enums.len(),
        );
        // Instantiate any generic `impl[T] Drop for Base[T]` for every concrete monomorphized record/enum!
        if !generic_drop_impls.is_empty() {
            let mut origin_idx = 0;
            while origin_idx < ctx.mono_type_origins.len() {
                let (base_name, type_args, mono_ty_name) =
                    ctx.mono_type_origins[origin_idx].clone();
                origin_idx += 1;
                for (drop_base, drop_tps, tmpl_name, is_inout_self) in &generic_drop_impls {
                    if *drop_base == base_name && drop_tps.len() == type_args.len() {
                        let mut subst = BTreeMap::new();
                        for (tp, ta) in drop_tps.iter().zip(type_args.iter()) {
                            subst.insert(tp.clone(), ta.clone());
                        }
                        if let Some(mono_fn_name) = ctx.ensure_monomorphized(tmpl_name, &subst) {
                            drop_impls.push(DropSpec {
                                target_type: mono_ty_name.clone(),
                                fn_name: mono_fn_name,
                                is_inout_self: *is_inout_self,
                            });
                            while let Some(mono_f) = ctx.mono_queue.pop_front() {
                                let mut lowered = ctx.lower_fn(&mono_f);
                                let mut vt = BTreeMap::new();
                                for p in &lowered.params {
                                    vt.insert(p.name.clone(), p.ty.clone());
                                }
                                let orig_ret = lowered.ret_ty.clone();
                                ctx.rewrite_block_generic_records(
                                    &mut lowered.body,
                                    &mut vt,
                                    orig_ret.as_ref(),
                                );
                                for p in &mut lowered.params {
                                    p.ty = ctx.rewrite_generic_record_ty(&p.ty);
                                }
                                if let Some(rt) = &mut lowered.ret_ty {
                                    *rt = ctx.rewrite_generic_record_ty(rt);
                                }
                                rewritten_items.push(Item::Fn(lowered));
                            }
                            let lifted: Vec<_> = ctx.lifted_closures.drain(..).collect();
                            for mut cf in lifted {
                                let mut vt = BTreeMap::new();
                                for p in &cf.params {
                                    vt.insert(p.name.clone(), p.ty.clone());
                                }
                                let orig_ret = cf.ret_ty.clone();
                                ctx.rewrite_block_generic_records(
                                    &mut cf.body,
                                    &mut vt,
                                    orig_ret.as_ref(),
                                );
                                for p in &mut cf.params {
                                    p.ty = ctx.rewrite_generic_record_ty(&p.ty);
                                }
                                if let Some(rt) = &mut cf.ret_ty {
                                    *rt = ctx.rewrite_generic_record_ty(rt);
                                }
                                rewritten_items.push(Item::Fn(cf));
                            }
                        }
                    }
                }
            }
        }
        for mr in ctx.mono_records.drain(..) {
            out_items.push(Item::Record(mr));
        }
        for me in ctx.mono_enums.drain(..) {
            out_items.push(Item::Enum(me));
        }
        out_items.extend(rewritten_items);
        final_items = out_items;
    }

    // Pass 5: Erase all `ghost` fields (and any ghost-referencing `where` clauses) from runtime
    // record layouts so Cranelift JIT, LLVM AOT, and Wasm emit zero bytes and zero instructions
    // for ghost state.
    if !ctx.ghost_fields.is_empty() {
        for item in &mut final_items {
            if let Item::Record(r) = item {
                if r.fields.iter().any(|f| f.is_ghost) {
                    r.fields.retain(|f| !f.is_ghost);
                    r.where_clauses.retain(|w| {
                        !taut_verify::ghost::expr_references_ghost_field(
                            w,
                            &ctx.ghost_fields,
                            Some(&r.name),
                        )
                    });
                }
            }
        }
    }

    // Normalize variadic parameters (`...xs T` -> `xs List[T]`) on all lowered functions so
    // Cranelift JIT, LLVM AOT, and Wasm treat variadics as standard Perceus `List[T]` params.
    for item in &mut final_items {
        if let Item::Fn(f) = item {
            for p in &mut f.params {
                if p.is_variadic {
                    p.ty = p.effective_type();
                    p.is_variadic = false;
                }
            }
        }
    }

    Ok(PreparedProgram {
        program: Program {
            items: final_items,
            source_files: expanded.source_files,
            file_packages: expanded.file_packages,
            test_file_ids: expanded.test_file_ids,
            file_visibility: expanded.file_visibility,
            build_config: expanded.build_config,
            comptime_items: expanded.comptime_items,
            comptime_diagnostics: expanded.comptime_diagnostics,
            comptime_artifacts: expanded.comptime_artifacts,
        },
        vtables,
        dyn_interfaces: ctx.dyn_interfaces,
        drop_impls,
        c_callbacks: ctx.c_callbacks,
    })
}
