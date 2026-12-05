use crate::ast::*;
use crate::parser::{parse_expr_str, parse_type_str, parse_with_file_id};
use crate::span::Span;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

static HYGIENE_COUNTER: AtomicUsize = AtomicUsize::new(1);

pub(super) const MAX_STEPS: usize = 1_000_000;
pub(super) const MAX_CALL_DEPTH: usize = 128;
pub(super) const MAX_MACRO_DEPTH: usize = 32;

#[derive(Debug, Clone)]
pub enum CtVal {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Unit,
    List(Vec<CtVal>),
    Tuple(Vec<CtVal>),
    Record {
        name: String,
        fields: BTreeMap<String, CtVal>,
    },
    Enum {
        name: String,
        variant: String,
        payload: Vec<CtVal>,
    },
    Type(TypeExpr),
    QuoteExpr(Block),
    QuoteItems(Vec<Item>),
}

pub(super) enum Flow {
    Return(CtVal),
    Break,
    Continue,
    Err(String),
}

impl From<String> for Flow {
    fn from(s: String) -> Self {
        Flow::Err(s)
    }
}

pub struct ComptimeContext {
    pub fns: BTreeMap<String, FnDecl>,
    pub macros: BTreeMap<String, MacroDecl>,
    pub records: BTreeMap<String, RecordDecl>,
    pub enums: BTreeMap<String, EnumDecl>,
    pub bitfields: BTreeMap<String, BitfieldDecl>,
    pub unions: BTreeMap<String, UnionDecl>,
    pub aliases: BTreeMap<String, TypeAliasDecl>,
    pub consts: BTreeMap<String, Expr>,
    /// `(target_type_name, interface_name)` pairs from `impl` & `@derive`
    pub impls: BTreeSet<(String, String)>,
    /// User-defined `@derive_impl(TraitName)` compile-time generators (ADR-0005).
    pub derive_impls: BTreeMap<String, FnDecl>,
    /// User-defined `@comptime.check` static verifier hooks executed after macro/derive expansion.
    pub comptime_checks: Vec<FnDecl>,
    /// Declared attributes (`pub attr ...`) indexed by canonical and short name.
    pub attr_decls: BTreeMap<String, AttrDecl>,
    pub build_config: BTreeMap<String, String>,
    pub all_fns_ordered: Vec<FnDecl>,
    pub all_methods_ordered: Vec<(String, FnDecl)>,
    pub all_records_ordered: Vec<RecordDecl>,
    pub all_enums_ordered: Vec<EnumDecl>,
    pub all_impls_ordered: Vec<ImplDecl>,
    pub layout: crate::layout::LayoutEngine,
}

impl ComptimeContext {
    pub fn from_program(prog: &Program) -> Self {
        let layout = crate::layout::LayoutEngine::from_program(prog);
        let mut ctx = Self {
            fns: BTreeMap::new(),
            macros: BTreeMap::new(),
            records: BTreeMap::new(),
            enums: BTreeMap::new(),
            bitfields: BTreeMap::new(),
            unions: BTreeMap::new(),
            aliases: BTreeMap::new(),
            consts: BTreeMap::new(),
            impls: BTreeSet::new(),
            derive_impls: BTreeMap::new(),
            comptime_checks: Vec::new(),
            attr_decls: BTreeMap::new(),
            build_config: prog.build_config.clone(),
            all_fns_ordered: Vec::new(),
            all_methods_ordered: Vec::new(),
            all_records_ordered: Vec::new(),
            all_enums_ordered: Vec::new(),
            all_impls_ordered: Vec::new(),
            layout,
        };
        // Built-in primitive conformances
        for prim in ["Int", "Int64", "Int32", "UInt8", "UInt16", "UInt32", "UInt64", "Bool", "Text", "Float", "Float32", "Float64"] {
            ctx.impls.insert((prim.into(), "Eq".into()));
            ctx.impls.insert((prim.into(), "Display".into()));
            if !prim.starts_with("Float") {
                ctx.impls.insert((prim.into(), "Hash".into()));
            }
        }
        ctx.index_items(&prog.items);
        ctx
    }

    pub(super) fn index_items(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Fn(f) => {
                    for attr in &f.attrs {
                        if attr.name == "derive_impl" {
                            for arg in &attr.args {
                                if let ExprKind::Ident(dname) = &arg.value.kind {
                                    self.derive_impls.insert(dname.clone(), f.clone());
                                }
                            }
                        } else if attr.name == "comptime.check" {
                            self.comptime_checks.push(f.clone());
                        }
                    }
                    self.fns.insert(f.name.clone(), f.clone());
                    self.all_fns_ordered.push(f.clone());
                }
                Item::AttrDecl(a) => {
                    self.attr_decls.insert(a.canonical().to_string(), a.clone());
                    if let Some((_, short)) = a.canonical().rsplit_once('.') {
                        self.attr_decls.entry(short.to_string()).or_insert_with(|| a.clone());
                    }
                }
                Item::Macro(m) => {
                    self.macros.insert(m.name.clone(), m.clone());
                }
                Item::Record(r) => {
                    for attr in &r.attrs {
                        if attr.name == "derive" {
                            for arg in &attr.args {
                                if let ExprKind::Ident(dname) = &arg.value.kind {
                                    self.impls.insert((r.name.clone(), dname.clone()));
                                }
                            }
                        }
                    }
                    self.records.insert(r.name.clone(), r.clone());
                    self.all_records_ordered.push(r.clone());
                }
                Item::Enum(e) => {
                    self.enums.insert(e.name.clone(), e.clone());
                    self.all_enums_ordered.push(e.clone());
                }
                Item::Bitfield(b) => {
                    self.bitfields.insert(b.name.clone(), b.clone());
                }
                Item::Union(u) => {
                    self.unions.insert(u.name.clone(), u.clone());
                }
                Item::TypeAlias(t) => {
                    self.aliases.insert(t.name.clone(), t.clone());
                }
                Item::Const(c) => {
                    self.consts.insert(c.name.clone(), c.value.clone());
                }
                Item::Impl(imp) => {
                    let tname = imp.target_ty.display_name();
                    if let Some(iface) = &imp.interface {
                        let iname = iface.display_name();
                        self.impls.insert((tname.clone(), iname.clone()));
                        if let Some(base) = tname.split('[').next() {
                            self.impls.insert((base.to_string(), iname));
                        }
                    }
                    for m in &imp.methods {
                        self.all_methods_ordered.push((tname.clone(), m.clone()));
                    }
                    self.all_impls_ordered.push(imp.clone());
                }
                _ => {}
            }
        }
    }

    pub fn type_implements(&self, ty: &TypeExpr, iface: &str) -> bool {
        let full = ty.display_name();
        if self.impls.contains(&(full.clone(), iface.to_string())) {
            return true;
        }
        if let TypeExpr::Named { name, .. } = ty {
            if self.impls.contains(&(name.clone(), iface.to_string())) {
                return true;
            }
            if let Some(ta) = self.aliases.get(name) {
                return self.type_implements(&ta.base, iface);
            }
        }
        false
    }

    pub fn type_kind_str(&self, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Tuple(_, _) => "Tuple".into(),
            TypeExpr::Fn { .. } => "Fn".into(),
            TypeExpr::Dyn { .. } => "Dyn".into(),
            TypeExpr::Array { .. } => "Array".into(),
            TypeExpr::Named { name, .. } => match name.as_str() {
                "Int" | "Int8" | "Int16" | "Int32" | "Int64" | "ISize" | "CChar" | "CInt" => {
                    "Int".into()
                }
                "UInt8" | "UInt16" | "UInt32" | "UInt64" | "USize" | "Byte" | "CUInt" | "CSize" => {
                    "UInt".into()
                }
                "Float" | "Float32" | "Float64" => "Float".into(),
                "Bool" => "Bool".into(),
                "Text" => "Text".into(),
                "List" => "List".into(),
                "Option" => "Option".into(),
                "Result" => "Result".into(),
                "Ptr" | "MutPtr" | "CStr" => "Ptr".into(),
                other => {
                    if self.records.contains_key(other) {
                        "Record".into()
                    } else if self.enums.contains_key(other) {
                        "Enum".into()
                    } else if self.bitfields.contains_key(other) {
                        "Bitfield".into()
                    } else if self.unions.contains_key(other) {
                        "Union".into()
                    } else if let Some(ta) = self.aliases.get(other) {
                        if ta.predicate.is_some() {
                            "Refined".into()
                        } else {
                            self.type_kind_str(&ta.base)
                        }
                    } else {
                        "Unknown".into()
                    }
                }
            },
        }
    }

    pub(super) fn resolve_base_ty_name(&self, ty: &TypeExpr) -> String {
        let mut cur = ty;
        for _ in 0..8 {
            if let TypeExpr::Named { name, args, .. } = cur {
                if args.is_empty() {
                    if let Some(a) = self.aliases.get(name) {
                        cur = &a.base;
                        continue;
                    }
                }
            }
            break;
        }
        cur.display_name()
    }

    pub(super) fn format_attr_arg(e: &Expr) -> String {
        match &e.kind {
            ExprKind::Str(s) => s.clone(),
            ExprKind::Ident(s) => s.clone(),
            ExprKind::Int(n) => n.to_string(),
        ExprKind::UnitValue { value, unit } => format!("{} {}", value, unit),
            ExprKind::Bool(b) => if *b { "true".into() } else { "false".into() },
            _ => format_expr_src(e),
        }
    }

    pub(super) fn span_info_val(span: Span) -> CtVal {
        let mut m = BTreeMap::new();
        m.insert("file_id".into(), CtVal::Int(span.file_id as i64));
        m.insert("line".into(), CtVal::Int(span.line as i64));
        m.insert("col".into(), CtVal::Int(span.col as i64));
        m.insert("start".into(), CtVal::Int(span.start as i64));
        m.insert("end".into(), CtVal::Int(span.end as i64));
        CtVal::Record {
            name: "SpanInfo".into(),
            fields: m,
        }
    }

    pub(super) fn attr_entries_val(attrs: &[Attr]) -> CtVal {
        let entries = attrs
            .iter()
            .map(|a| {
                let mut m = BTreeMap::new();
                m.insert("name".into(), CtVal::Text(a.name.clone()));
                m.insert(
                    "display_name".into(),
                    CtVal::Text(a.display_name().to_string()),
                );
                let arg0 = a
                    .args
                    .first()
                    .map(|ca| Self::format_attr_arg(&ca.value))
                    .unwrap_or_default();
                let all_args: Vec<CtVal> = a
                    .args
                    .iter()
                    .map(|ca| CtVal::Text(Self::format_attr_arg(&ca.value)))
                    .collect();
                let pos_args: Vec<CtVal> = a
                    .args
                    .iter()
                    .filter(|ca| ca.key.is_none())
                    .map(|ca| CtVal::Text(Self::format_attr_arg(&ca.value)))
                    .collect();
                let mut named_keys = Vec::new();
                let mut named_vals = Vec::new();
                for ca in &a.args {
                    if let Some(k) = &ca.key {
                        named_keys.push(CtVal::Text(k.clone()));
                        named_vals.push(CtVal::Text(Self::format_attr_arg(&ca.value)));
                    }
                }
                m.insert("arg".into(), CtVal::Text(arg0));
                m.insert("args".into(), CtVal::List(all_args));
                m.insert("positional_args".into(), CtVal::List(pos_args));
                m.insert("named_keys".into(), CtVal::List(named_keys));
                m.insert("named_vals".into(), CtVal::List(named_vals));
                m.insert("span".into(), Self::span_info_val(a.span));
                CtVal::Record {
                    name: "AttrInfo".into(),
                    fields: m,
                }
            })
            .collect();
        CtVal::List(entries)
    }

    pub(super) fn type_alias_info_val(&self, tname: &str) -> CtVal {
        let mut m = BTreeMap::new();
        if let Some(ta) = self.aliases.get(tname) {
            let base_ty = self.resolve_base_ty_name(&ta.base);
            let ref_src = ta.predicate.as_ref().map(format_expr_src).unwrap_or_default();
            let (mn, mx) = ta
                .predicate
                .as_ref()
                .map(extract_const_int_bounds)
                .unwrap_or((None, None));
            m.insert("exists".into(), CtVal::Bool(true));
            m.insert("name".into(), CtVal::Text(tname.to_string()));
            m.insert("base_ty".into(), CtVal::Text(base_ty));
            m.insert("refinement".into(), CtVal::Text(ref_src));
            m.insert("has_min".into(), CtVal::Bool(mn.is_some()));
            m.insert("min_val".into(), CtVal::Int(mn.unwrap_or(0)));
            m.insert("has_max".into(), CtVal::Bool(mx.is_some()));
            m.insert("max_val".into(), CtVal::Int(mx.unwrap_or(0)));
        } else {
            m.insert("exists".into(), CtVal::Bool(false));
            m.insert("name".into(), CtVal::Text(tname.to_string()));
            m.insert("base_ty".into(), CtVal::Text(tname.to_string()));
            m.insert("refinement".into(), CtVal::Text(String::new()));
            m.insert("has_min".into(), CtVal::Bool(false));
            m.insert("min_val".into(), CtVal::Int(0));
            m.insert("has_max".into(), CtVal::Bool(false));
            m.insert("max_val".into(), CtVal::Int(0));
        }
        CtVal::Record {
            name: "AliasInfo".into(),
            fields: m,
        }
    }

    pub(super) fn fields_of_type(&self, ty: &TypeExpr) -> Vec<CtVal> {
        let TypeExpr::Named { name, .. } = ty else {
            return Vec::new();
        };
        let resolved_name = if let Some(ta) = self.aliases.get(name) {
            ta.base.display_name()
        } else {
            name.clone()
        };
        if let Some(rec) = self.records.get(&resolved_name) {
            let struct_lay = self.layout.struct_layout(&resolved_name);
            return rec
                .fields
                .iter()
                .enumerate()
                .map(|(idx, f)| {
                    let mut m = BTreeMap::new();
                    let ty_name = f.ty.display_name();
                    let base_ty = self.resolve_base_ty_name(&f.ty);
                    let alias_pred = self
                        .aliases
                        .get(&ty_name)
                        .and_then(|a| a.predicate.as_ref());
                    let alias_ref_str = alias_pred.map(format_expr_src).unwrap_or_default();
                    let field_ref_str = f.predicate.as_ref().map(format_expr_src).unwrap_or_default();
                    let ref_str = match (&f.predicate, alias_pred) {
                        (Some(fp), Some(ap)) => {
                            format!("({}) && ({})", format_expr_src(ap), format_expr_src(fp))
                        }
                        (Some(fp), None) => format_expr_src(fp),
                        (None, Some(ap)) => format_expr_src(ap),
                        (None, None) => String::new(),
                    };
                    let (byte_offset, byte_size, align) = struct_lay
                        .as_ref()
                        .and_then(|sl| sl.fields.get(idx))
                        .map(|fl| (fl.byte_offset as i64, fl.byte_size as i64, fl.align as i64))
                        .unwrap_or((idx as i64 * 8, 8, 8));
                    m.insert("name".into(), CtVal::Text(f.name.clone()));
                    m.insert("ty".into(), CtVal::Text(ty_name));
                    m.insert("base_ty".into(), CtVal::Text(base_ty));
                    m.insert("index".into(), CtVal::Int(idx as i64));
                    m.insert(
                        "attrs".into(),
                        CtVal::List(
                            f.attrs
                                .iter()
                                .map(|a| CtVal::Text(a.name.clone()))
                                .collect(),
                        ),
                    );
                    m.insert("attr_entries".into(), Self::attr_entries_val(&f.attrs));
                    m.insert(
                        "has_refinement".into(),
                        CtVal::Bool(!ref_str.is_empty()),
                    );
                    m.insert("refinement".into(), CtVal::Text(ref_str));
                    m.insert("alias_refinement".into(), CtVal::Text(alias_ref_str));
                    m.insert("field_refinement".into(), CtVal::Text(field_ref_str));
                    m.insert("byte_offset".into(), CtVal::Int(byte_offset));
                    m.insert("byte_size".into(), CtVal::Int(byte_size));
                    m.insert("align".into(), CtVal::Int(align));
                    m.insert("has_default".into(), CtVal::Bool(f.default.is_some()));
                    m.insert(
                        "default_src".into(),
                        CtVal::Text(
                            f.default
                                .as_ref()
                                .map(format_expr_src)
                                .unwrap_or_default(),
                        ),
                    );
                    CtVal::Record {
                        name: "FieldInfo".into(),
                        fields: m,
                    }
                })
                .collect();
        }
        Vec::new()
    }

    pub(super) fn type_info_val(&self, ty: &TypeExpr) -> CtVal {
        let mut m = BTreeMap::new();
        let tname = ty.display_name();
        m.insert("name".into(), CtVal::Text(tname.clone()));
        m.insert("kind".into(), CtVal::Text(self.type_kind_str(ty)));
        let fields = self.fields_of_type(ty);
        m.insert("field_count".into(), CtVal::Int(fields.len() as i64));
        m.insert("fields".into(), CtVal::List(fields));
        let (type_attrs_slice, where_clauses, type_params, decl_span): (&[Attr], Vec<CtVal>, Vec<CtVal>, Span) =
            if let Some(rec) = self.records.get(&tname) {
                (
                    &rec.attrs,
                    rec.where_clauses
                        .iter()
                        .map(|w| CtVal::Text(format_expr_src(w)))
                        .collect(),
                    rec.type_params.iter().map(|t| CtVal::Text(t.clone())).collect(),
                    rec.span,
                )
            } else if let Some(en) = self.enums.get(&tname) {
                (
                    &en.attrs,
                    Vec::new(),
                    en.type_params.iter().map(|t| CtVal::Text(t.clone())).collect(),
                    en.span,
                )
            } else {
                (&[], Vec::new(), Vec::new(), Span::default())
            };
        m.insert("span".into(), Self::span_info_val(decl_span));
        let type_attrs: Vec<CtVal> = type_attrs_slice
            .iter()
            .map(|a| CtVal::Text(a.name.clone()))
            .collect();
        m.insert("attrs".into(), CtVal::List(type_attrs));
        m.insert("attr_entries".into(), Self::attr_entries_val(type_attrs_slice));
        m.insert("where_clauses".into(), CtVal::List(where_clauses));
        m.insert("type_params".into(), CtVal::List(type_params));
        let (variants, variant_infos): (Vec<CtVal>, Vec<CtVal>) =
            if let Some(en) = self.enums.get(&tname) {
                let vs = en
                    .variants
                    .iter()
                    .map(|v| CtVal::Text(v.name.clone()))
                    .collect();
                let vis = en
                    .variants
                    .iter()
                    .enumerate()
                    .map(|(vidx, v)| {
                        let mut vm = BTreeMap::new();
                        vm.insert("name".into(), CtVal::Text(v.name.clone()));
                        vm.insert("index".into(), CtVal::Int(vidx as i64));
                        vm.insert("payload_count".into(), CtVal::Int(v.fields.len() as i64));
                        vm.insert(
                            "payload_types".into(),
                            CtVal::List(
                                v.fields
                                    .iter()
                                    .map(|f| CtVal::Text(f.ty.display_name()))
                                    .collect(),
                            ),
                        );
                        vm.insert(
                            "field_names".into(),
                            CtVal::List(
                                v.fields
                                    .iter()
                                    .map(|f| CtVal::Text(f.name.clone()))
                                    .collect(),
                            ),
                        );
                        CtVal::Record {
                            name: "VariantInfo".into(),
                            fields: vm,
                        }
                    })
                    .collect();
                (vs, vis)
            } else {
                (Vec::new(), Vec::new())
            };
        m.insert("variants".into(), CtVal::List(variants));
        m.insert("variant_infos".into(), CtVal::List(variant_infos));
        let (sz, al) = self.layout.size_and_align(ty);
        let sl = self.layout.struct_layout(&tname);
        m.insert("size_bytes".into(), CtVal::Int(sz as i64));
        m.insert("align_bytes".into(), CtVal::Int(al as i64));
        m.insert("is_repr_c".into(), CtVal::Bool(sl.as_ref().is_some_and(|s| s.is_c_repr)));
        m.insert("is_packed".into(), CtVal::Bool(sl.as_ref().is_some_and(|s| s.is_packed)));
        CtVal::Record {
            name: "TypeInfo".into(),
            fields: m,
        }
    }

    pub(super) fn fn_info_val_ext(
        &self,
        f: &FnDecl,
        owner_type: Option<&str>,
        matched_attr: Option<&Attr>,
    ) -> CtVal {
        let attr_name = matched_attr.map(|a| a.name.clone()).unwrap_or_default();
        let arg0 = matched_attr
            .and_then(|a| a.args.first())
            .map(|ca| Self::format_attr_arg(&ca.value))
            .unwrap_or_default();
        let matched_args: Vec<CtVal> = matched_attr
            .map(|a| {
                a.args
                    .iter()
                    .map(|ca| CtVal::Text(Self::format_attr_arg(&ca.value)))
                    .collect()
            })
            .unwrap_or_default();
        let pnames: Vec<CtVal> = f
            .params
            .iter()
            .map(|p| CtVal::Text(p.name.clone()))
            .collect();
        let ptypes: Vec<CtVal> = f
            .params
            .iter()
            .map(|p| CtVal::Text(p.ty.display_name()))
            .collect();
        let ret_ty = f
            .ret_ty
            .as_ref()
            .map(|t| t.display_name())
            .unwrap_or_else(|| "Unit".into());
        let reqs: Vec<CtVal> = f
            .requires
            .iter()
            .map(|e| CtVal::Text(format_expr_src(e)))
            .collect();
        let enss: Vec<CtVal> = f
            .ensures
            .iter()
            .map(|e| CtVal::Text(format_expr_src(e)))
            .collect();
        let full_name = if let Some(owner) = owner_type {
            format!("{}.{}", owner, f.name)
        } else {
            f.name.clone()
        };
        let callees: Vec<CtVal> = collect_direct_callees(&f.body)
            .into_iter()
            .map(CtVal::Text)
            .collect();
        let mut m = BTreeMap::new();
        m.insert("name".into(), CtVal::Text(f.name.clone()));
        m.insert("full_name".into(), CtVal::Text(full_name));
        m.insert(
            "owner_type".into(),
            CtVal::Text(owner_type.unwrap_or("").to_string()),
        );
        m.insert("attr".into(), CtVal::Text(attr_name));
        m.insert("arg".into(), CtVal::Text(arg0));
        m.insert("args".into(), CtVal::List(matched_args));
        m.insert(
            "attrs".into(),
            CtVal::List(f.attrs.iter().map(|a| CtVal::Text(a.name.clone())).collect()),
        );
        m.insert("attr_entries".into(), Self::attr_entries_val(&f.attrs));
        m.insert("param_count".into(), CtVal::Int(f.params.len() as i64));
        m.insert("param_names".into(), CtVal::List(pnames));
        m.insert("param_types".into(), CtVal::List(ptypes));
        m.insert("ret_ty".into(), CtVal::Text(ret_ty));
        m.insert("is_pub".into(), CtVal::Bool(f.is_pub));
        m.insert("is_pure".into(), CtVal::Bool(f.is_pure));
        m.insert("is_async".into(), CtVal::Bool(f.is_async));
        m.insert("is_unsafe".into(), CtVal::Bool(f.is_unsafe));
        m.insert("requires".into(), CtVal::List(reqs));
        m.insert("ensures".into(), CtVal::List(enss));
        m.insert("callees".into(), CtVal::List(callees));
        m.insert("span".into(), Self::span_info_val(f.span));
        CtVal::Record {
            name: "FnInfo".into(),
            fields: m,
        }
    }

    pub(super) fn all_fns_of_program(&self) -> Vec<CtVal> {
        let mut out: Vec<CtVal> = self
            .all_fns_ordered
            .iter()
            .map(|f| self.fn_info_val_ext(f, None, None))
            .collect();
        for (owner, m) in &self.all_methods_ordered {
            out.push(self.fn_info_val_ext(m, Some(owner), None));
        }
        out
    }

    pub(super) fn enums_with_attr_of_program(&self, target_attr: &str) -> Vec<CtVal> {
        self.all_enums_ordered
            .iter()
            .filter(|e| e.attrs.iter().any(|a| a.name == target_attr))
            .map(|e| {
                self.type_info_val(&TypeExpr::Named {
                    name: e.name.clone(),
                    version: None,
                    args: Vec::new(),
                    span: e.span,
                })
            })
            .collect()
    }

    pub(super) fn types_with_attr_of_program(&self, target_attr: &str) -> Vec<CtVal> {
        let mut out = self.records_with_attr_of_program(target_attr);
        out.extend(self.enums_with_attr_of_program(target_attr));
        out
    }

    pub(super) fn impl_info_val(&self, imp: &ImplDecl) -> CtVal {
        let tname = imp.target_ty.display_name();
        let iname = imp
            .interface
            .as_ref()
            .map(|i| i.display_name())
            .unwrap_or_default();
        let methods: Vec<CtVal> = imp
            .methods
            .iter()
            .map(|m| self.fn_info_val_ext(m, Some(&tname), None))
            .collect();
        let mut m = BTreeMap::new();
        m.insert("target_ty".into(), CtVal::Text(tname));
        m.insert("interface".into(), CtVal::Text(iname));
        m.insert(
            "attrs".into(),
            CtVal::List(imp.attrs.iter().map(|a| CtVal::Text(a.name.clone())).collect()),
        );
        m.insert("attr_entries".into(), Self::attr_entries_val(&imp.attrs));
        m.insert("methods".into(), CtVal::List(methods));
        m.insert("span".into(), Self::span_info_val(imp.span));
        CtVal::Record {
            name: "ImplInfo".into(),
            fields: m,
        }
    }

    pub(super) fn impls_with_attr_of_program(&self, target_attr: &str) -> Vec<CtVal> {
        self.all_impls_ordered
            .iter()
            .filter(|imp| imp.attrs.iter().any(|a| a.name == target_attr))
            .map(|imp| self.impl_info_val(imp))
            .collect()
    }

    pub(super) fn all_impls_of_program(&self) -> Vec<CtVal> {
        self.all_impls_ordered
            .iter()
            .map(|imp| self.impl_info_val(imp))
            .collect()
    }

    pub(super) fn callees_of_val(&self, target: &CtVal) -> Vec<CtVal> {
        match target {
            CtVal::Record { fields, .. } => {
                if let Some(CtVal::List(cs)) = fields.get("callees") {
                    return cs.clone();
                }
                if let Some(CtVal::Text(full)) = fields.get("full_name").or_else(|| fields.get("name")) {
                    return self.callees_by_name(full);
                }
                Vec::new()
            }
            CtVal::Text(name) => self.callees_by_name(name),
            _ => Vec::new(),
        }
    }

    pub(super) fn callees_by_name(&self, name: &str) -> Vec<CtVal> {
        if let Some(f) = self.fns.get(name) {
            return collect_direct_callees(&f.body)
                .into_iter()
                .map(CtVal::Text)
                .collect();
        }
        if let Some((owner, mname)) = name.split_once('.') {
            for (o, m) in &self.all_methods_ordered {
                if o == owner && m.name == mname {
                    return collect_direct_callees(&m.body)
                        .into_iter()
                        .map(CtVal::Text)
                        .collect();
                }
            }
        }
        Vec::new()
    }

    pub(super) fn records_with_attr_of_program(&self, target_attr: &str) -> Vec<CtVal> {
        self.all_records_ordered
            .iter()
            .filter(|r| r.attrs.iter().any(|a| a.name == target_attr))
            .map(|r| {
                self.type_info_val(&TypeExpr::Named {
                    name: r.name.clone(),
                    version: None,
                    args: Vec::new(),
                    span: r.span,
                })
            })
            .collect()
    }

    pub(super) fn all_records_of_program(&self) -> Vec<CtVal> {
        self.all_records_ordered
            .iter()
            .map(|r| {
                self.type_info_val(&TypeExpr::Named {
                    name: r.name.clone(),
                    version: None,
                    args: Vec::new(),
                    span: r.span,
                })
            })
            .collect()
    }

    pub(super) fn all_enums_of_program(&self) -> Vec<CtVal> {
        self.all_enums_ordered
            .iter()
            .map(|e| {
                self.type_info_val(&TypeExpr::Named {
                    name: e.name.clone(),
                    version: None,
                    args: Vec::new(),
                    span: e.span,
                })
            })
            .collect()
    }

    /// Compile-time refinement subtype check `is_subtype[S, T]()`:
    /// returns `true` when `S == T`, or `T` is the unconstrained base of `S`,
    /// or both `S` and `T` have statically bounded integer intervals with `[S.min, S.max] ⊆ [T.min, T.max]`.
    pub(super) fn is_refinement_subtype(&self, src: &TypeExpr, dst: &TypeExpr) -> bool {
        let sn = src.display_name();
        let dn = dst.display_name();
        if sn == dn {
            return true;
        }
        let (s_head, s_args): (&str, &[TypeExpr]) = match src {
            TypeExpr::Named { name, args, .. } => (name.as_str(), args.as_slice()),
            _ => (sn.as_str(), &[]),
        };
        let (d_head, d_args): (&str, &[TypeExpr]) = match dst {
            TypeExpr::Named { name, args, .. } => (name.as_str(), args.as_slice()),
            _ => (dn.as_str(), &[]),
        };
        let s_alias = self.aliases.get(s_head);
        let d_alias = self.aliases.get(d_head);
        let s_base = s_alias
            .map(|a| a.base.display_name())
            .unwrap_or_else(|| s_head.to_string());
        let d_base = d_alias
            .map(|a| a.base.display_name())
            .unwrap_or_else(|| d_head.to_string());
        if s_base != d_base {
            // Check exact-width scalar widening (e.g. UInt8 <: UInt16 <: UInt32 <: UInt64)
            if let (Some(sk), Some(dk)) = (
                crate::layout::ScalarKind::from_name(&s_base),
                crate::layout::ScalarKind::from_name(&d_base),
            ) {
                if let (Some(smin), Some(smax), Some(dmin), Some(dmax)) =
                    (sk.min_i128(), sk.max_i128(), dk.min_i128(), dk.max_i128())
                {
                    if smin >= dmin && smax <= dmax && d_alias.and_then(|a| a.predicate.as_ref()).is_none() {
                        return true;
                    }
                }
            }
            return false;
        }
        // Target has no refinement predicate -> widening to base always holds!
        let Some(d_pred) = d_alias.and_then(|a| crate::instantiate_alias_predicate(a, d_args)) else {
            return true;
        };
        let Some(s_pred) = s_alias.and_then(|a| crate::instantiate_alias_predicate(a, s_args)) else {
            return false;
        };
        if let (Some((smin, smax)), Some((dmin, dmax))) = (
            extract_simple_int_bounds(&s_pred),
            extract_simple_int_bounds(&d_pred),
        ) {
            return smin >= dmin && smax <= dmax;
        }
        false
    }

    pub(super) fn fns_with_attr_of_program(&self, target_attr: &str) -> Vec<CtVal> {
        let mut out = Vec::new();
        for f in &self.all_fns_ordered {
            for attr in &f.attrs {
                if attr.name == target_attr {
                    out.push(self.fn_info_val_ext(f, None, Some(attr)));
                }
            }
        }
        for (owner, m) in &self.all_methods_ordered {
            for attr in &m.attrs {
                if attr.name == target_attr {
                    out.push(self.fn_info_val_ext(m, Some(owner), Some(attr)));
                }
            }
        }
        out
    }
}


mod eval;
mod expand;
mod hygiene;

pub use expand::{eval_comptime_in_fn, expand_comptime_and_macros};
use eval::*;
use expand::*;
use hygiene::*;
