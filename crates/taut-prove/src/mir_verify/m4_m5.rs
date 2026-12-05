//! MIR Verifier Milestone 4–5 Extension (`verify_program_via_mir_m5`).
//!
//! Extends the MIR CFG verifier (`taut_mir::lower_program_to_mir` + `verify_mir_fn`) with
//! strictly Fail-Closed Z3 SMT verification over:
//! 1. Arbitrarily nested records and record `where` invariants (assumed on params, proved on construction)
//! 2. Algebraic `enum` ADTs (`AllocEnum`, `EnumTagEq`, `EnumFieldLoad`) and tag-discriminated `match`
//! 3. `List[T]` length tracking (`len(xs) >= 0`) and mandatory bounds-safe indexing (`0 <= idx < len(xs)`)
//! 4. Exact IEEE-754 `Float`/`Float64` (`(_ FloatingPoint 11 53)`) and `Float32` (`(_ FloatingPoint 8 24)`)
//!    arithmetic with Fail-Closed `is_finite`/`NaN`/`Inf` enforcement
//! 5. Self-recursive `pure fn` with well-founded `@verify.decreases(measure)` termination + inductive `ensures`
//! 6. `inout` parameters with `old(...)` pre-state snapshots in `ensures`

use std::collections::{BTreeMap, BTreeSet};
use taut_mir::{
    BlockId, MirFunction, MirInst, MirProgram, MirTerminator, MirVal, lower_program_to_mir,
    verify_mir_fn,
};
use taut_syntax::*;

use crate::mir_verify::{
    I64_MAX_SMT, I64_MIN_SMT, MirFnVerifyResult, MirVerifyOutcome, MirVerifyReport,
    conjoin_cond, encode_cast_int_smt, encode_wrap64_add, encode_wrap64_neg,
    encode_wrap64_sub, topological_order_without_backedges,
};

fn implies_cond(rc: &str, formula: &str) -> String {
    if rc == "true" {
        formula.to_string()
    } else {
        format!("(=> {} {})", rc, formula)
    }
}
use crate::smt::{SmtOutcome, SmtSort, encode_smt_tdiv, encode_smt_tmod, smt_ident, solve_raw_smtlib};

#[derive(Debug, Clone, PartialEq, Eq)]
enum M5Shape {
    Int { bits: u8, signed: bool },
    Bool,
    Float64,
    Float32,
    Record {
        name: String,
        fields: BTreeMap<String, M5Shape>,
    },
    Enum {
        name: String,
        variants: Vec<(String, Vec<M5Shape>)>,
    },
    List {
        elem: Box<M5Shape>,
    },
}

impl M5Shape {
    fn smt_scalar_sort(&self) -> Option<(&'static str, SmtSort)> {
        match self {
            M5Shape::Int { .. } => Some(("Int", SmtSort::Int)),
            M5Shape::Bool => Some(("Bool", SmtSort::Bool)),
            M5Shape::Float64 => Some(("(_ FloatingPoint 11 53)", SmtSort::Float64)),
            M5Shape::Float32 => Some(("(_ FloatingPoint 8 24)", SmtSort::Float32)),
            _ => None,
        }
    }

    fn int_bounds_smt(&self) -> Option<(&'static str, &'static str)> {
        match self {
            M5Shape::Int { bits: 64, signed: true } => Some((I64_MIN_SMT, I64_MAX_SMT)),
            M5Shape::Int { bits: 32, signed: true } => Some(("(- 2147483648)", "2147483647")),
            M5Shape::Int { bits: 32, signed: false } => Some(("0", "4294967295")),
            M5Shape::Int { bits: 16, signed: true } => Some(("(- 32768)", "32767")),
            M5Shape::Int { bits: 16, signed: false } => Some(("0", "65535")),
            M5Shape::Int { bits: 8, signed: true } => Some(("(- 128)", "127")),
            M5Shape::Int { bits: 8, signed: false } => Some(("0", "255")),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
enum M5Sym {
    Int { term: String, bits: u8, signed: bool },
    Bool(String),
    Float { term: String, is_f32: bool },
    Record {
        name: String,
        fields: BTreeMap<String, M5Sym>,
    },
    Enum {
        name: String,
        tag: String,
        /// Per-variant payload symbolic values indexed by variant index.
        variants: Vec<(String, Vec<M5Sym>)>,
    },
    List {
        elem_shape: M5Shape,
        len: String,
        arr: String,
    },
}

impl M5Sym {
    fn shape(&self) -> M5Shape {
        match self {
            M5Sym::Int { bits, signed, .. } => M5Shape::Int {
                bits: *bits,
                signed: *signed,
            },
            M5Sym::Bool(_) => M5Shape::Bool,
            M5Sym::Float { is_f32: true, .. } => M5Shape::Float32,
            M5Sym::Float { is_f32: false, .. } => M5Shape::Float64,
            M5Sym::Record { name, fields } => M5Shape::Record {
                name: name.clone(),
                fields: fields.iter().map(|(k, v)| (k.clone(), v.shape())).collect(),
            },
            M5Sym::Enum { name, variants, .. } => M5Shape::Enum {
                name: name.clone(),
                variants: variants
                    .iter()
                    .map(|(vn, ps)| (vn.clone(), ps.iter().map(|p| p.shape()).collect()))
                    .collect(),
            },
            M5Sym::List { elem_shape, .. } => M5Shape::List {
                elem: Box::new(elem_shape.clone()),
            },
        }
    }

    fn as_int(&self) -> Result<&str, String> {
        match self {
            M5Sym::Int { term, .. } => Ok(term.as_str()),
            other => Err(format!("expected Int symbolic value, got {:?}", other.shape())),
        }
    }

    fn as_bool(&self) -> Result<&str, String> {
        match self {
            M5Sym::Bool(t) => Ok(t.as_str()),
            other => Err(format!("expected Bool symbolic value, got {:?}", other.shape())),
        }
    }
}

pub(super) struct M5Ctx<'a> {
    pub(super) decl_map: &'a BTreeMap<String, &'a FnDecl>,
    pub(super) type_aliases: &'a BTreeMap<String, &'a TypeAliasDecl>,
    pub(super) records: &'a BTreeMap<String, &'a RecordDecl>,
    pub(super) enums: &'a BTreeMap<String, &'a EnumDecl>,
    pub(super) consts: &'a BTreeMap<String, &'a ConstDecl>,
}

struct M5SmtBuilder {
    decls: Vec<String>,
    vars: BTreeMap<String, SmtSort>,
    assertions: Vec<String>,
    next_id: usize,
    uses_fp: bool,
    uses_array: bool,
}

impl M5SmtBuilder {
    fn new() -> Self {
        Self {
            decls: Vec::new(),
            vars: BTreeMap::new(),
            assertions: Vec::new(),
            next_id: 0,
            uses_fp: false,
            uses_array: false,
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("__m5_{}_{}", prefix, id)
    }

    fn decl_const(&mut self, name: String, smt_ty: &str, sort: Option<SmtSort>) -> String {
        self.decls.push(format!("(declare-const {} {})", name, smt_ty));
        if let Some(s) = sort {
            self.vars.insert(name.clone(), s);
        }
        name
    }

    fn assert_formula(&mut self, f: String) {
        self.assertions.push(f);
    }

    fn declare_shape(&mut self, prefix: &str, shape: &M5Shape, record_in_vars: bool) -> Result<M5Sym, String> {
        match shape {
            M5Shape::Int { bits, signed } => {
                let sym = self.decl_const(
                    prefix.to_string(),
                    "Int",
                    if record_in_vars { Some(SmtSort::Int) } else { None },
                );
                if let Some((lo, hi)) = shape.int_bounds_smt() {
                    self.assert_formula(format!("(and (<= {} {}) (<= {} {}))", lo, sym, sym, hi));
                }
                Ok(M5Sym::Int {
                    term: sym,
                    bits: *bits,
                    signed: *signed,
                })
            }
            M5Shape::Bool => {
                let sym = self.decl_const(
                    prefix.to_string(),
                    "Bool",
                    if record_in_vars { Some(SmtSort::Bool) } else { None },
                );
                Ok(M5Sym::Bool(sym))
            }
            M5Shape::Float64 => {
                self.uses_fp = true;
                let sym = self.decl_const(
                    prefix.to_string(),
                    "(_ FloatingPoint 11 53)",
                    if record_in_vars { Some(SmtSort::Float64) } else { None },
                );
                Ok(M5Sym::Float {
                    term: sym,
                    is_f32: false,
                })
            }
            M5Shape::Float32 => {
                self.uses_fp = true;
                let sym = self.decl_const(
                    prefix.to_string(),
                    "(_ FloatingPoint 8 24)",
                    if record_in_vars { Some(SmtSort::Float32) } else { None },
                );
                Ok(M5Sym::Float {
                    term: sym,
                    is_f32: true,
                })
            }
            M5Shape::Record { name, fields } => {
                let mut fsyms = BTreeMap::new();
                for (fname, fshape) in fields {
                    let fp = format!("{}__fld__{}", prefix, fname);
                    fsyms.insert(fname.clone(), self.declare_shape(&fp, fshape, record_in_vars)?);
                }
                Ok(M5Sym::Record {
                    name: name.clone(),
                    fields: fsyms,
                })
            }
            M5Shape::Enum { name, variants } => {
                let tag = self.decl_const(
                    format!("{}__tag", prefix),
                    "Int",
                    if record_in_vars { Some(SmtSort::Int) } else { None },
                );
                self.assert_formula(format!(
                    "(and (<= 0 {}) (< {} {}))",
                    tag,
                    tag,
                    variants.len()
                ));
                let mut vsyms = Vec::with_capacity(variants.len());
                for (vidx, (vname, pshapes)) in variants.iter().enumerate() {
                    let mut psyms = Vec::with_capacity(pshapes.len());
                    for (pidx, ps) in pshapes.iter().enumerate() {
                        let pp = format!("{}__v{}_p{}", prefix, vidx, pidx);
                        psyms.push(self.declare_shape(&pp, ps, record_in_vars)?);
                    }
                    vsyms.push((vname.clone(), psyms));
                }
                Ok(M5Sym::Enum {
                    name: name.clone(),
                    tag,
                    variants: vsyms,
                })
            }
            M5Shape::List { elem } => {
                self.uses_array = true;
                let Some((esmt, _)) = elem.smt_scalar_sort() else {
                    return Err("nested non-scalar List elements not yet supported in M5 MIR verifier".into());
                };
                if matches!(**elem, M5Shape::Float64 | M5Shape::Float32) {
                    self.uses_fp = true;
                }
                let len = self.decl_const(
                    format!("{}__len", prefix),
                    "Int",
                    if record_in_vars { Some(SmtSort::Int) } else { None },
                );
                self.assert_formula(format!("(<= 0 {})", len));
                let arr = self.decl_const(
                    format!("{}__arr", prefix),
                    &format!("(Array Int {})", esmt),
                    None,
                );
                Ok(M5Sym::List {
                    elem_shape: (**elem).clone(),
                    len,
                    arr,
                })
            }
        }
    }

    fn bind_fresh(&mut self, prefix: &str, smt_ty: &str, expr: String) -> String {
        let name = self.fresh(prefix);
        self.decl_const(name.clone(), smt_ty, None);
        self.assert_formula(format!("(= {} {})", name, expr));
        name
    }

    fn merge_sym(&mut self, cond: &str, t: &M5Sym, e: &M5Sym) -> Result<M5Sym, String> {
        match (t, e) {
            (
                M5Sym::Int {
                    term: lt,
                    bits,
                    signed,
                },
                M5Sym::Int { term: rt, .. },
            ) => {
                if lt == rt {
                    return Ok(M5Sym::Int {
                        term: lt.clone(),
                        bits: *bits,
                        signed: *signed,
                    });
                }
                let term = self.bind_fresh("phi", "Int", format!("(ite {} {} {})", cond, lt, rt));
                Ok(M5Sym::Int {
                    term,
                    bits: *bits,
                    signed: *signed,
                })
            }
            (M5Sym::Bool(lt), M5Sym::Bool(rt)) => {
                if lt == rt {
                    return Ok(M5Sym::Bool(lt.clone()));
                }
                let term = self.bind_fresh("phi", "Bool", format!("(ite {} {} {})", cond, lt, rt));
                Ok(M5Sym::Bool(term))
            }
            (
                M5Sym::Float {
                    term: lt,
                    is_f32: lf,
                },
                M5Sym::Float {
                    term: rt,
                    is_f32: rf,
                },
            ) if lf == rf => {
                if lt == rt {
                    return Ok(M5Sym::Float {
                        term: lt.clone(),
                        is_f32: *lf,
                    });
                }
                let smt_ty = if *lf {
                    "(_ FloatingPoint 8 24)"
                } else {
                    "(_ FloatingPoint 11 53)"
                };
                let term = self.bind_fresh("phi", smt_ty, format!("(ite {} {} {})", cond, lt, rt));
                Ok(M5Sym::Float { term, is_f32: *lf })
            }
            (
                M5Sym::Record {
                    name: ln,
                    fields: lf,
                },
                M5Sym::Record {
                    name: rn,
                    fields: rf,
                },
            ) if ln == rn => {
                let mut merged = BTreeMap::new();
                for (k, lv) in lf {
                    let rv = rf
                        .get(k)
                        .ok_or_else(|| format!("missing record field `{}` in branch merge", k))?;
                    merged.insert(k.clone(), self.merge_sym(cond, lv, rv)?);
                }
                Ok(M5Sym::Record {
                    name: ln.clone(),
                    fields: merged,
                })
            }
            (
                M5Sym::Enum {
                    name: ln,
                    tag: lt,
                    variants: lvs,
                },
                M5Sym::Enum {
                    name: rn,
                    tag: rt,
                    variants: rvs,
                },
            ) if ln == rn && lvs.len() == rvs.len() => {
                let mut merged_vs = Vec::with_capacity(lvs.len());
                for ((vn, lps), (_, rps)) in lvs.iter().zip(rvs.iter()) {
                    let mut mps = Vec::with_capacity(lps.len());
                    for (lp, rp) in lps.iter().zip(rps.iter()) {
                        mps.push(self.merge_sym(cond, lp, rp)?);
                    }
                    merged_vs.push((vn.clone(), mps));
                }
                let tag = if lt == rt {
                    lt.clone()
                } else {
                    self.bind_fresh("etag", "Int", format!("(ite {} {} {})", cond, lt, rt))
                };
                Ok(M5Sym::Enum {
                    name: ln.clone(),
                    tag,
                    variants: merged_vs,
                })
            }
            (
                M5Sym::List {
                    elem_shape: le,
                    len: ll,
                    arr: la,
                },
                M5Sym::List {
                    elem_shape: re,
                    len: rl,
                    arr: ra,
                },
            ) if le == re => {
                let len = if ll == rl {
                    ll.clone()
                } else {
                    self.bind_fresh("llen", "Int", format!("(ite {} {} {})", cond, ll, rl))
                };
                let arr = if la == ra {
                    la.clone()
                } else {
                    let esmt = le.smt_scalar_sort().map(|(s, _)| s).unwrap_or("Int");
                    self.bind_fresh(
                        "larr",
                        &format!("(Array Int {})", esmt),
                        format!("(ite {} {} {})", cond, la, ra),
                    )
                };
                Ok(M5Sym::List {
                    elem_shape: le.clone(),
                    len,
                    arr,
                })
            }
            _ => Err(format!(
                "incompatible branch merge shapes {:?} vs {:?}",
                t.shape(),
                e.shape()
            )),
        }
    }

    fn check_obligation(&self, obligation: &str) -> SmtOutcome {
        let mut script = String::with_capacity(2048);
        let logic = match (self.uses_fp, self.uses_array) {
            (true, true) => "ALL",
            (true, false) => "QF_FP",
            (false, true) => "QF_AUFLIA",
            (false, false) => "QF_NIA",
        };
        script.push_str(&format!("(set-logic {})\n", logic));
        script.push_str("(set-option :rlimit 4000000)\n");
        for d in &self.decls {
            script.push_str(d);
            script.push('\n');
        }
        for a in &self.assertions {
            script.push_str("(assert ");
            script.push_str(a);
            script.push_str(")\n");
        }
        script.push_str("(assert (not ");
        script.push_str(obligation);
        script.push_str("))\n");
        script.push_str("(check-sat)\n");
        script.push_str("(get-model)\n");
        solve_raw_smtlib(&script, &self.vars)
    }
}

fn format_fp_const(x: f64, is_f32: bool) -> Result<String, String> {
    if is_f32 {
        let bits = (x as f32).to_bits();
        Ok(format!("((_ to_fp 8 24) #x{:08x})", bits))
    } else {
        let bits = x.to_bits();
        Ok(format!("((_ to_fp 11 53) #x{:016x})", bits))
    }
}

fn resolve_m5_type(
    ty: &TypeExpr,
    ctx: &M5Ctx<'_>,
    depth: usize,
) -> Result<(M5Shape, Vec<Expr>), String> {
    if depth > 12 {
        return Err(format!("recursive/cyclic type `{}` exceeds M5 depth", ty.display_name()));
    }
    match ty {
        TypeExpr::Named { name, args, .. } => match name.as_str() {
            "Int" | "Int64" | "ISize" if args.is_empty() => {
                Ok((M5Shape::Int { bits: 64, signed: true }, Vec::new()))
            }
            "Int32" | "CInt" if args.is_empty() => {
                Ok((M5Shape::Int { bits: 32, signed: true }, Vec::new()))
            }
            "UInt32" | "CUInt" if args.is_empty() => {
                Ok((M5Shape::Int { bits: 32, signed: false }, Vec::new()))
            }
            "Int16" if args.is_empty() => {
                Ok((M5Shape::Int { bits: 16, signed: true }, Vec::new()))
            }
            "UInt16" if args.is_empty() => {
                Ok((M5Shape::Int { bits: 16, signed: false }, Vec::new()))
            }
            "Int8" if args.is_empty() => Ok((M5Shape::Int { bits: 8, signed: true }, Vec::new())),
            "UInt8" | "Byte" if args.is_empty() => {
                Ok((M5Shape::Int { bits: 8, signed: false }, Vec::new()))
            }
            "Bool" if args.is_empty() => Ok((M5Shape::Bool, Vec::new())),
            "Float" | "Float64" if args.is_empty() => Ok((M5Shape::Float64, Vec::new())),
            "Float32" if args.is_empty() => Ok((M5Shape::Float32, Vec::new())),
            "List" if args.len() == 1 => {
                let (eshape, _) = resolve_m5_type(&args[0], ctx, depth + 1)?;
                if eshape.smt_scalar_sort().is_none() {
                    return Err(format!(
                        "List element type `{}` not scalar in M5 MIR verifier",
                        args[0].display_name()
                    ));
                }
                Ok((M5Shape::List { elem: Box::new(eshape) }, Vec::new()))
            }
            other if args.is_empty() => {
                if let Some(ta) = ctx.type_aliases.get(other) {
                    if !ta.type_params.is_empty() || ta.variadic_param.is_some() {
                        return Err(format!("parameterized alias `{}` unsupported in M5", other));
                    }
                    let (base_shape, mut preds) = resolve_m5_type(&ta.base, ctx, depth + 1)?;
                    if let Some(p) = &ta.predicate {
                        preds.push(p.clone());
                    }
                    Ok((base_shape, preds))
                } else if let Some(rdecl) = ctx.records.get(other) {
                    if !rdecl.type_params.is_empty() {
                        return Err(format!("generic record `{}` unsupported in M5", other));
                    }
                    let mut fields = BTreeMap::new();
                    for f in &rdecl.fields {
                        let (fs, _) = resolve_m5_type(&f.ty, ctx, depth + 1)?;
                        fields.insert(f.name.clone(), fs);
                    }
                    Ok((
                        M5Shape::Record {
                            name: rdecl.name.clone(),
                            fields,
                        },
                        Vec::new(),
                    ))
                } else if let Some(edecl) = ctx.enums.get(other) {
                    if !edecl.type_params.is_empty() {
                        return Err(format!("generic enum `{}` unsupported in M5", other));
                    }
                    let mut variants = Vec::with_capacity(edecl.variants.len());
                    for v in &edecl.variants {
                        let mut psyms = Vec::with_capacity(v.fields.len());
                        for pty in &v.fields {
                            let (ps, _) = resolve_m5_type(&pty.ty, ctx, depth + 1)?;
                            psyms.push(ps);
                        }
                        variants.push((v.name.clone(), psyms));
                    }
                    Ok((
                        M5Shape::Enum {
                            name: edecl.name.clone(),
                            variants,
                        },
                        Vec::new(),
                    ))
                } else {
                    Err(format!("unknown type `{}` in M5 MIR verifier", other))
                }
            }
            _ => Err(format!("unsupported type `{}` in M5 MIR verifier", ty.display_name())),
        },
        _ => Err(format!("unsupported type `{}` in M5 MIR verifier", ty.display_name())),
    }
}

fn extract_decreases_attr(f: &FnDecl) -> Option<Expr> {
    for a in &f.attrs {
        if (a.name == "verify.decreases" || a.name == "decreases") && a.args.len() == 1 {
            return Some(a.args[0].value.clone());
        }
    }
    None
}

fn encode_m5_contract(
    expr: &Expr,
    env: &BTreeMap<String, M5Sym>,
    old_env: Option<&BTreeMap<String, M5Sym>>,
    self_val: Option<&M5Sym>,
    ctx: &M5Ctx<'_>,
    b: &mut M5SmtBuilder,
) -> Result<M5Sym, String> {
    match &expr.kind {
        ExprKind::Int(n) => Ok(M5Sym::Int {
            term: if *n < 0 {
                format!("(- {})", n.unsigned_abs())
            } else {
                n.to_string()
            },
            bits: 64,
            signed: true,
        }),
        ExprKind::Bool(v) => Ok(M5Sym::Bool(if *v { "true" } else { "false" }.into())),
        ExprKind::Float(x) => {
            b.uses_fp = true;
            Ok(M5Sym::Float {
                term: format_fp_const(*x, false)?,
                is_f32: false,
            })
        }
        ExprKind::Ident(name) => {
            if name == "self" {
                if let Some(sv) = self_val {
                    return Ok(sv.clone());
                }
            }
            if let Some(v) = env.get(name) {
                return Ok(v.clone());
            }
            if let Some(c) = ctx.consts.get(name) {
                return encode_m5_contract(&c.value, &BTreeMap::new(), None, None, ctx, b);
            }
            Err(format!("unresolved contract identifier `{}`", name))
        }
        ExprKind::Field { target, field } => {
            let tv = encode_m5_contract(target, env, old_env, self_val, ctx, b)?;
            match tv {
                M5Sym::Record { fields, name } => fields
                    .get(field)
                    .cloned()
                    .ok_or_else(|| format!("unknown field `{}.{}` in contract", name, field)),
                other => Err(format!(
                    "field `.{}` on non-record `{:?}` in contract",
                    field,
                    other.shape()
                )),
            }
        }
        ExprKind::Index { target, index } => {
            let tv = encode_m5_contract(target, env, old_env, self_val, ctx, b)?;
            let iv = encode_m5_contract(index, env, old_env, self_val, ctx, b)?;
            match tv {
                M5Sym::List { elem_shape, arr, .. } => {
                    let sel = format!("(select {} {})", arr, iv.as_int()?);
                    Ok(wrap_scalar_term(sel, &elem_shape))
                }
                other => Err(format!("indexing non-list `{:?}` in contract", other.shape())),
            }
        }
        ExprKind::Old(inner) => {
            let oenv = old_env.ok_or("`old(...)` only valid inside `ensures`")?;
            encode_m5_contract(inner, oenv, None, None, ctx, b)
        }
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(cname) = &callee.kind {
                if cname == "old" && args.len() == 1 {
                    let oenv = old_env.ok_or("`old(...)` only valid inside `ensures`")?;
                    return encode_m5_contract(&args[0].value, oenv, None, None, ctx, b);
                }
                if cname == "len" && args.len() == 1 {
                    let lv = encode_m5_contract(&args[0].value, env, old_env, self_val, ctx, b)?;
                    if let M5Sym::List { len, .. } = lv {
                        return Ok(M5Sym::Int {
                            term: len,
                            bits: 64,
                            signed: true,
                        });
                    }
                    return Err("`len(...)` requires List argument in M5 contract".into());
                }
                if cname == "is_finite" && args.len() == 1 {
                    let fv = encode_m5_contract(&args[0].value, env, old_env, self_val, ctx, b)?;
                    if let M5Sym::Float { term, .. } = fv {
                        b.uses_fp = true;
                        return Ok(M5Sym::Bool(format!(
                            "(not (or (fp.isNaN {}) (fp.isInfinite {})))",
                            term, term
                        )));
                    }
                    return Err("`is_finite(...)` requires Float argument".into());
                }
                if cname == "is_nan" && args.len() == 1 {
                    let fv = encode_m5_contract(&args[0].value, env, old_env, self_val, ctx, b)?;
                    if let M5Sym::Float { term, .. } = fv {
                        b.uses_fp = true;
                        return Ok(M5Sym::Bool(format!("(fp.isNaN {})", term)));
                    }
                    return Err("`is_nan(...)` requires Float argument".into());
                }
            }
            Err("unsupported call in M5 contract expression".into())
        }
        ExprKind::Unary { op, expr: inner } => {
            let v = encode_m5_contract(inner, env, old_env, self_val, ctx, b)?;
            match (op, v) {
                (UnOp::Neg, M5Sym::Int { term, bits, signed }) => Ok(M5Sym::Int {
                    term: encode_wrap64_neg(&term),
                    bits,
                    signed,
                }),
                (UnOp::Neg, M5Sym::Float { term, is_f32 }) => Ok(M5Sym::Float {
                    term: format!("(fp.neg {})", term),
                    is_f32,
                }),
                (UnOp::Not, M5Sym::Bool(t)) => Ok(M5Sym::Bool(format!("(not {})", t))),
                _ => Err("unsupported unary op in M5 contract".into()),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let lv = encode_m5_contract(left, env, old_env, self_val, ctx, b)?;
            let rv = encode_m5_contract(right, env, old_env, self_val, ctx, b)?;
            encode_m5_binop_ast(*op, lv, rv, b)
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let cv = encode_m5_contract(cond, env, old_env, self_val, ctx, b)?;
            let tb = then_block
                .tail
                .as_ref()
                .ok_or("if contract branch needs tail expr")?;
            let eb = else_branch
                .as_ref()
                .ok_or("if contract needs else branch")?;
            let tv = encode_m5_contract(tb, env, old_env, self_val, ctx, b)?;
            let ev = encode_m5_contract(eb, env, old_env, self_val, ctx, b)?;
            b.merge_sym(cv.as_bool()?, &tv, &ev)
        }
        _ => Err("unsupported expression in M5 contract".into()),
    }
}

fn wrap_scalar_term(term: String, shape: &M5Shape) -> M5Sym {
    match shape {
        M5Shape::Int { bits, signed } => M5Sym::Int {
            term,
            bits: *bits,
            signed: *signed,
        },
        M5Shape::Bool => M5Sym::Bool(term),
        M5Shape::Float64 => M5Sym::Float { term, is_f32: false },
        M5Shape::Float32 => M5Sym::Float { term, is_f32: true },
        _ => M5Sym::Int {
            term,
            bits: 64,
            signed: true,
        },
    }
}

fn encode_m5_binop_ast(
    op: BinOp,
    lv: M5Sym,
    rv: M5Sym,
    b: &mut M5SmtBuilder,
) -> Result<M5Sym, String> {
    match (lv, rv) {
        (M5Sym::Int { term: l, .. }, M5Sym::Int { term: r, .. }) => match op {
            BinOp::Add => Ok(M5Sym::Int {
                term: format!("(+ {} {})", l, r),
                bits: 64,
                signed: true,
            }),
            BinOp::Sub => Ok(M5Sym::Int {
                term: format!("(- {} {})", l, r),
                bits: 64,
                signed: true,
            }),
            BinOp::Mul => Ok(M5Sym::Int {
                term: format!("(* {} {})", l, r),
                bits: 64,
                signed: true,
            }),
            BinOp::Div => Ok(M5Sym::Int {
                term: encode_smt_tdiv(&l, &r),
                bits: 64,
                signed: true,
            }),
            BinOp::Mod => Ok(M5Sym::Int {
                term: encode_smt_tmod(&l, &r),
                bits: 64,
                signed: true,
            }),
            BinOp::Eq => Ok(M5Sym::Bool(format!("(= {} {})", l, r))),
            BinOp::Ne => Ok(M5Sym::Bool(format!("(not (= {} {}))", l, r))),
            BinOp::Lt => Ok(M5Sym::Bool(format!("(< {} {})", l, r))),
            BinOp::Le => Ok(M5Sym::Bool(format!("(<= {} {})", l, r))),
            BinOp::Gt => Ok(M5Sym::Bool(format!("(> {} {})", l, r))),
            BinOp::Ge => Ok(M5Sym::Bool(format!("(>= {} {})", l, r))),
            _ => Err(format!("unsupported int binop {:?} in M5 contract", op)),
        },
        (M5Sym::Bool(l), M5Sym::Bool(r)) => match op {
            BinOp::And => Ok(M5Sym::Bool(format!("(and {} {})", l, r))),
            BinOp::Or => Ok(M5Sym::Bool(format!("(or {} {})", l, r))),
            BinOp::Implies => Ok(M5Sym::Bool(format!("(=> {} {})", l, r))),
            BinOp::Eq => Ok(M5Sym::Bool(format!("(= {} {})", l, r))),
            BinOp::Ne => Ok(M5Sym::Bool(format!("(not (= {} {}))", l, r))),
            _ => Err(format!("unsupported bool binop {:?} in M5 contract", op)),
        },
        (
            M5Sym::Float {
                term: l,
                is_f32: lf,
            },
            M5Sym::Float {
                term: r,
                is_f32: rf,
            },
        ) => {
            b.uses_fp = true;
            let (lt, rt, is_f32) = if lf == rf {
                (l, r, lf)
            } else if lf {
                (l, format!("((_ to_fp 8 24) RNE {})", r), true)
            } else {
                (format!("((_ to_fp 8 24) RNE {})", l), r, true)
            };
            match op {
                BinOp::Add => Ok(M5Sym::Float {
                    term: format!("(fp.add RNE {} {})", lt, rt),
                    is_f32,
                }),
                BinOp::Sub => Ok(M5Sym::Float {
                    term: format!("(fp.sub RNE {} {})", lt, rt),
                    is_f32,
                }),
                BinOp::Mul => Ok(M5Sym::Float {
                    term: format!("(fp.mul RNE {} {})", lt, rt),
                    is_f32,
                }),
                BinOp::Div => Ok(M5Sym::Float {
                    term: format!("(fp.div RNE {} {})", lt, rt),
                    is_f32,
                }),
                BinOp::Eq => Ok(M5Sym::Bool(format!("(fp.eq {} {})", lt, rt))),
                BinOp::Ne => Ok(M5Sym::Bool(format!("(not (fp.eq {} {}))", lt, rt))),
                BinOp::Lt => Ok(M5Sym::Bool(format!("(fp.lt {} {})", lt, rt))),
                BinOp::Le => Ok(M5Sym::Bool(format!("(fp.leq {} {})", lt, rt))),
                BinOp::Gt => Ok(M5Sym::Bool(format!("(fp.gt {} {})", lt, rt))),
                BinOp::Ge => Ok(M5Sym::Bool(format!("(fp.geq {} {})", lt, rt))),
                _ => Err(format!("unsupported float binop {:?} in M5 contract", op)),
            }
        }
        (a, c) => Err(format!(
            "mismatched contract binop operands {:?} vs {:?}",
            a.shape(),
            c.shape()
        )),
    }
}

fn assume_record_invariants(
    val: &M5Sym,
    ctx: &M5Ctx<'_>,
    b: &mut M5SmtBuilder,
) -> Result<(), String> {
    if let M5Sym::Record { name, fields } = val {
        for fv in fields.values() {
            assume_record_invariants(fv, ctx, b)?;
        }
        if let Some(rdecl) = ctx.records.get(name) {
            for f in &rdecl.fields {
                if let Some(fp) = &f.predicate {
                    if let Some(fv) = fields.get(&f.name) {
                        let pred = encode_m5_contract(fp, fields, None, Some(fv), ctx, b)?;
                        b.assert_formula(pred.as_bool()?.to_string());
                    }
                }
            }
            for wc in &rdecl.where_clauses {
                let pred = encode_m5_contract(wc, fields, None, Some(val), ctx, b)?;
                b.assert_formula(pred.as_bool()?.to_string());
            }
        }
    }
    Ok(())
}

fn collect_record_obligations(
    rc: &str,
    val: &M5Sym,
    ctx: &M5Ctx<'_>,
    b: &mut M5SmtBuilder,
    obligations: &mut Vec<(String, String)>,
) -> Result<(), String> {
    if let M5Sym::Record { name, fields } = val {
        if let Some(rdecl) = ctx.records.get(name) {
            for f in &rdecl.fields {
                if let Some(fp) = &f.predicate {
                    if let Some(fv) = fields.get(&f.name) {
                        let pred = encode_m5_contract(fp, fields, None, Some(fv), ctx, b)?;
                        obligations.push((
                            format!("record `{}.{}` field invariant", name, f.name),
                            implies_cond(rc, pred.as_bool()?),
                        ));
                    }
                }
            }
            for wc in &rdecl.where_clauses {
                let pred = encode_m5_contract(wc, fields, None, Some(val), ctx, b)?;
                obligations.push((
                    format!("record `{}` where invariant", name),
                    implies_cond(rc, pred.as_bool()?),
                ));
            }
        }
    }
    Ok(())
}

fn clean_m5_model(raw: BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        if let Some(pname) = k.strip_prefix("__m5_p_") {
            out.insert(
                pname
                    .replace("__fld__", ".")
                    .replace("__len", ".len")
                    .replace("__tag", ".tag"),
                v,
            );
        }
    }
    out
}

/// Runs Milestone 4–5 MIR verification across every top-level function in `program`.
pub fn verify_program_via_mir_m5(program: &Program) -> MirVerifyReport {
    let mir_prog: MirProgram = lower_program_to_mir(program);
    let mut decl_map = BTreeMap::new();
    let mut type_aliases = BTreeMap::new();
    let mut records = BTreeMap::new();
    let mut enums = BTreeMap::new();
    let mut consts = BTreeMap::new();
    for item in &program.items {
        match item {
            Item::Fn(f) => {
                decl_map.insert(f.name.clone(), f);
            }
            Item::TypeAlias(ta) => {
                type_aliases.insert(ta.name.clone(), ta);
            }
            Item::Record(r) => {
                records.insert(r.name.clone(), r);
            }
            Item::Enum(e) => {
                enums.insert(e.name.clone(), e);
            }
            Item::Const(c) => {
                consts.insert(c.name.clone(), c);
            }
            _ => {}
        }
    }
    let ctx = M5Ctx {
        decl_map: &decl_map,
        type_aliases: &type_aliases,
        records: &records,
        enums: &enums,
        consts: &consts,
    };
    let mut results = Vec::new();
    for mf in &mir_prog.functions {
        let Some(decl) = decl_map.get(&mf.name).copied() else {
            continue;
        };
        let outcome = verify_single_fn_m5(decl, mf, &ctx, false);
        results.push(MirFnVerifyResult {
            fn_name: mf.name.clone(),
            outcome,
        });
    }
    MirVerifyReport { results }
}

pub(super) fn verify_single_fn_via_mir_m5_hybrid(
    decl: &FnDecl,
    mf: &MirFunction,
    ctx: &M5Ctx<'_>,
) -> MirVerifyOutcome {
    verify_single_fn_m5(decl, mf, ctx, true)
}

fn verify_single_fn_m5(
    decl: &FnDecl,
    mf: &MirFunction,
    ctx: &M5Ctx<'_>,
    require_post_contract: bool,
) -> MirVerifyOutcome {
    if !decl.type_params.is_empty() || decl.is_ghost {
        return MirVerifyOutcome::Unsupported("generic or ghost fn".into());
    }
    if let Err(ir_errs) = verify_mir_fn(mf) {
        return MirVerifyOutcome::IrInvalid(ir_errs.into_iter().map(|e| e.message).collect());
    }
    if !mf.loops.is_empty() {
        return MirVerifyOutcome::Unsupported(
            "loops are verified by Milestone-3 loop driver; M5 covers DAG/ADT/List/Float/Recursion/Inout".into(),
        );
    }
    if mf.blocks.is_empty() || mf.blocks.len() > 256 {
        return MirVerifyOutcome::Unsupported("empty or oversized MIR CFG in M5".into());
    }
    for bb in &mf.blocks {
        for inst in &bb.insts {
            if let MirInst::Unsupported { reason, .. } = inst {
                if reason != "non-exhaustive match fallthrough" {
                    return MirVerifyOutcome::Unsupported(reason.clone());
                }
            }
        }
    }

    let mut b = M5SmtBuilder::new();
    let mut entry_env: BTreeMap<String, M5Sym> = BTreeMap::new();
    let mut inout_params: Vec<String> = Vec::new();
    for p in &decl.params {
        let (pshape, ppreds) = match resolve_m5_type(&p.effective_type(), ctx, 0) {
            Ok(v) => v,
            Err(r) => return MirVerifyOutcome::Unsupported(r),
        };
        let pkey = format!("__m5_p_{}", smt_ident(&p.name));
        let psym = match b.declare_shape(&pkey, &pshape, true) {
            Ok(v) => v,
            Err(r) => return MirVerifyOutcome::Unsupported(r),
        };
        if let Err(r) = assume_record_invariants(&psym, ctx, &mut b) {
            return MirVerifyOutcome::Unsupported(r);
        }
        for pred in &ppreds {
            match encode_m5_contract(pred, &BTreeMap::new(), None, Some(&psym), ctx, &mut b) {
                Ok(pv) => match pv.as_bool() {
                    Ok(pb) => b.assert_formula(pb.to_string()),
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                },
                Err(r) => return MirVerifyOutcome::Unsupported(r),
            }
        }
        if let Some(pp) = &p.predicate {
            match encode_m5_contract(pp, &entry_env, None, Some(&psym), ctx, &mut b) {
                Ok(pv) => match pv.as_bool() {
                    Ok(pb) => b.assert_formula(pb.to_string()),
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                },
                Err(r) => return MirVerifyOutcome::Unsupported(r),
            }
        }
        if p.is_inout {
            inout_params.push(p.name.clone());
        }
        entry_env.insert(p.name.clone(), psym);
    }

    let ret_resolved: Option<(M5Shape, Vec<Expr>)> = match &decl.ret_ty {
        Some(rt) => match resolve_m5_type(rt, ctx, 0) {
            Ok(v) => Some(v),
            Err(r) => return MirVerifyOutcome::Unsupported(r),
        },
        None => None,
    };
    let has_ret_refinement = ret_resolved
        .as_ref()
        .is_some_and(|(_, preds)| !preds.is_empty());
    let decreases_expr = extract_decreases_attr(decl);
    if require_post_contract
        && decl.ensures.is_empty()
        && !has_ret_refinement
        && decreases_expr.is_none()
    {
        return MirVerifyOutcome::Unsupported("no postconditions or return refinement".into());
    }

    for req in &decl.requires {
        match encode_m5_contract(req, &entry_env, None, None, ctx, &mut b) {
            Ok(rv) => match rv.as_bool() {
                Ok(rb) => b.assert_formula(rb.to_string()),
                Err(r) => return MirVerifyOutcome::Unsupported(r),
            },
            Err(r) => return MirVerifyOutcome::Unsupported(r),
        }
    }

    let entry_decreases_term: Option<String> = if let Some(ref dec_e) = decreases_expr {
        match encode_m5_contract(dec_e, &entry_env, None, None, ctx, &mut b)
            .and_then(|v| v.as_int().map(|s| s.to_string()))
        {
            Ok(t) => Some(t),
            Err(r) => return MirVerifyOutcome::Unsupported(r),
        }
    } else {
        None
    };

    let (topo, _) = match topological_order_without_backedges(mf) {
        Ok(t) => t,
        Err(r) => return MirVerifyOutcome::Unsupported(r),
    };
    let bb_idx_map: BTreeMap<BlockId, usize> = mf
        .blocks
        .iter()
        .enumerate()
        .map(|(i, bb)| (bb.id, i))
        .collect();

    struct InEdge {
        cond: String,
        args: Vec<M5Sym>,
        slots: BTreeMap<String, M5Sym>,
    }
    let mut incoming: BTreeMap<usize, Vec<InEdge>> = BTreeMap::new();
    let mut val_syms: BTreeMap<MirVal, M5Sym> = BTreeMap::new();
    let mut obligations: Vec<(String, String)> = Vec::new();
    let mut mul_obligations: Vec<(String, String)> = Vec::new();
    let mut returns: Vec<(String, Option<M5Sym>, BTreeMap<String, M5Sym>)> = Vec::new();

    for &bb_idx in &topo {
        let bb = &mf.blocks[bb_idx];
        let (rc, mut slots) = if bb_idx == 0 {
            ("true".to_string(), entry_env.clone())
        } else {
            let Some(edges) = incoming.get(&bb_idx) else {
                continue;
            };
            if edges.is_empty() {
                continue;
            }
            let rc = if edges.len() == 1 {
                edges[0].cond.clone()
            } else {
                let raw_or = format!(
                    "(or {})",
                    edges
                        .iter()
                        .map(|e| e.cond.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
                b.bind_fresh("rc", "Bool", raw_or)
            };
            // Merge block params across incoming edges.
            for (pidx, bp) in bb.params.iter().enumerate() {
                let mut acc = edges[0].args[pidx].clone();
                for edge in &edges[1..] {
                    match b.merge_sym(&edge.cond, &edge.args[pidx], &acc) {
                        Ok(m) => acc = m,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    }
                }
                val_syms.insert(bp.val, acc);
            }
            // Merge local slots across incoming edges.
            let mut all_keys = BTreeSet::new();
            for e in edges {
                all_keys.extend(e.slots.keys().cloned());
            }
            let mut merged_slots = BTreeMap::new();
            for k in all_keys {
                let present: Vec<&InEdge> =
                    edges.iter().filter(|e| e.slots.contains_key(&k)).collect();
                if present.is_empty() {
                    continue;
                }
                let mut acc = present[0].slots[&k].clone();
                for edge in &present[1..] {
                    match b.merge_sym(&edge.cond, &edge.slots[&k], &acc) {
                        Ok(m) => acc = m,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    }
                }
                merged_slots.insert(k, acc);
            }
            (rc, merged_slots)
        };

        let mut block_dead = false;
        for inst in &bb.insts {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    let term = if *val < 0 {
                        format!("(- {})", val.unsigned_abs())
                    } else {
                        val.to_string()
                    };
                    val_syms.insert(
                        *dst,
                        M5Sym::Int {
                            term,
                            bits: 64,
                            signed: true,
                        },
                    );
                }
                MirInst::ConstBool { dst, val } => {
                    val_syms.insert(*dst, M5Sym::Bool(if *val { "true" } else { "false" }.into()));
                }
                MirInst::ConstFloat { dst, val } => {
                    b.uses_fp = true;
                    let term = match format_fp_const(*val, false) {
                        Ok(t) => t,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    };
                    val_syms.insert(*dst, M5Sym::Float { term, is_f32: false });
                }
                MirInst::ConstUnit { dst } => {
                    val_syms.insert(
                        *dst,
                        M5Sym::Int {
                            term: "0".into(),
                            bits: 64,
                            signed: true,
                        },
                    );
                }
                MirInst::LoadLocal { dst, name, .. } => {
                    let Some(sv) = slots.get(name).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "uninitialized local slot `{}` in M5",
                            name
                        ));
                    };
                    val_syms.insert(*dst, sv);
                }
                MirInst::StoreLocal { name, val } => {
                    let Some(sv) = val_syms.get(val).cloned() else {
                        return MirVerifyOutcome::Unsupported("missing SSA value for StoreLocal".into());
                    };
                    slots.insert(name.clone(), sv);
                }
                MirInst::UnaryOp {
                    dst, op, operand, ..
                } => {
                    let Some(ov) = val_syms.get(operand).cloned() else {
                        return MirVerifyOutcome::Unsupported("missing unary operand".into());
                    };
                    let res = match (op.as_str(), ov) {
                        ("Neg" | "-", M5Sym::Int { term, bits, signed }) => M5Sym::Int {
                            term: encode_wrap64_neg(&term),
                            bits,
                            signed,
                        },
                        ("Neg" | "-", M5Sym::Float { term, is_f32 }) => M5Sym::Float {
                            term: format!("(fp.neg {})", term),
                            is_f32,
                        },
                        ("Not" | "!", M5Sym::Bool(t)) => M5Sym::Bool(format!("(not {})", t)),
                        _ => return MirVerifyOutcome::Unsupported(format!("unsupported unary op `{}`", op)),
                    };
                    val_syms.insert(*dst, res);
                }
                MirInst::BinOp {
                    dst, op, lhs, rhs, ..
                } => {
                    let (Some(lv), Some(rv)) = (val_syms.get(lhs).cloned(), val_syms.get(rhs).cloned()) else {
                        return MirVerifyOutcome::Unsupported("missing binary operands".into());
                    };
                    let res = match encode_m5_mir_binop(
                        op,
                        lv,
                        rv,
                        &rc,
                        &mut b,
                        &mut obligations,
                        &mut mul_obligations,
                    ) {
                        Ok(v) => v,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    };
                    val_syms.insert(*dst, res);
                }
                MirInst::CastInt {
                    dst,
                    operand,
                    bits,
                    signed,
                } => {
                    let Some(M5Sym::Int { term, .. }) = val_syms.get(operand) else {
                        return MirVerifyOutcome::Unsupported("CastInt on non-Int".into());
                    };
                    let casted = match encode_cast_int_smt(term, *bits, *signed) {
                        Ok(t) => t,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    };
                    val_syms.insert(
                        *dst,
                        M5Sym::Int {
                            term: casted,
                            bits: *bits,
                            signed: *signed,
                        },
                    );
                }
                MirInst::AllocRecord {
                    dst,
                    record,
                    fields,
                    ..
                } => {
                    let mut fsyms = BTreeMap::new();
                    for (fname, fval) in fields {
                        let Some(sv) = val_syms.get(fval).cloned() else {
                            return MirVerifyOutcome::Unsupported("missing record field val".into());
                        };
                        fsyms.insert(fname.clone(), sv);
                    }
                    let rec_sym = M5Sym::Record {
                        name: record.clone(),
                        fields: fsyms,
                    };
                    if let Err(r) =
                        collect_record_obligations(&rc, &rec_sym, ctx, &mut b, &mut obligations)
                    {
                        return MirVerifyOutcome::Unsupported(r);
                    }
                    val_syms.insert(*dst, rec_sym);
                }
                MirInst::FieldLoad {
                    dst, target, field, ..
                } => {
                    let Some(M5Sym::Record { fields, .. }) = val_syms.get(target) else {
                        return MirVerifyOutcome::Unsupported("FieldLoad on non-Record".into());
                    };
                    let Some(fv) = fields.get(field).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!("missing field `{}`", field));
                    };
                    val_syms.insert(*dst, fv);
                }
                MirInst::FieldStore {
                    dst,
                    target,
                    field,
                    val,
                } => {
                    let (Some(M5Sym::Record { name, fields }), Some(fv)) =
                        (val_syms.get(target).cloned(), val_syms.get(val).cloned())
                    else {
                        return MirVerifyOutcome::Unsupported("FieldStore on non-Record".into());
                    };
                    let mut new_fields = fields;
                    new_fields.insert(field.clone(), fv);
                    let updated = M5Sym::Record {
                        name,
                        fields: new_fields,
                    };
                    if let Err(r) =
                        collect_record_obligations(&rc, &updated, ctx, &mut b, &mut obligations)
                    {
                        return MirVerifyOutcome::Unsupported(r);
                    }
                    val_syms.insert(*dst, updated);
                }
                MirInst::AllocEnum {
                    dst,
                    enum_name,
                    variant,
                    fields,
                } => {
                    let Some(edecl) = ctx.enums.get(enum_name) else {
                        return MirVerifyOutcome::Unsupported(format!("unknown enum `{}`", enum_name));
                    };
                    let (eshape, _) = match resolve_m5_type(
                        &TypeExpr::Named {
                            name: enum_name.clone(),
                            version: None,
                            args: Vec::new(),
                            span: Span::default(),
                        },
                        ctx,
                        0,
                    ) {
                        Ok(v) => v,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    };
                    let M5Shape::Enum {
                        variants: vshapes, ..
                    } = eshape
                    else {
                        return MirVerifyOutcome::Unsupported("expected Enum shape".into());
                    };
                    let Some(vidx) = edecl.variants.iter().position(|v| v.name == *variant) else {
                        return MirVerifyOutcome::Unsupported(format!("unknown variant `{}`", variant));
                    };
                    let mut vsyms = Vec::with_capacity(vshapes.len());
                    for (i, (vn, pshapes)) in vshapes.iter().enumerate() {
                        if i == vidx {
                            let mut ps = Vec::with_capacity(fields.len());
                            for fv in fields {
                                let Some(sv) = val_syms.get(fv).cloned() else {
                                    return MirVerifyOutcome::Unsupported("missing enum payload".into());
                                };
                                ps.push(sv);
                            }
                            vsyms.push((vn.clone(), ps));
                        } else {
                            let mut ps = Vec::with_capacity(pshapes.len());
                            for ps_shape in pshapes {
                                let pfx = b.fresh("ep");
                                match b.declare_shape(&pfx, ps_shape, false) {
                                    Ok(sv) => ps.push(sv),
                                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                                }
                            }
                            vsyms.push((vn.clone(), ps));
                        }
                    }
                    val_syms.insert(
                        *dst,
                        M5Sym::Enum {
                            name: enum_name.clone(),
                            tag: vidx.to_string(),
                            variants: vsyms,
                        },
                    );
                }
                MirInst::EnumTagEq {
                    dst,
                    target,
                    variant,
                } => {
                    let Some(M5Sym::Enum {
                        tag, variants, ..
                    }) = val_syms.get(target)
                    else {
                        return MirVerifyOutcome::Unsupported("EnumTagEq on non-Enum".into());
                    };
                    let Some(vidx) = variants.iter().position(|(vn, _)| vn == variant) else {
                        return MirVerifyOutcome::Unsupported(format!("unknown variant `{}`", variant));
                    };
                    val_syms.insert(*dst, M5Sym::Bool(format!("(= {} {})", tag, vidx)));
                }
                MirInst::EnumFieldLoad {
                    dst,
                    target,
                    index,
                    ..
                } => {
                    let Some(M5Sym::Enum {
                        tag, variants, ..
                    }) = val_syms.get(target).cloned()
                    else {
                        return MirVerifyOutcome::Unsupported("EnumFieldLoad on non-Enum".into());
                    };
                    let matching: Vec<(usize, M5Sym)> = variants
                        .iter()
                        .enumerate()
                        .filter_map(|(vi, (_, ps))| ps.get(*index).cloned().map(|p| (vi, p)))
                        .collect();
                    if matching.is_empty() {
                        return MirVerifyOutcome::Unsupported("EnumFieldLoad out of range".into());
                    }
                    let mut acc = matching[0].1.clone();
                    for (vi, psym) in &matching[1..] {
                        if psym.shape() == acc.shape() {
                            match b.merge_sym(&format!("(= {} {})", tag, vi), psym, &acc) {
                                Ok(m) => acc = m,
                                Err(r) => return MirVerifyOutcome::Unsupported(r),
                            }
                        }
                    }
                    val_syms.insert(*dst, acc);
                }
                MirInst::AllocList { dst, elems } => {
                    b.uses_array = true;
                    let elem_syms: Vec<M5Sym> = match elems
                        .iter()
                        .map(|e| {
                            val_syms
                                .get(e)
                                .cloned()
                                .ok_or_else(|| "missing list elem".to_string())
                        })
                        .collect::<Result<Vec<_>, _>>()
                    {
                        Ok(v) => v,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    };
                    let eshape = elem_syms
                        .first()
                        .map(|e| e.shape())
                        .unwrap_or(M5Shape::Int {
                            bits: 64,
                            signed: true,
                        });
                    let Some((esmt, _)) = eshape.smt_scalar_sort() else {
                        return MirVerifyOutcome::Unsupported("non-scalar AllocList element".into());
                    };
                    let base_arr = b.fresh("larr");
                    let mut arr_term =
                        b.decl_const(base_arr, &format!("(Array Int {})", esmt), None);
                    for (i, es) in elem_syms.iter().enumerate() {
                        let eterm = match es {
                            M5Sym::Int { term, .. } | M5Sym::Float { term, .. } => term.clone(),
                            M5Sym::Bool(t) => t.clone(),
                            _ => return MirVerifyOutcome::Unsupported("non-scalar list elem".into()),
                        };
                        arr_term = format!("(store {} {} {})", arr_term, i, eterm);
                    }
                    val_syms.insert(
                        *dst,
                        M5Sym::List {
                            elem_shape: eshape,
                            len: elem_syms.len().to_string(),
                            arr: arr_term,
                        },
                    );
                }
                MirInst::LoadIndex {
                    dst, target, index, ..
                } => {
                    let (Some(M5Sym::List { elem_shape, len, arr }), Some(iv)) =
                        (val_syms.get(target).cloned(), val_syms.get(index).cloned())
                    else {
                        return MirVerifyOutcome::Unsupported("LoadIndex on non-List".into());
                    };
                    let idx_t = match iv.as_int() {
                        Ok(t) => t,
                        Err(r) => return MirVerifyOutcome::Unsupported(r),
                    };
                    obligations.push((
                        "list index bounds check (0 <= idx < len)".into(),
                        implies_cond(&rc, &format!("(and (<= 0 {}) (< {} {}))", idx_t, idx_t, len)),
                    ));
                    let sel = format!("(select {} {})", arr, idx_t);
                    val_syms.insert(*dst, wrap_scalar_term(sel, &elem_shape));
                }
                MirInst::Call {
                    dst, callee, args, ..
                } => {
                    if callee == "len" && args.len() == 1 {
                        let Some(M5Sym::List { len, .. }) = val_syms.get(&args[0]) else {
                            return MirVerifyOutcome::Unsupported("len() on non-List".into());
                        };
                        val_syms.insert(
                            *dst,
                            M5Sym::Int {
                                term: len.clone(),
                                bits: 64,
                                signed: true,
                            },
                        );
                    } else if callee == "is_finite" && args.len() == 1 {
                        let Some(M5Sym::Float { term, .. }) = val_syms.get(&args[0]) else {
                            return MirVerifyOutcome::Unsupported("is_finite() on non-Float".into());
                        };
                        b.uses_fp = true;
                        val_syms.insert(
                            *dst,
                            M5Sym::Bool(format!(
                                "(not (or (fp.isNaN {}) (fp.isInfinite {})))",
                                term, term
                            )),
                        );
                    } else if let Some(cdecl) = ctx.decl_map.get(callee).copied() {
                        if !cdecl.is_pure {
                            return MirVerifyOutcome::Unsupported(format!(
                                "impure callee `{}` unsupported in M5",
                                callee
                            ));
                        }
                        if cdecl.params.len() != args.len() {
                            return MirVerifyOutcome::Unsupported("call arity mismatch".into());
                        }
                        let mut call_env = BTreeMap::new();
                        for (p, av) in cdecl.params.iter().zip(args.iter()) {
                            let Some(sv) = val_syms.get(av).cloned() else {
                                return MirVerifyOutcome::Unsupported("missing call arg".into());
                            };
                            call_env.insert(p.name.clone(), sv);
                        }
                        // Self-recursive call: enforce well-founded `@verify.decreases(measure)`!
                        if callee == &decl.name {
                            let (Some(dec_e), Some(entry_m)) =
                                (&decreases_expr, &entry_decreases_term)
                            else {
                                return MirVerifyOutcome::Unsupported(
                                    "recursive pure fn requires `@verify.decreases(measure)` in M5".into(),
                                );
                            };
                            let call_m = match encode_m5_contract(
                                dec_e, &call_env, None, None, ctx, &mut b,
                            )
                            .and_then(|v| v.as_int().map(|s| s.to_string()))
                            {
                                Ok(t) => t,
                                Err(r) => return MirVerifyOutcome::Unsupported(r),
                            };
                            obligations.push((
                                format!("recursive decreases non-negative on entry of `{}`", callee),
                                implies_cond(&rc, &format!("(>= {} 0)", entry_m)),
                            ));
                            obligations.push((
                                format!("recursive decreases non-negative at call to `{}`", callee),
                                implies_cond(&rc, &format!("(>= {} 0)", call_m)),
                            ));
                            obligations.push((
                                format!("recursive decreases strictly decreasing at call to `{}`", callee),
                                implies_cond(&rc, &format!("(< {} {})", call_m, entry_m)),
                            ));
                        }
                        // Check callee `requires` & param refinements at call site.
                        for req in &cdecl.requires {
                            match encode_m5_contract(req, &call_env, None, None, ctx, &mut b)
                                .and_then(|v| v.as_bool().map(|s| s.to_string()))
                            {
                                Ok(rb) => obligations.push((
                                    format!("precondition of `{}`", callee),
                                    implies_cond(&rc, &rb),
                                )),
                                Err(r) => return MirVerifyOutcome::Unsupported(r),
                            }
                        }
                        let Some(crt) = &cdecl.ret_ty else {
                            return MirVerifyOutcome::Unsupported("unit callee unsupported in M5".into());
                        };
                        let (crshape, crpreds) = match resolve_m5_type(crt, ctx, 0) {
                            Ok(v) => v,
                            Err(r) => return MirVerifyOutcome::Unsupported(r),
                        };
                        let pfx = b.fresh("cret");
                        let ret_sym = match b.declare_shape(&pfx, &crshape, false) {
                            Ok(v) => v,
                            Err(r) => return MirVerifyOutcome::Unsupported(r),
                        };
                        // Assume callee `ensures` & return refinement under reachability `rc`.
                        let mut ens_env = call_env.clone();
                        ens_env.insert("result".into(), ret_sym.clone());
                        for cp in &crpreds {
                            if let Ok(pv) = encode_m5_contract(
                                cp,
                                &BTreeMap::new(),
                                None,
                                Some(&ret_sym),
                                ctx,
                                &mut b,
                            ) {
                                if let Ok(pb) = pv.as_bool() {
                                    b.assert_formula(implies_cond(&rc, pb));
                                }
                            }
                        }
                        for ens in &cdecl.ensures {
                            if let Ok(ev) =
                                encode_m5_contract(ens, &ens_env, Some(&call_env), None, ctx, &mut b)
                            {
                                if let Ok(eb) = ev.as_bool() {
                                    b.assert_formula(implies_cond(&rc, eb));
                                }
                            }
                        }
                        val_syms.insert(*dst, ret_sym);
                    } else {
                        return MirVerifyOutcome::Unsupported(format!(
                            "unknown callee `{}` in M5 MIR verifier",
                            callee
                        ));
                    }
                }
                MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. }
                    if reason == "non-exhaustive match fallthrough" =>
                {
                    obligations.push((
                        "exhaustive match check (fallthrough unreachable)".into(),
                        implies_cond(&rc, "false"),
                    ));
                    block_dead = true;
                    break;
                }
                other => {
                    return MirVerifyOutcome::Unsupported(format!(
                        "instruction {:?} outside M5 MIR subset",
                        other
                    ));
                }
            }
        }

        if block_dead {
            continue;
        }

        match &bb.term {
            MirTerminator::Jump { target, args } => {
                let tidx = bb_idx_map[target];
                let eargs: Vec<M5Sym> = match args
                    .iter()
                    .map(|a| val_syms.get(a).cloned().ok_or("missing jump arg".to_string()))
                    .collect()
                {
                    Ok(v) => v,
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                };
                incoming.entry(tidx).or_default().push(InEdge {
                    cond: rc,
                    args: eargs,
                    slots,
                });
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let Some(cv) = val_syms.get(cond) else {
                    return MirVerifyOutcome::Unsupported("missing branch cond".into());
                };
                let cstr = match cv.as_bool() {
                    Ok(s) => s,
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                };
                let tcond = b.bind_fresh("brt", "Bool", conjoin_cond(&rc, cstr));
                let econd = b.bind_fresh("bre", "Bool", conjoin_cond(&rc, &format!("(not {})", cstr)));
                let targs: Vec<M5Sym> = match then_args
                    .iter()
                    .map(|a| val_syms.get(a).cloned().ok_or("missing then arg".to_string()))
                    .collect()
                {
                    Ok(v) => v,
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                };
                let eargs: Vec<M5Sym> = match else_args
                    .iter()
                    .map(|a| val_syms.get(a).cloned().ok_or("missing else arg".to_string()))
                    .collect()
                {
                    Ok(v) => v,
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                };
                incoming
                    .entry(bb_idx_map[then_bb])
                    .or_default()
                    .push(InEdge {
                        cond: tcond,
                        args: targs,
                        slots: slots.clone(),
                    });
                incoming
                    .entry(bb_idx_map[else_bb])
                    .or_default()
                    .push(InEdge {
                        cond: econd,
                        args: eargs,
                        slots,
                    });
            }
            MirTerminator::Return(opt_v) => {
                let rv = match opt_v {
                    Some(v) => match val_syms.get(v).cloned() {
                        Some(sv) => Some(sv),
                        None => return MirVerifyOutcome::Unsupported("missing return value".into()),
                    },
                    None => None,
                };
                returns.push((rc, rv, slots));
            }
            MirTerminator::Unreachable => {}
        }
    }

    // Discharge all safety / invariant / bounds / decreases / precondition obligations first!
    for (clause, ob) in &obligations {
        match b.check_obligation(ob) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(ce) => {
                return MirVerifyOutcome::Refuted {
                    clause: clause.clone(),
                    counterexample: clean_m5_model(ce),
                };
            }
            SmtOutcome::Unknown(reason) => {
                return MirVerifyOutcome::Unknown(format!("{} undetermined: {}", clause, reason));
            }
        }
    }

    // Check multiplication 64-bit bounds conservatively (`Unknown` if wrapping is possible, matching M3).
    for (clause, ob) in &mul_obligations {
        match b.check_obligation(ob) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(_) => {
                return MirVerifyOutcome::Unknown(format!("{} may overflow 64-bit signed Int (Fail-Closed)", clause));
            }
            SmtOutcome::Unknown(reason) => {
                return MirVerifyOutcome::Unknown(format!("{} undetermined: {}", clause, reason));
            }
        }
    }

    // Verify return refinement predicates & `ensures` clauses on every return site (with `old(...)`
    // evaluating against `entry_env` and `inout` parameters evaluating against post-state `ret_slots`)!
    for (ret_rc, ret_opt, ret_slots) in &returns {
        if let (Some((_, ret_preds)), Some(rv)) = (&ret_resolved, ret_opt) {
            for rp in ret_preds {
                let pred = match encode_m5_contract(rp, &BTreeMap::new(), None, Some(rv), ctx, &mut b)
                    .and_then(|v| v.as_bool().map(|s| s.to_string()))
                {
                    Ok(p) => p,
                    Err(r) => return MirVerifyOutcome::Unsupported(r),
                };
                let ob = implies_cond(ret_rc, &pred);
                match b.check_obligation(&ob) {
                    SmtOutcome::Proved => {}
                    SmtOutcome::Counterexample(ce) => {
                        return MirVerifyOutcome::Refuted {
                            clause: format!("return type refinement of `{}`", decl.name),
                            counterexample: clean_m5_model(ce),
                        };
                    }
                    SmtOutcome::Unknown(r) => {
                        return MirVerifyOutcome::Unknown(format!("return refinement undetermined: {}", r));
                    }
                }
            }
        }
        let mut post_env = entry_env.clone();
        for inp in &inout_params {
            if let Some(pv) = ret_slots.get(inp) {
                post_env.insert(inp.clone(), pv.clone());
            }
        }
        if let Some(rv) = ret_opt {
            post_env.insert("result".into(), rv.clone());
        }
        for ens in &decl.ensures {
            let pred = match encode_m5_contract(ens, &post_env, Some(&entry_env), None, ctx, &mut b)
                .and_then(|v| v.as_bool().map(|s| s.to_string()))
            {
                Ok(p) => p,
                Err(r) => return MirVerifyOutcome::Unsupported(r),
            };
            let ob = implies_cond(ret_rc, &pred);
            match b.check_obligation(&ob) {
                SmtOutcome::Proved => {}
                SmtOutcome::Counterexample(ce) => {
                    return MirVerifyOutcome::Refuted {
                        clause: format!("ensures clause of `{}`", decl.name),
                        counterexample: clean_m5_model(ce),
                    };
                }
                SmtOutcome::Unknown(r) => {
                    return MirVerifyOutcome::Unknown(format!("ensures undetermined: {}", r));
                }
            }
        }
    }

    MirVerifyOutcome::Proved
}

fn encode_m5_mir_binop(
    op: &str,
    lv: M5Sym,
    rv: M5Sym,
    rc: &str,
    b: &mut M5SmtBuilder,
    obligations: &mut Vec<(String, String)>,
    mul_obligations: &mut Vec<(String, String)>,
) -> Result<M5Sym, String> {
    match (lv, rv) {
        (M5Sym::Int { term: l, .. }, M5Sym::Int { term: r, .. }) => match op {
            "Add" | "+" => {
                let term = b.bind_fresh("add", "Int", encode_wrap64_add(&l, &r));
                Ok(M5Sym::Int {
                    term,
                    bits: 64,
                    signed: true,
                })
            }
            "Sub" | "-" => {
                let term = b.bind_fresh("sub", "Int", encode_wrap64_sub(&l, &r));
                Ok(M5Sym::Int {
                    term,
                    bits: 64,
                    signed: true,
                })
            }
            "Mul" | "*" => {
                let prod = b.bind_fresh("mul", "Int", format!("(* {} {})", l, r));
                mul_obligations.push((
                    "integer multiplication overflow check".into(),
                    implies_cond(
                        rc,
                        &format!("(and (<= {} {}) (<= {} {}))", I64_MIN_SMT, prod, prod, I64_MAX_SMT),
                    ),
                ));
                Ok(M5Sym::Int {
                    term: prod,
                    bits: 64,
                    signed: true,
                })
            }
            "Div" | "/" => {
                obligations.push((
                    "integer division safety check (rhs != 0 && !(INT_MIN / -1))".into(),
                    implies_cond(
                        rc,
                        &format!(
                            "(and (not (= {} 0)) (not (and (= {} {}) (= {} (- 1)))))",
                            r, l, I64_MIN_SMT, r
                        ),
                    ),
                ));
                Ok(M5Sym::Int {
                    term: encode_smt_tdiv(&l, &r),
                    bits: 64,
                    signed: true,
                })
            }
            "Mod" | "%" => {
                obligations.push((
                    "integer modulo safety check (rhs != 0)".into(),
                    implies_cond(rc, &format!("(not (= {} 0))", r)),
                ));
                Ok(M5Sym::Int {
                    term: encode_smt_tmod(&l, &r),
                    bits: 64,
                    signed: true,
                })
            }
            "Eq" | "==" => Ok(M5Sym::Bool(format!("(= {} {})", l, r))),
            "Ne" | "!=" => Ok(M5Sym::Bool(format!("(not (= {} {}))", l, r))),
            "Lt" | "<" => Ok(M5Sym::Bool(format!("(< {} {})", l, r))),
            "Le" | "<=" => Ok(M5Sym::Bool(format!("(<= {} {})", l, r))),
            "Gt" | ">" => Ok(M5Sym::Bool(format!("(> {} {})", l, r))),
            "Ge" | ">=" => Ok(M5Sym::Bool(format!("(>= {} {})", l, r))),
            _ => Err(format!("unsupported int MIR binop `{}`", op)),
        },
        (M5Sym::Bool(l), M5Sym::Bool(r)) => match op {
            "And" | "&&" => Ok(M5Sym::Bool(format!("(and {} {})", l, r))),
            "Or" | "||" => Ok(M5Sym::Bool(format!("(or {} {})", l, r))),
            "Eq" | "==" => Ok(M5Sym::Bool(format!("(= {} {})", l, r))),
            "Ne" | "!=" => Ok(M5Sym::Bool(format!("(not (= {} {}))", l, r))),
            _ => Err(format!("unsupported bool MIR binop `{}`", op)),
        },
        (
            M5Sym::Float {
                term: l,
                is_f32: lf,
            },
            M5Sym::Float {
                term: r,
                is_f32: rf,
            },
        ) => {
            b.uses_fp = true;
            let (lt, rt, is_f32) = if lf == rf {
                (l, r, lf)
            } else if lf {
                (l, format!("((_ to_fp 8 24) RNE {})", r), true)
            } else {
                (format!("((_ to_fp 8 24) RNE {})", l), r, true)
            };
            match op {
                "Add" | "+" => Ok(M5Sym::Float {
                    term: format!("(fp.add RNE {} {})", lt, rt),
                    is_f32,
                }),
                "Sub" | "-" => Ok(M5Sym::Float {
                    term: format!("(fp.sub RNE {} {})", lt, rt),
                    is_f32,
                }),
                "Mul" | "*" => Ok(M5Sym::Float {
                    term: format!("(fp.mul RNE {} {})", lt, rt),
                    is_f32,
                }),
                "Div" | "/" => {
                    let zero = format_fp_const(0.0, is_f32)?;
                    obligations.push((
                        "floating-point division by zero / non-finite denominator check".into(),
                        implies_cond(
                            rc,
                            &format!(
                                "(and (not (fp.isNaN {})) (not (fp.isInfinite {})) (not (fp.eq {} {})))",
                                rt, rt, rt, zero
                            ),
                        ),
                    ));
                    Ok(M5Sym::Float {
                        term: format!("(fp.div RNE {} {})", lt, rt),
                        is_f32,
                    })
                }
                "Eq" | "==" => Ok(M5Sym::Bool(format!("(fp.eq {} {})", lt, rt))),
                "Ne" | "!=" => Ok(M5Sym::Bool(format!("(not (fp.eq {} {}))", lt, rt))),
                "Lt" | "<" => Ok(M5Sym::Bool(format!("(fp.lt {} {})", lt, rt))),
                "Le" | "<=" => Ok(M5Sym::Bool(format!("(fp.leq {} {})", lt, rt))),
                "Gt" | ">" => Ok(M5Sym::Bool(format!("(fp.gt {} {})", lt, rt))),
                "Ge" | ">=" => Ok(M5Sym::Bool(format!("(fp.geq {} {})", lt, rt))),
                _ => Err(format!("unsupported float MIR binop `{}`", op)),
            }
        }
        (a, c) => Err(format!(
            "mismatched MIR binop operands {:?} vs {:?}",
            a.shape(),
            c.shape()
        )),
    }
}
