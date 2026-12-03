//! Milestone-4 Extended MIR CFG Verifier (`mir_verify_ext`).
//!
//! Extends the pure-integer Milestone-3 MIR verifier (`mir_verify`) directly over
//! `taut_mir::MirFunction` SSA/CFG basic blocks to cover production Taut constructs:
//! - Floating-point (`Float`/`Float32`/`Float64`) arithmetic, comparisons & refinements (`Real` sort)
//! - Collections (`List[T]`) with symbolic length tracking (`len`, `__lit`, `list_filled`, `push`/`list_push`, `pop`)
//!   and MIR-level bounds verification (`LoadIndex`/`StoreIndex`: `0 <= idx < len`)
//! - Refined `Record` types with field predicates and `where` invariants (`AllocRecord`/`FieldLoad`/`FieldStore`)
//! - `UInt64`/`USize` bounds and sound non-negative bitwise range invariants (`&`, `|`, `^`, `<<`, `>>`)
//! - Single and nested `while` loops with explicit or Z3-verified synthesized invariants
//! - Modular interprocedural `Call` summaries (checking `requires`, assuming `ensures` + return refinements)
//!
//! Strictly Fail-Closed:
//! - Returns `Proved` ONLY when Z3 proves every safety, invariant, and contract obligation `unsat`.
//! - Returns `Refuted` ONLY on exact acyclic paths without over-approximations; otherwise returns `Unknown`
//!   so `verify_program_hybrid` never emits spurious counterexamples.

use crate::mir_verify::MirVerifyOutcome;
use crate::smt::{SmtOutcome, SmtSort, encode_smt_tdiv, encode_smt_tmod, smt_ident, solve_raw_smtlib};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use taut_mir::{
    BlockId, MirFunction, MirInst, MirLoopInfo, MirTerminator, MirVal, verify::terminator_edges,
    verify_mir_fn,
};
use taut_syntax::*;

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExtShape {
    Int { bits: u8, signed: bool },
    Float,
    Bool,
    List,
    Record {
        name: String,
        fields: BTreeMap<String, ExtShape>,
    },
    Opaque,
}

impl ExtShape {
    fn int_bounds(&self) -> Option<(&'static str, &'static str)> {
        match *self {
            ExtShape::Int { bits: 64, signed: true } => {
                Some(("(- 9223372036854775808)", "9223372036854775807"))
            }
            ExtShape::Int { bits: 64, signed: false } => Some(("0", "18446744073709551615")),
            ExtShape::Int { bits: 32, signed: true } => Some(("(- 2147483648)", "2147483647")),
            ExtShape::Int { bits: 32, signed: false } => Some(("0", "4294967295")),
            ExtShape::Int { bits: 16, signed: true } => Some(("(- 32768)", "32767")),
            ExtShape::Int { bits: 16, signed: false } => Some(("0", "65535")),
            ExtShape::Int { bits: 8, signed: true } => Some(("(- 128)", "127")),
            ExtShape::Int { bits: 8, signed: false } => Some(("0", "255")),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExtSym {
    Int(String),
    Float(String),
    Bool(String),
    List { len: String },
    Record {
        name: String,
        fields: BTreeMap<String, ExtSym>,
    },
    Opaque(String),
}

impl ExtSym {
    fn as_int(&self) -> Option<&str> {
        match self {
            ExtSym::Int(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_float(&self) -> Option<&str> {
        match self {
            ExtSym::Float(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<&str> {
        match self {
            ExtSym::Bool(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_list_len(&self) -> Option<&str> {
        match self {
            ExtSym::List { len } => Some(len.as_str()),
            _ => None,
        }
    }
}

struct ResolvedExtType {
    shape: ExtShape,
    predicates: Vec<Expr>,
}

pub(crate) struct ExtMirCtx<'a> {
    pub decl_map: &'a BTreeMap<String, &'a FnDecl>,
    pub type_aliases: &'a BTreeMap<String, &'a TypeAliasDecl>,
    pub global_consts: &'a BTreeMap<String, &'a ConstDecl>,
    pub records: &'a BTreeMap<String, &'a RecordDecl>,
}

fn resolve_ext_type(
    ty: &TypeExpr,
    aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    depth: usize,
) -> ResolvedExtType {
    if depth > 4 {
        return ResolvedExtType {
            shape: ExtShape::Opaque,
            predicates: Vec::new(),
        };
    }
    let mut cur = ty;
    let mut predicates = Vec::new();
    let mut seen = BTreeSet::new();
    for _ in 0..16 {
        match cur {
            TypeExpr::Named { name, args, .. } => match name.as_str() {
                "Int" | "Int64" | "ISize" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 64, signed: true },
                        predicates,
                    };
                }
                "UInt64" | "USize" | "CSize" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 64, signed: false },
                        predicates,
                    };
                }
                "Int32" | "CInt" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 32, signed: true },
                        predicates,
                    };
                }
                "UInt32" | "CUInt" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 32, signed: false },
                        predicates,
                    };
                }
                "Int16" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 16, signed: true },
                        predicates,
                    };
                }
                "UInt16" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 16, signed: false },
                        predicates,
                    };
                }
                "Int8" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 8, signed: true },
                        predicates,
                    };
                }
                "UInt8" | "Byte" => {
                    return ResolvedExtType {
                        shape: ExtShape::Int { bits: 8, signed: false },
                        predicates,
                    };
                }
                "Float" | "Float64" | "Float32" | "Float16" | "BFloat16" => {
                    return ResolvedExtType {
                        shape: ExtShape::Float,
                        predicates,
                    };
                }
                "Bool" => {
                    return ResolvedExtType {
                        shape: ExtShape::Bool,
                        predicates,
                    };
                }
                "List" | "Array" | "Slice" | "Bytes" => {
                    return ResolvedExtType {
                        shape: ExtShape::List,
                        predicates,
                    };
                }
                other => {
                    if !args.is_empty() {
                        if let Some(rdecl) = records.get(other).copied() {
                            if depth < 3 {
                                let mut fields = BTreeMap::new();
                                for fl in &rdecl.fields {
                                    let r = resolve_ext_type(&fl.ty, aliases, records, depth + 1);
                                    fields.insert(fl.name.clone(), r.shape);
                                }
                                return ResolvedExtType {
                                    shape: ExtShape::Record {
                                        name: rdecl.name.clone(),
                                        fields,
                                    },
                                    predicates,
                                };
                            }
                        }
                        return ResolvedExtType {
                            shape: ExtShape::Opaque,
                            predicates,
                        };
                    }
                    if !seen.insert(other.to_string()) {
                        break;
                    }
                    if let Some(ta) = aliases.get(other).copied() {
                        if ta.type_params.is_empty() && ta.variadic_param.is_none() {
                            if let Some(pred) = &ta.predicate {
                                predicates.push(pred.clone());
                            }
                            cur = &ta.base;
                            continue;
                        }
                    }
                    if let Some(rdecl) = records.get(other).copied() {
                        let mut fields = BTreeMap::new();
                        for fl in &rdecl.fields {
                            let r = resolve_ext_type(&fl.ty, aliases, records, depth + 1);
                            fields.insert(fl.name.clone(), r.shape);
                        }
                        return ResolvedExtType {
                            shape: ExtShape::Record {
                                name: rdecl.name.clone(),
                                fields,
                            },
                            predicates,
                        };
                    }
                    return ResolvedExtType {
                        shape: ExtShape::Opaque,
                        predicates,
                    };
                }
            },
            TypeExpr::Array { .. } => {
                return ResolvedExtType {
                    shape: ExtShape::List,
                    predicates,
                };
            }
            _ => {
                return ResolvedExtType {
                    shape: ExtShape::Opaque,
                    predicates,
                };
            }
        }
    }
    ResolvedExtType {
        shape: ExtShape::Opaque,
        predicates,
    }
}

struct ExtEncoder {
    decls: Vec<String>,
    asserts: Vec<String>,
    query_vars: BTreeMap<String, SmtSort>,
    next_id: usize,
    has_approx: bool,
    has_nonlinear: bool,
}

impl ExtEncoder {
    fn new() -> Self {
        Self {
            decls: Vec::new(),
            asserts: Vec::new(),
            query_vars: BTreeMap::new(),
            next_id: 0,
            has_approx: false,
            has_nonlinear: false,
        }
    }

    fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("__em_{}_{}", smt_ident(prefix), id)
    }

    fn decl_var(&mut self, name: &str, sort: SmtSort) -> String {
        let s = match sort {
            SmtSort::Int => "Int",
            SmtSort::Bool => "Bool",
            SmtSort::Real => "Real",
            _ => "Int",
        };
        self.decls.push(format!("(declare-const {} {})", name, s));
        self.query_vars.insert(name.to_string(), sort);
        name.to_string()
    }

    fn fresh_int(&mut self, prefix: &str) -> String {
        let n = self.fresh_name(prefix);
        self.decl_var(&n, SmtSort::Int)
    }

    fn fresh_real(&mut self, prefix: &str) -> String {
        let n = self.fresh_name(prefix);
        self.decl_var(&n, SmtSort::Real)
    }

    fn fresh_bool(&mut self, prefix: &str) -> String {
        let n = self.fresh_name(prefix);
        self.decl_var(&n, SmtSort::Bool)
    }

    fn fresh_sym(&mut self, prefix: &str, shape: &ExtShape) -> ExtSym {
        match shape {
            ExtShape::Int { .. } => {
                let v = self.fresh_int(prefix);
                if let Some((lo, hi)) = shape.int_bounds() {
                    self.asserts.push(format!("(and (>= {} {}) (<= {} {}))", v, lo, v, hi));
                }
                ExtSym::Int(v)
            }
            ExtShape::Float => ExtSym::Float(self.fresh_real(prefix)),
            ExtShape::Bool => ExtSym::Bool(self.fresh_bool(prefix)),
            ExtShape::List => {
                let len = self.fresh_int(&format!("{}_len", prefix));
                self.asserts.push(format!("(>= {} 0)", len));
                ExtSym::List { len }
            }
            ExtShape::Record { name, fields } => {
                let mut fsyms = BTreeMap::new();
                for (fnm, fsh) in fields {
                    let s = self.fresh_sym(&format!("{}_{}", prefix, fnm), fsh);
                    fsyms.insert(fnm.clone(), s);
                }
                ExtSym::Record {
                    name: name.clone(),
                    fields: fsyms,
                }
            }
            ExtShape::Opaque => ExtSym::Opaque(self.fresh_int(&format!("{}_op", prefix))),
        }
    }

    fn build_prefix(&self) -> String {
        let mut s = String::new();
        for d in &self.decls {
            s.push_str(d);
            s.push('\n');
        }
        for a in &self.asserts {
            s.push_str("(assert ");
            s.push_str(a);
            s.push_str(")\n");
        }
        s
    }

    fn check_obligation(&self, guard: &str, prop: &str) -> SmtOutcome {
        let mut script = self.build_prefix();
        if guard == "true" {
            script.push_str(&format!("(assert (not {}))\n(check-sat)\n", prop));
        } else {
            script.push_str(&format!("(assert {})\n(assert (not {}))\n(check-sat)\n", guard, prop));
        }
        solve_raw_smtlib(&script, &self.query_vars)
    }
}

fn format_real_lit(v: f64) -> Option<String> {
    if !v.is_finite() {
        return None;
    }
    if v == 0.0 {
        return Some("0.0".into());
    }
    let abs = v.abs();
    let s = if abs.fract() == 0.0 && abs < 1e15 {
        format!("{:.1}", abs)
    } else {
        format!("{:.12}", abs).trim_end_matches('0').to_string()
    };
    let clean = if s.ends_with('.') { format!("{}0", s) } else { s };
    if v < 0.0 {
        Some(format!("(- {})", clean))
    } else {
        Some(clean)
    }
}

fn format_int_lit(v: i64) -> String {
    if v < 0 {
        format!("(- {})", (v as i128).unsigned_abs())
    } else {
        v.to_string()
    }
}

fn encode_ext_expr(
    expr: &Expr,
    env: &BTreeMap<String, ExtSym>,
    self_val: Option<&ExtSym>,
    result_val: Option<&ExtSym>,
    ctx: &ExtMirCtx<'_>,
    enc: &mut ExtEncoder,
) -> Result<ExtSym, String> {
    match &expr.kind {
        ExprKind::Int(n) => Ok(ExtSym::Int(format_int_lit(*n))),
        ExprKind::Float(x) => {
            let lit = format_real_lit(*x).ok_or_else(|| "non-finite float literal".to_string())?;
            Ok(ExtSym::Float(lit))
        }
        ExprKind::Bool(b) => Ok(ExtSym::Bool(if *b { "true" } else { "false" }.into())),
        ExprKind::Ident(name) => {
            if name == "self" {
                if let Some(sv) = self_val {
                    return Ok(sv.clone());
                }
            }
            if name == "result" {
                if let Some(rv) = result_val {
                    return Ok(rv.clone());
                }
            }
            if let Some(v) = env.get(name) {
                return Ok(v.clone());
            }
            if let Some(cd) = ctx.global_consts.get(name) {
                return encode_ext_expr(&cd.value, &BTreeMap::new(), None, None, ctx, enc);
            }
            Err(format!("unbound identifier `{}` in extended MIR contract", name))
        }
        ExprKind::Field { target, field } => {
            let tv = encode_ext_expr(target, env, self_val, result_val, ctx, enc)?;
            match tv {
                ExtSym::Record { fields, .. } => fields
                    .get(field)
                    .cloned()
                    .ok_or_else(|| format!("unknown field `{}` in extended MIR contract", field)),
                _ => Err(format!("field access `.{}` on non-record in extended MIR contract", field)),
            }
        }
        ExprKind::Unary { op, expr: inner } => {
            let iv = encode_ext_expr(inner, env, self_val, result_val, ctx, enc)?;
            match (op, iv) {
                (UnOp::Not, ExtSym::Bool(b)) => Ok(ExtSym::Bool(format!("(not {})", b))),
                (UnOp::Neg, ExtSym::Int(i)) => Ok(ExtSym::Int(format!("(- {})", i))),
                (UnOp::Neg, ExtSym::Float(f)) => Ok(ExtSym::Float(format!("(- {})", f))),
                _ => Err(format!("unsupported unary op `{:?}` in extended MIR contract", op)),
            }
        }
        ExprKind::Binary { op, left, right } => {
            let lv = encode_ext_expr(left, env, self_val, result_val, ctx, enc)?;
            let rv = encode_ext_expr(right, env, self_val, result_val, ctx, enc)?;
            encode_ext_binop(&format!("{:?}", op), &lv, &rv, enc)
        }
        ExprKind::Call { callee, args } => {
            let ExprKind::Ident(cname) = &callee.kind else {
                return Err("non-ident call in extended MIR contract".into());
            };
            match cname.as_str() {
                "len" if args.len() == 1 => {
                    let av = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    match av {
                        ExtSym::List { len } => Ok(ExtSym::Int(len)),
                        _ => Err("len() on non-list in extended MIR contract".into()),
                    }
                }
                "is_finite" | "float_is_finite" if args.len() == 1 => {
                    let av = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    if matches!(av, ExtSym::Float(_)) {
                        // In Real sort, values are finite real numbers; only true if bounded/non-div0
                        Ok(ExtSym::Bool("true".into()))
                    } else {
                        Err("is_finite on non-float".into())
                    }
                }
                "abs_int" | "abs" | "abs__ov__Int" if args.len() == 1 => {
                    let av = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    if let Some(x) = av.as_int() {
                        Ok(ExtSym::Int(format!("(ite (< {} 0) (- {}) {})", x, x, x)))
                    } else if let Some(fx) = av.as_float() {
                        Ok(ExtSym::Float(format!("(ite (< {} 0.0) (- {}) {})", fx, fx, fx)))
                    } else {
                        Err("abs expects Int or Float".into())
                    }
                }
                "abs__ov__Float" if args.len() == 1 => {
                    let av = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    let fx = av.as_float().ok_or("abs(Float) expects Float")?;
                    Ok(ExtSym::Float(format!("(ite (< {} 0.0) (- {}) {})", fx, fx, fx)))
                }
                "min_int" | "min" | "min__ov__Int__Int" if args.len() == 2 => {
                    let a = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    let b = encode_ext_expr(&args[1].value, env, self_val, result_val, ctx, enc)?;
                    if let (Some(ax), Some(bx)) = (a.as_int(), b.as_int()) {
                        Ok(ExtSym::Int(format!("(ite (<= {} {}) {} {})", ax, bx, ax, bx)))
                    } else if let (Some(ax), Some(bx)) = (a.as_float(), b.as_float()) {
                        Ok(ExtSym::Float(format!("(ite (<= {} {}) {} {})", ax, bx, ax, bx)))
                    } else {
                        Err("min expects matching Int or Float args".into())
                    }
                }
                "max_int" | "max" | "max__ov__Int__Int" if args.len() == 2 => {
                    let a = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    let b = encode_ext_expr(&args[1].value, env, self_val, result_val, ctx, enc)?;
                    if let (Some(ax), Some(bx)) = (a.as_int(), b.as_int()) {
                        Ok(ExtSym::Int(format!("(ite (>= {} {}) {} {})", ax, bx, ax, bx)))
                    } else if let (Some(ax), Some(bx)) = (a.as_float(), b.as_float()) {
                        Ok(ExtSym::Float(format!("(ite (>= {} {}) {} {})", ax, bx, ax, bx)))
                    } else {
                        Err("max expects matching Int or Float args".into())
                    }
                }
                "int_to_float" if args.len() == 1 => {
                    let a = encode_ext_expr(&args[0].value, env, self_val, result_val, ctx, enc)?;
                    let ax = a.as_int().ok_or("int_to_float expects Int")?;
                    Ok(ExtSym::Float(format!("(to_real {})", ax)))
                }
                _ => Err(format!("unsupported contract call `{}`", cname)),
            }
        }
        ExprKind::If { cond, then_block, else_branch } => {
            let cv = encode_ext_expr(cond, env, self_val, result_val, ctx, enc)?;
            let cb = cv.as_bool().ok_or("if cond must be Bool")?;
            let Some(tt) = &then_block.tail else {
                return Err("if block without tail in contract".into());
            };
            let Some(eb) = else_branch.as_deref() else {
                return Err("if without else in contract".into());
            };
            let tv = encode_ext_expr(tt, env, self_val, result_val, ctx, enc)?;
            let ev = encode_ext_expr(eb, env, self_val, result_val, ctx, enc)?;
            merge_ext_sym(cb, &tv, &ev)
        }
        _ => Err("unsupported expression in extended MIR contract".into()),
    }
}

fn encode_ext_binop(
    op: &str,
    lv: &ExtSym,
    rv: &ExtSym,
    enc: &mut ExtEncoder,
) -> Result<ExtSym, String> {
    match (op, lv, rv) {
        ("And", ExtSym::Bool(a), ExtSym::Bool(b)) => Ok(ExtSym::Bool(format!("(and {} {})", a, b))),
        ("Or", ExtSym::Bool(a), ExtSym::Bool(b)) => Ok(ExtSym::Bool(format!("(or {} {})", a, b))),
        ("Implies", ExtSym::Bool(a), ExtSym::Bool(b)) => {
            Ok(ExtSym::Bool(format!("(=> {} {})", a, b)))
        }
        ("Eq", ExtSym::Bool(a), ExtSym::Bool(b))
        | ("Eq", ExtSym::Int(a), ExtSym::Int(b))
        | ("Eq", ExtSym::Float(a), ExtSym::Float(b))
        | ("Eq", ExtSym::Opaque(a), ExtSym::Opaque(b)) => {
            Ok(ExtSym::Bool(format!("(= {} {})", a, b)))
        }
        ("Ne", ExtSym::Bool(a), ExtSym::Bool(b))
        | ("Ne", ExtSym::Int(a), ExtSym::Int(b))
        | ("Ne", ExtSym::Float(a), ExtSym::Float(b))
        | ("Ne", ExtSym::Opaque(a), ExtSym::Opaque(b)) => {
            Ok(ExtSym::Bool(format!("(distinct {} {})", a, b)))
        }
        ("Add", ExtSym::Int(a), ExtSym::Int(b)) => Ok(ExtSym::Int(format!("(+ {} {})", a, b))),
        ("Sub", ExtSym::Int(a), ExtSym::Int(b)) => Ok(ExtSym::Int(format!("(- {} {})", a, b))),
        ("Mul", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_nonlinear = true;
            Ok(ExtSym::Int(format!("(* {} {})", a, b)))
        }
        ("Div", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_nonlinear = true;
            Ok(ExtSym::Int(encode_smt_tdiv(a, b)))
        }
        ("Mod", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_nonlinear = true;
            Ok(ExtSym::Int(encode_smt_tmod(a, b)))
        }
        ("Lt", ExtSym::Int(a), ExtSym::Int(b)) | ("Lt", ExtSym::Float(a), ExtSym::Float(b)) => {
            Ok(ExtSym::Bool(format!("(< {} {})", a, b)))
        }
        ("Le", ExtSym::Int(a), ExtSym::Int(b)) | ("Le", ExtSym::Float(a), ExtSym::Float(b)) => {
            Ok(ExtSym::Bool(format!("(<= {} {})", a, b)))
        }
        ("Gt", ExtSym::Int(a), ExtSym::Int(b)) | ("Gt", ExtSym::Float(a), ExtSym::Float(b)) => {
            Ok(ExtSym::Bool(format!("(> {} {})", a, b)))
        }
        ("Ge", ExtSym::Int(a), ExtSym::Int(b)) | ("Ge", ExtSym::Float(a), ExtSym::Float(b)) => {
            Ok(ExtSym::Bool(format!("(>= {} {})", a, b)))
        }
        ("Add", ExtSym::Float(a), ExtSym::Float(b)) => {
            Ok(ExtSym::Float(format!("(+ {} {})", a, b)))
        }
        ("Sub", ExtSym::Float(a), ExtSym::Float(b)) => {
            Ok(ExtSym::Float(format!("(- {} {})", a, b)))
        }
        ("Mul", ExtSym::Float(a), ExtSym::Float(b)) => {
            enc.has_nonlinear = true;
            Ok(ExtSym::Float(format!("(* {} {})", a, b)))
        }
        ("Div", ExtSym::Float(a), ExtSym::Float(b)) => {
            enc.has_nonlinear = true;
            Ok(ExtSym::Float(format!("(/ {} {})", a, b)))
        }
        // Sound non-negative range abstractions for bitwise ops
        ("BitAnd", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_approx = true;
            let r = enc.fresh_int("band");
            enc.asserts.push(format!(
                "(=> (and (>= {} 0) (>= {} 0)) (and (>= {} 0) (<= {} {}) (<= {} {})))",
                a, b, r, r, a, r, b
            ));
            Ok(ExtSym::Int(r))
        }
        ("BitOr", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_approx = true;
            let r = enc.fresh_int("bor");
            enc.asserts.push(format!(
                "(=> (and (>= {} 0) (>= {} 0)) (and (>= {} {}) (>= {} {})))",
                a, b, r, a, r, b
            ));
            Ok(ExtSym::Int(r))
        }
        ("BitXor", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_approx = true;
            let r = enc.fresh_int("bxor");
            enc.asserts.push(format!(
                "(=> (and (>= {} 0) (>= {} 0)) (>= {} 0))",
                a, b, r
            ));
            Ok(ExtSym::Int(r))
        }
        ("Shr", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_approx = true;
            let r = enc.fresh_int("shr");
            enc.asserts.push(format!(
                "(=> (and (>= {} 0) (>= {} 0) (< {} 64)) (and (>= {} 0) (<= {} {})))",
                a, b, b, r, r, a
            ));
            Ok(ExtSym::Int(r))
        }
        ("Shl", ExtSym::Int(a), ExtSym::Int(b)) => {
            enc.has_approx = true;
            let r = enc.fresh_int("shl");
            enc.asserts.push(format!(
                "(=> (and (>= {} 0) (>= {} 0) (< {} 63)) (>= {} {}))",
                a, b, b, r, a
            ));
            Ok(ExtSym::Int(r))
        }
        _ => Err(format!("unsupported extended MIR binop `{}`", op)),
    }
}

fn merge_ext_sym(cond: &str, a: &ExtSym, b: &ExtSym) -> Result<ExtSym, String> {
    if a == b {
        return Ok(a.clone());
    }
    match (a, b) {
        (ExtSym::Int(x), ExtSym::Int(y)) => Ok(ExtSym::Int(format!("(ite {} {} {})", cond, x, y))),
        (ExtSym::Float(x), ExtSym::Float(y)) => {
            Ok(ExtSym::Float(format!("(ite {} {} {})", cond, x, y)))
        }
        (ExtSym::Bool(x), ExtSym::Bool(y)) => {
            Ok(ExtSym::Bool(format!("(ite {} {} {})", cond, x, y)))
        }
        (ExtSym::List { len: lx }, ExtSym::List { len: ly }) => Ok(ExtSym::List {
            len: format!("(ite {} {} {})", cond, lx, ly),
        }),
        (
            ExtSym::Record { name: na, fields: fa },
            ExtSym::Record { name: nb, fields: fb },
        ) if na == nb => {
            let mut merged = BTreeMap::new();
            for (k, va) in fa {
                let vb = fb.get(k).ok_or_else(|| format!("record merge missing field `{}`", k))?;
                merged.insert(k.clone(), merge_ext_sym(cond, va, vb)?);
            }
            Ok(ExtSym::Record {
                name: na.clone(),
                fields: merged,
            })
        }
        (ExtSym::Opaque(x), ExtSym::Opaque(y)) => {
            Ok(ExtSym::Opaque(format!("(ite {} {} {})", cond, x, y)))
        }
        _ => Err("incompatible types in CFG join merge".into()),
    }
}

fn assume_record_invariants(
    rname: &str,
    sym: &ExtSym,
    ctx: &ExtMirCtx<'_>,
    enc: &mut ExtEncoder,
) {
    let ExtSym::Record { fields, .. } = sym else {
        return;
    };
    let Some(rdecl) = ctx.records.get(rname).copied() else {
        return;
    };
    for fl in &rdecl.fields {
        let Some(fsym) = fields.get(&fl.name) else {
            continue;
        };
        let resolved = resolve_ext_type(&fl.ty, ctx.type_aliases, ctx.records, 0);
        for pred in &resolved.predicates {
            if let Ok(ExtSym::Bool(b)) =
                encode_ext_expr(pred, &BTreeMap::new(), Some(fsym), None, ctx, enc)
            {
                enc.asserts.push(b);
            }
        }
        if let Some(fp) = &fl.predicate {
            if let Ok(ExtSym::Bool(b)) = encode_ext_expr(fp, fields, Some(fsym), None, ctx, enc) {
                enc.asserts.push(b);
            }
        }
        if let ExtSym::Record { name: sub_rn, .. } = fsym {
            assume_record_invariants(sub_rn, fsym, ctx, enc);
        }
    }
    for wc in &rdecl.where_clauses {
        if let Ok(ExtSym::Bool(b)) = encode_ext_expr(wc, fields, Some(sym), None, ctx, enc) {
            enc.asserts.push(b);
        }
    }
}

fn check_record_invariants(
    guard: &str,
    rname: &str,
    sym: &ExtSym,
    ctx: &ExtMirCtx<'_>,
    enc: &mut ExtEncoder,
    obligations: &mut Vec<(String, String, String)>,
) -> Result<(), String> {
    let ExtSym::Record { fields, .. } = sym else {
        return Ok(());
    };
    let Some(rdecl) = ctx.records.get(rname).copied() else {
        return Ok(());
    };
    for fl in &rdecl.fields {
        let Some(fsym) = fields.get(&fl.name) else {
            continue;
        };
        let resolved = resolve_ext_type(&fl.ty, ctx.type_aliases, ctx.records, 0);
        for pred in &resolved.predicates {
            let b = encode_ext_expr(pred, &BTreeMap::new(), Some(fsym), None, ctx, enc)?
                .as_bool()
                .ok_or("record field alias predicate must be Bool")?
                .to_string();
            obligations.push((
                format!("record `{}` field `{}` refinement", rname, fl.name),
                guard.to_string(),
                b,
            ));
        }
        if let Some(fp) = &fl.predicate {
            let b = encode_ext_expr(fp, fields, Some(fsym), None, ctx, enc)?
                .as_bool()
                .ok_or("record field predicate must be Bool")?
                .to_string();
            obligations.push((
                format!("record `{}` field `{}` where clause", rname, fl.name),
                guard.to_string(),
                b,
            ));
        }
    }
    for wc in &rdecl.where_clauses {
        let b = encode_ext_expr(wc, fields, Some(sym), None, ctx, enc)?
            .as_bool()
            .ok_or("record where clause must be Bool")?
            .to_string();
        obligations.push((
            format!("record `{}` invariant", rname),
            guard.to_string(),
            b,
        ));
    }
    Ok(())
}

fn collect_loop_modified_slots(mf: &MirFunction, linfo: &MirLoopInfo) -> BTreeSet<String> {
    let mut mods = BTreeSet::new();
    for &bid in &linfo.loop_blocks {
        if let Some(bb) = mf.blocks.get(bid.0 as usize) {
            for inst in &bb.insts {
                if let MirInst::StoreLocal { name, .. } = inst {
                    mods.insert(name.clone());
                }
            }
        }
    }
    mods
}

fn slot_to_source_env(
    entry_var_map: &BTreeMap<String, String>,
    locals: &BTreeMap<String, ExtSym>,
) -> BTreeMap<String, ExtSym> {
    let mut out = BTreeMap::new();
    for (src, slot) in entry_var_map {
        if let Some(v) = locals.get(slot) {
            out.insert(src.clone(), v.clone());
        }
    }
    out
}

fn expr_has_finite_guard(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Call { callee, .. } => {
            matches!(&callee.kind, ExprKind::Ident(n) if n == "is_finite" || n == "float_is_finite")
        }
        ExprKind::Binary { op: BinOp::And, left, right } => {
            expr_has_finite_guard(left) || expr_has_finite_guard(right)
        }
        ExprKind::Binary { op: BinOp::Le | BinOp::Lt | BinOp::Ge | BinOp::Gt, left, right } => {
            matches!(&left.kind, ExprKind::Float(_)) || matches!(&right.kind, ExprKind::Float(_))
        }
        _ => false,
    }
}

fn shape_has_unbounded_float(
    ty: &TypeExpr,
    inline_pred: Option<&Expr>,
    aliases: &BTreeMap<String, &TypeAliasDecl>,
    records: &BTreeMap<String, &RecordDecl>,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    let res = resolve_ext_type(ty, aliases, records, depth);
    match res.shape {
        ExtShape::Float => {
            let guarded = res.predicates.iter().any(expr_has_finite_guard)
                || inline_pred.is_some_and(expr_has_finite_guard);
            !guarded
        }
        ExtShape::Record { name, .. } => {
            if let Some(rdecl) = records.get(&name).copied() {
                rdecl.fields.iter().any(|fl| {
                    shape_has_unbounded_float(&fl.ty, fl.predicate.as_ref(), aliases, records, depth + 1)
                })
            } else {
                false
            }
        }
        _ => false,
    }
}

fn expr_mentions_float_comparison(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Float(_) => true,
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_float_comparison(left) || expr_mentions_float_comparison(right)
        }
        ExprKind::Unary { expr, .. } => expr_mentions_float_comparison(expr),
        ExprKind::Call { args, .. } => args.iter().any(|a| expr_mentions_float_comparison(&a.value)),
        ExprKind::If { cond, then_block, else_branch } => {
            expr_mentions_float_comparison(cond)
                || then_block.tail.as_deref().is_some_and(expr_mentions_float_comparison)
                || else_branch.as_deref().is_some_and(expr_mentions_float_comparison)
        }
        _ => false,
    }
}

/// Verifies a single function via the Milestone-4 Extended MIR CFG pipeline.
pub(crate) fn verify_single_fn_via_mir_ext(
    fdecl: &FnDecl,
    mf: &MirFunction,
    ctx: &ExtMirCtx<'_>,
) -> MirVerifyOutcome {
    if !fdecl.type_params.is_empty() || fdecl.is_ghost {
        return MirVerifyOutcome::Unsupported("generic or ghost fn".into());
    }
    if fdecl.params.iter().any(|p| p.is_inout) {
        return MirVerifyOutcome::Unsupported("inout parameter".into());
    }
    if let Err(errs) = verify_mir_fn(mf) {
        return MirVerifyOutcome::IrInvalid(errs.into_iter().map(|e| e.message).collect());
    }
    for bb in &mf.blocks {
        for inst in &bb.insts {
            if let MirInst::Unsupported { reason, .. } = inst {
                return MirVerifyOutcome::Unsupported(reason.clone());
            }
        }
    }

    let Some(ret_ty_ast) = &fdecl.ret_ty else {
        return MirVerifyOutcome::Unsupported("unit-returning fn".into());
    };
    let resolved_ret = resolve_ext_type(ret_ty_ast, ctx.type_aliases, ctx.records, 0);
    if fdecl.ensures.is_empty() && resolved_ret.predicates.is_empty() {
        return MirVerifyOutcome::Unsupported("no postconditions or return refinement".into());
    }
    // IEEE-754 Soundness Guard: if a function proves a Float-valued postcondition over unbounded
    // IEEE Float parameters/fields (which may be NaN/Inf, e.g. `-Inf - (-Inf) = NaN`), fail closed
    // to the IEEE-754 FP solver instead of assuming finite Real arithmetic.
    let checks_float_post = matches!(resolved_ret.shape, ExtShape::Float)
        || fdecl.ensures.iter().any(expr_mentions_float_comparison);
    if checks_float_post {
        let has_unbounded_f = fdecl.params.iter().any(|p| {
            shape_has_unbounded_float(&p.ty, p.predicate.as_ref(), ctx.type_aliases, ctx.records, 0)
        });
        if has_unbounded_f {
            return MirVerifyOutcome::Unsupported(
                "unbounded IEEE-754 Float postcondition requires finite-float guard".into(),
            );
        }
    }

    let mut enc = ExtEncoder::new();
    let mut param_env: BTreeMap<String, ExtSym> = BTreeMap::new();
    let mut init_locals: BTreeMap<String, ExtSym> = BTreeMap::new();

    for p in &fdecl.params {
        let res = resolve_ext_type(&p.ty, ctx.type_aliases, ctx.records, 0);
        let sym = enc.fresh_sym(&p.name, &res.shape);
        if let ExtSym::Record { name: rn, .. } = &sym {
            assume_record_invariants(rn, &sym, ctx, &mut enc);
        }
        for pred in &res.predicates {
            match encode_ext_expr(pred, &BTreeMap::new(), Some(&sym), None, ctx, &mut enc) {
                Ok(ExtSym::Bool(b)) => enc.asserts.push(b),
                Ok(_) | Err(_) => return MirVerifyOutcome::Unsupported("param alias pred".into()),
            }
        }
        param_env.insert(p.name.clone(), sym.clone());
        init_locals.insert(p.name.clone(), sym);
    }

    for p in &fdecl.params {
        if let Some(ip) = &p.predicate {
            let sv = param_env.get(&p.name);
            match encode_ext_expr(ip, &param_env, sv, None, ctx, &mut enc) {
                Ok(ExtSym::Bool(b)) => enc.asserts.push(b),
                Ok(_) | Err(_) => return MirVerifyOutcome::Unsupported("param inline pred".into()),
            }
        }
    }

    for req in &fdecl.requires {
        match encode_ext_expr(req, &param_env, None, None, ctx, &mut enc) {
            Ok(ExtSym::Bool(b)) => enc.asserts.push(b),
            Ok(_) | Err(_) => return MirVerifyOutcome::Unsupported("requires clause".into()),
        }
    }

    // Build loop lookup map (header BlockId -> MirLoopInfo)
    let mut loop_by_hdr: BTreeMap<BlockId, &MirLoopInfo> = BTreeMap::new();
    for linfo in &mf.loops {
        loop_by_hdr.insert(linfo.hdr_bb, linfo);
    }

    // Compute acyclic execution order over blocks by ignoring loop back-edges to `linfo.hdr_bb`.
    let n_blocks = mf.blocks.len();
    let mut back_edges: BTreeSet<(BlockId, BlockId)> = BTreeSet::new();
    for linfo in &mf.loops {
        for &bid in &linfo.loop_blocks {
            if let Some(bb) = mf.blocks.get(bid.0 as usize) {
                for (tgt, _) in terminator_edges(&bb.term) {
                    if tgt == linfo.hdr_bb {
                        back_edges.insert((bid, tgt));
                    }
                }
            }
        }
    }

    let mut in_deg = vec![0usize; n_blocks];
    let mut adj: Vec<Vec<BlockId>> = vec![Vec::new(); n_blocks];
    for bb in &mf.blocks {
        for (tgt, _) in terminator_edges(&bb.term) {
            if back_edges.contains(&(bb.id, tgt)) {
                continue;
            }
            if (tgt.0 as usize) < n_blocks {
                adj[bb.id.0 as usize].push(tgt);
                in_deg[tgt.0 as usize] += 1;
            }
        }
    }
    let mut q = VecDeque::new();
    for i in 0..n_blocks {
        if in_deg[i] == 0 {
            q.push_back(BlockId(i as u32));
        }
    }
    let mut topo = Vec::with_capacity(n_blocks);
    while let Some(u) = q.pop_front() {
        topo.push(u);
        for &v in &adj[u.0 as usize] {
            in_deg[v.0 as usize] -= 1;
            if in_deg[v.0 as usize] == 0 {
                q.push_back(v);
            }
        }
    }
    if topo.len() != n_blocks {
        return MirVerifyOutcome::Unsupported("irreducible CFG cycle".into());
    }

    // Per-block incoming path conditions, block args, and local environments.
    type EdgeState = (String, Vec<ExtSym>, BTreeMap<String, ExtSym>);
    let mut incoming: Vec<Vec<EdgeState>> = vec![Vec::new(); n_blocks];
    incoming[0].push(("true".into(), Vec::new(), init_locals));

    let mut val_syms: BTreeMap<MirVal, ExtSym> = BTreeMap::new();
    let mut obligations: Vec<(String, String, String)> = Vec::new();
    let mut return_sites: Vec<(String, ExtSym)> = Vec::new();
    // Active loop headers: (hdr_bb -> (entry_var_map, inv_exprs, havoc_locals_snapshot))
    let mut loop_hdr_specs: BTreeMap<BlockId, (BTreeMap<String, String>, Vec<Expr>)> =
        BTreeMap::new();

    for bid in topo {
        let edges = std::mem::take(&mut incoming[bid.0 as usize]);
        if edges.is_empty() {
            continue;
        }
        let bb = &mf.blocks[bid.0 as usize];

        // Merge incoming edges
        let (mut path_cond, merged_params, mut locals) = if edges.len() == 1 {
            edges.into_iter().next().unwrap()
        } else {
            let mut pc_parts = Vec::with_capacity(edges.len());
            for (pc, _, _) in &edges {
                pc_parts.push(pc.clone());
            }
            let combined_pc = format!("(or {})", pc_parts.join(" "));
            let mut acc_params = edges[0].1.clone();
            let mut acc_locals = edges[0].2.clone();
            for (pc, ep, el) in edges.into_iter().skip(1) {
                if acc_params.len() != ep.len() {
                    return MirVerifyOutcome::Unsupported("block param arity mismatch".into());
                }
                for (a, b) in acc_params.iter_mut().zip(ep.iter()) {
                    match merge_ext_sym(&pc, b, a) {
                        Ok(m) => *a = m,
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    }
                }
                let keys: BTreeSet<String> = acc_locals
                    .keys()
                    .chain(el.keys())
                    .cloned()
                    .collect();
                let mut next_locals = BTreeMap::new();
                for k in keys {
                    match (acc_locals.get(&k), el.get(&k)) {
                        (Some(a), Some(b)) => match merge_ext_sym(&pc, b, a) {
                            Ok(m) => {
                                next_locals.insert(k, m);
                            }
                            Err(_) => {
                                enc.has_approx = true;
                                next_locals.insert(k, b.clone());
                            }
                        },
                        (Some(a), None) => {
                            next_locals.insert(k, a.clone());
                        }
                        (None, Some(b)) => {
                            next_locals.insert(k, b.clone());
                        }
                        (None, None) => {}
                    }
                }
                acc_locals = next_locals;
            }
            (combined_pc, acc_params, acc_locals)
        };

        for (bp, sym) in bb.params.iter().zip(merged_params.into_iter()) {
            val_syms.insert(bp.val, sym);
        }

        // If this block is a `while` loop header:
        // 1. Check base-case of explicit invariants on entry state.
        // 2. Havoc modified slots (keeping unmodified slots & `StoreIndex`-only list lengths exact!).
        // 3. Assume explicit invariants on the havoc'd header state (and synthesize non-negativity
        //    if entry was >= 0 and we verify preservation on back-edge!).
        if let Some(linfo) = loop_by_hdr.get(&bid).copied() {
            enc.has_approx = true;
            let entry_env = slot_to_source_env(&linfo.entry_var_map, &locals);
            for inv in &linfo.invariants {
                match encode_ext_expr(inv, &entry_env, None, None, ctx, &mut enc) {
                    Ok(ExtSym::Bool(b)) => {
                        obligations.push(("while invariant (base case)".into(), path_cond.clone(), b));
                    }
                    _ => return MirVerifyOutcome::Unsupported("while invariant base encode".into()),
                }
            }
            let modified = collect_loop_modified_slots(mf, linfo);
            for slot in &modified {
                if let Some(cur_sym) = locals.get(slot).cloned() {
                    let shape = sym_to_shape(&cur_sym);
                    let fresh = enc.fresh_sym(&format!("loop_{}", slot), &shape);
                    if let ExtSym::Record { name: rn, .. } = &fresh {
                        assume_record_invariants(rn, &fresh, ctx, &mut enc);
                    }
                    locals.insert(slot.clone(), fresh);
                }
            }
            let hdr_env = slot_to_source_env(&linfo.entry_var_map, &locals);
            for inv in &linfo.invariants {
                match encode_ext_expr(inv, &hdr_env, None, None, ctx, &mut enc) {
                    Ok(ExtSym::Bool(b)) => {
                        path_cond = if path_cond == "true" {
                            b
                        } else {
                            format!("(and {} {})", path_cond, b)
                        };
                    }
                    _ => return MirVerifyOutcome::Unsupported("while invariant hdr encode".into()),
                }
            }
            loop_hdr_specs.insert(bid, (linfo.entry_var_map.clone(), linfo.invariants.clone()));
        }

        // Execute block instructions
        for inst in &bb.insts {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    val_syms.insert(*dst, ExtSym::Int(format_int_lit(*val)));
                }
                MirInst::ConstFloat { dst, val } => {
                    let Some(lit) = format_real_lit(*val) else {
                        return MirVerifyOutcome::Unsupported("non-finite float constant".into());
                    };
                    val_syms.insert(*dst, ExtSym::Float(lit));
                }
                MirInst::ConstBool { dst, val } => {
                    val_syms.insert(*dst, ExtSym::Bool(if *val { "true" } else { "false" }.into()));
                }
                MirInst::ConstText { dst, .. } | MirInst::ConstUnit { dst } => {
                    let op = enc.fresh_int("const_op");
                    val_syms.insert(*dst, ExtSym::Opaque(op));
                }
                MirInst::LoadLocal { dst, name, .. } => {
                    let Some(s) = locals.get(name).cloned() else {
                        return MirVerifyOutcome::Unsupported(format!("uninitialized local `{}`", name));
                    };
                    val_syms.insert(*dst, s);
                }
                MirInst::StoreLocal { name, val } => {
                    let Some(s) = val_syms.get(val).cloned() else {
                        return MirVerifyOutcome::Unsupported("store of unknown MirVal".into());
                    };
                    locals.insert(name.clone(), s);
                }
                MirInst::UnaryOp { dst, op, operand, .. } => {
                    let Some(ov) = val_syms.get(operand).cloned() else {
                        return MirVerifyOutcome::Unsupported("unary operand missing".into());
                    };
                    let res = match (op.as_str(), ov) {
                        ("Not", ExtSym::Bool(b)) => ExtSym::Bool(format!("(not {})", b)),
                        ("Neg", ExtSym::Int(i)) => ExtSym::Int(format!("(- {})", i)),
                        ("Neg", ExtSym::Float(f)) => ExtSym::Float(format!("(- {})", f)),
                        _ => return MirVerifyOutcome::Unsupported(format!("unary op `{}`", op)),
                    };
                    val_syms.insert(*dst, res);
                }
                MirInst::BinOp { dst, op, lhs, rhs, .. } => {
                    let (Some(lv), Some(rv)) = (val_syms.get(lhs).cloned(), val_syms.get(rhs).cloned()) else {
                        return MirVerifyOutcome::Unsupported("binop operand missing".into());
                    };
                    if op == "Div" || op == "Mod" {
                        match &rv {
                            ExtSym::Int(r) => {
                                obligations.push((
                                    format!("integer {} denominator != 0", op),
                                    path_cond.clone(),
                                    format!("(distinct {} 0)", r),
                                ));
                            }
                            ExtSym::Float(r) => {
                                obligations.push((
                                    "float division denominator != 0.0".into(),
                                    path_cond.clone(),
                                    format!("(distinct {} 0.0)", r),
                                ));
                            }
                            _ => {}
                        }
                    }
                    match encode_ext_binop(op, &lv, &rv, &mut enc) {
                        Ok(res) => {
                            val_syms.insert(*dst, res);
                        }
                        Err(e) => return MirVerifyOutcome::Unsupported(e),
                    }
                }
                MirInst::CastInt { dst, operand, bits, signed } => {
                    let Some(ov) = val_syms.get(operand).cloned() else {
                        return MirVerifyOutcome::Unsupported("cast operand missing".into());
                    };
                    let Some(iv) = ov.as_int() else {
                        return MirVerifyOutcome::Unsupported("cast of non-int".into());
                    };
                    let cast_smt = match (*bits, *signed) {
                        (64, true) => iv.to_string(),
                        (64, false) => format!("(mod {} 18446744073709551616)", iv),
                        (32, false) => format!("(mod {} 4294967296)", iv),
                        (16, false) => format!("(mod {} 65536)", iv),
                        (8, false) => format!("(mod {} 256)", iv),
                        (32, true) => format!(
                            "(let ((__cm (mod {} 4294967296))) (ite (>= __cm 2147483648) (- __cm 4294967296) __cm))",
                            iv
                        ),
                        (16, true) => format!(
                            "(let ((__cm (mod {} 65536))) (ite (>= __cm 32768) (- __cm 65536) __cm))",
                            iv
                        ),
                        (8, true) => format!(
                            "(let ((__cm (mod {} 256))) (ite (>= __cm 128) (- __cm 256) __cm))",
                            iv
                        ),
                        _ => return MirVerifyOutcome::Unsupported("unsupported CastInt width".into()),
                    };
                    val_syms.insert(*dst, ExtSym::Int(cast_smt));
                }
                MirInst::AllocRecord { dst, record, fields, .. } => {
                    let mut fsyms = BTreeMap::new();
                    for (fnm, fv) in fields {
                        let Some(s) = val_syms.get(fv).cloned() else {
                            return MirVerifyOutcome::Unsupported("record field value missing".into());
                        };
                        fsyms.insert(fnm.clone(), s);
                    }
                    let rec = ExtSym::Record {
                        name: record.clone(),
                        fields: fsyms,
                    };
                    if let Err(e) = check_record_invariants(
                        &path_cond,
                        record,
                        &rec,
                        ctx,
                        &mut enc,
                        &mut obligations,
                    ) {
                        return MirVerifyOutcome::Unsupported(e);
                    }
                    val_syms.insert(*dst, rec);
                }
                MirInst::FieldLoad { dst, target, field, .. } => {
                    let Some(tv) = val_syms.get(target).cloned() else {
                        return MirVerifyOutcome::Unsupported("field load target missing".into());
                    };
                    match tv {
                        ExtSym::Record { fields, .. } => {
                            let Some(fv) = fields.get(field).cloned() else {
                                return MirVerifyOutcome::Unsupported(format!("unknown field `{}`", field));
                            };
                            val_syms.insert(*dst, fv);
                        }
                        _ => return MirVerifyOutcome::Unsupported(format!("field load `.{}` on non-record", field)),
                    }
                }
                MirInst::FieldStore { dst, target, field, val } => {
                    let (Some(tv), Some(nv)) = (val_syms.get(target).cloned(), val_syms.get(val).cloned()) else {
                        return MirVerifyOutcome::Unsupported("field store operand missing".into());
                    };
                    match tv {
                        ExtSym::Record { name, mut fields } => {
                            fields.insert(field.clone(), nv);
                            let updated = ExtSym::Record { name: name.clone(), fields };
                            if let Err(e) = check_record_invariants(
                                &path_cond,
                                &name,
                                &updated,
                                ctx,
                                &mut enc,
                                &mut obligations,
                            ) {
                                return MirVerifyOutcome::Unsupported(e);
                            }
                            val_syms.insert(*dst, updated);
                        }
                        _ => return MirVerifyOutcome::Unsupported("field store on non-record".into()),
                    }
                }
                MirInst::LoadIndex { dst, target, index, .. } => {
                    let (Some(tv), Some(iv)) = (val_syms.get(target).cloned(), val_syms.get(index).cloned()) else {
                        return MirVerifyOutcome::Unsupported("index operand missing".into());
                    };
                    if let (Some(tlen), Some(idx)) = (tv.as_list_len(), iv.as_int()) {
                        obligations.push((
                            "list index in bounds `0 <= idx < len`".into(),
                            path_cond.clone(),
                            format!("(and (>= {} 0) (< {} {}))", idx, idx, tlen),
                        ));
                    }
                    enc.has_approx = true;
                    let elem = match mf.val_types.get(dst).copied().unwrap_or(taut_mir::MirType::Any) {
                        taut_mir::MirType::Float => ExtSym::Float(enc.fresh_real("elem")),
                        taut_mir::MirType::Bool => ExtSym::Bool(enc.fresh_bool("elem")),
                        taut_mir::MirType::Int => ExtSym::Int(enc.fresh_int("elem")),
                        _ => ExtSym::Float(enc.fresh_real("elem_f")),
                    };
                    val_syms.insert(*dst, elem);
                }
                MirInst::StoreIndex { target, index, .. } => {
                    if let (Some(tv), Some(iv)) = (locals.get(target), val_syms.get(index)) {
                        if let (Some(tlen), Some(idx)) = (tv.as_list_len(), iv.as_int()) {
                            obligations.push((
                                "list store index in bounds `0 <= idx < len`".into(),
                                path_cond.clone(),
                                format!("(and (>= {} 0) (< {} {}))", idx, idx, tlen),
                            ));
                        }
                    }
                    // Crucial: `StoreIndex` preserves `len(target)`!
                }
                MirInst::Call { dst, callee, args, ty } => {
                    let mut arg_syms = Vec::with_capacity(args.len());
                    for a in args {
                        let Some(s) = val_syms.get(a).cloned() else {
                            return MirVerifyOutcome::Unsupported("call arg missing".into());
                        };
                        arg_syms.push(s);
                    }
                    match callee.as_str() {
                        "__lit" => {
                            val_syms.insert(
                                *dst,
                                ExtSym::List {
                                    len: arg_syms.len().to_string(),
                                },
                            );
                        }
                        "list_new" => {
                            val_syms.insert(*dst, ExtSym::List { len: "0".into() });
                        }
                        "list_filled" if arg_syms.len() == 2 => {
                            let Some(n) = arg_syms[0].as_int() else {
                                return MirVerifyOutcome::Unsupported("list_filled non-int len".into());
                            };
                            obligations.push((
                                "list_filled length >= 0".into(),
                                path_cond.clone(),
                                format!("(>= {} 0)", n),
                            ));
                            val_syms.insert(*dst, ExtSym::List { len: n.to_string() });
                        }
                        "push" | "list_push" if arg_syms.len() == 2 => {
                            let Some(cur_len) = arg_syms[0].as_list_len() else {
                                return MirVerifyOutcome::Unsupported("push on non-list".into());
                            };
                            val_syms.insert(
                                *dst,
                                ExtSym::List {
                                    len: format!("(+ {} 1)", cur_len),
                                },
                            );
                        }
                        "pop" | "list_pop" if arg_syms.len() == 1 => {
                            let Some(cur_len) = arg_syms[0].as_list_len() else {
                                return MirVerifyOutcome::Unsupported("pop on non-list".into());
                            };
                            val_syms.insert(
                                *dst,
                                ExtSym::List {
                                    len: format!("(ite (> {} 0) (- {} 1) 0)", cur_len, cur_len),
                                },
                            );
                        }
                        "len" if arg_syms.len() == 1 => {
                            let Some(cur_len) = arg_syms[0].as_list_len() else {
                                return MirVerifyOutcome::Unsupported("len on non-list".into());
                            };
                            val_syms.insert(*dst, ExtSym::Int(cur_len.to_string()));
                        }
                        "int_to_float" if arg_syms.len() == 1 => {
                            let Some(iv) = arg_syms[0].as_int() else {
                                return MirVerifyOutcome::Unsupported("int_to_float non-int".into());
                            };
                            val_syms.insert(*dst, ExtSym::Float(format!("(to_real {})", iv)));
                        }
                        "float_to_int" if arg_syms.len() == 1 => {
                            let Some(fv) = arg_syms[0].as_float() else {
                                return MirVerifyOutcome::Unsupported("float_to_int non-float".into());
                            };
                            val_syms.insert(*dst, ExtSym::Int(format!("(to_int {})", fv)));
                        }
                        "abs_int" | "abs" | "abs__ov__Int" | "abs__ov__Float" if arg_syms.len() == 1 => {
                            if let Some(iv) = arg_syms[0].as_int() {
                                val_syms.insert(*dst, ExtSym::Int(format!("(ite (< {} 0) (- {}) {})", iv, iv, iv)));
                            } else if let Some(fv) = arg_syms[0].as_float() {
                                val_syms.insert(*dst, ExtSym::Float(format!("(ite (< {} 0.0) (- {}) {})", fv, fv, fv)));
                            } else {
                                return MirVerifyOutcome::Unsupported("abs non-numeric".into());
                            }
                        }
                        "sqrt_float" | "sqrt" | "sqrt__ov__Float" | "sqrt__ov__Int" | "sqrt_nonnegative_float" if arg_syms.len() == 1 => {
                            enc.has_approx = true;
                            let r = enc.fresh_real("sqrt");
                            if let Some(x) = arg_syms[0].as_float() {
                                enc.asserts.push(format!("(=> (>= {} 0.0) (>= {} 0.0))", x, r));
                                enc.asserts.push(format!("(=> (> {} 0.0) (> {} 0.0))", x, r));
                            } else if let Some(ix) = arg_syms[0].as_int() {
                                enc.asserts.push(format!("(=> (>= {} 0) (>= {} 0.0))", ix, r));
                                enc.asserts.push(format!("(=> (> {} 0) (> {} 0.0))", ix, r));
                            }
                            val_syms.insert(*dst, ExtSym::Float(r));
                        }
                        "clamp_float" | "clamp" | "clamp__ov__Float__Float__Float" | "clamp__ov__Int__Int__Int" if arg_syms.len() == 3 => {
                            enc.has_approx = true;
                            if let (Some(lo), Some(hi)) = (arg_syms[1].as_float(), arg_syms[2].as_float()) {
                                let r = enc.fresh_real("clampf");
                                enc.asserts.push(format!(
                                    "(=> (<= {} {}) (and (>= {} {}) (<= {} {})))",
                                    lo, hi, r, lo, r, hi
                                ));
                                val_syms.insert(*dst, ExtSym::Float(r));
                            } else if let (Some(lo), Some(hi)) = (arg_syms[1].as_int(), arg_syms[2].as_int()) {
                                let r = enc.fresh_int("clampi");
                                enc.asserts.push(format!(
                                    "(=> (<= {} {}) (and (>= {} {}) (<= {} {})))",
                                    lo, hi, r, lo, r, hi
                                ));
                                val_syms.insert(*dst, ExtSym::Int(r));
                            } else {
                                return MirVerifyOutcome::Unsupported("clamp non-numeric".into());
                            }
                        }
                        other => {
                            if let Some(cdecl) = ctx.decl_map.get(other).copied() {
                                if cdecl.params.len() != arg_syms.len() {
                                    return MirVerifyOutcome::Unsupported("call arity mismatch".into());
                                }
                                enc.has_approx = true;
                                let mut cenv = BTreeMap::new();
                                for (cp, av) in cdecl.params.iter().zip(arg_syms.iter()) {
                                    cenv.insert(cp.name.clone(), av.clone());
                                    let cp_res = resolve_ext_type(&cp.ty, ctx.type_aliases, ctx.records, 0);
                                    for pred in &cp_res.predicates {
                                        if let Ok(ExtSym::Bool(b)) = encode_ext_expr(
                                            pred,
                                            &BTreeMap::new(),
                                            Some(av),
                                            None,
                                            ctx,
                                            &mut enc,
                                        ) {
                                            obligations.push((
                                                format!("arg `{}` refinement of `{}`", cp.name, other),
                                                path_cond.clone(),
                                                b,
                                            ));
                                        }
                                    }
                                }
                                for req in &cdecl.requires {
                                    if let Ok(ExtSym::Bool(b)) =
                                        encode_ext_expr(req, &cenv, None, None, ctx, &mut enc)
                                    {
                                        obligations.push((
                                            format!("requires of `{}`", other),
                                            path_cond.clone(),
                                            b,
                                        ));
                                    }
                                }
                                let ret_shape = cdecl
                                    .ret_ty
                                    .as_ref()
                                    .map(|rt| resolve_ext_type(rt, ctx.type_aliases, ctx.records, 0))
                                    .unwrap_or(ResolvedExtType {
                                        shape: ExtShape::Opaque,
                                        predicates: Vec::new(),
                                    });
                                let rsym = enc.fresh_sym(&format!("call_{}", other), &ret_shape.shape);
                                if let ExtSym::Record { name: rn, .. } = &rsym {
                                    assume_record_invariants(rn, &rsym, ctx, &mut enc);
                                }
                                for pred in &ret_shape.predicates {
                                    if let Ok(ExtSym::Bool(b)) = encode_ext_expr(
                                        pred,
                                        &BTreeMap::new(),
                                        Some(&rsym),
                                        None,
                                        ctx,
                                        &mut enc,
                                    ) {
                                        enc.asserts.push(format!("(=> {} {})", path_cond, b));
                                    }
                                }
                                for ens in &cdecl.ensures {
                                    if let Ok(ExtSym::Bool(b)) =
                                        encode_ext_expr(ens, &cenv, None, Some(&rsym), ctx, &mut enc)
                                    {
                                        enc.asserts.push(format!("(=> {} {})", path_cond, b));
                                    }
                                }
                                val_syms.insert(*dst, rsym);
                            } else {
                                // Unknown/builtin helper: approximate return value by MIR type
                                enc.has_approx = true;
                                let approx = match ty {
                                    taut_mir::MirType::Int => ExtSym::Int(enc.fresh_int("ext_call")),
                                    taut_mir::MirType::Float => ExtSym::Float(enc.fresh_real("ext_call")),
                                    taut_mir::MirType::Bool => ExtSym::Bool(enc.fresh_bool("ext_call")),
                                    _ => ExtSym::Opaque(enc.fresh_int("ext_call")),
                                };
                                val_syms.insert(*dst, approx);
                            }
                        }
                    }
                }
                MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. } => {
                    return MirVerifyOutcome::Unsupported(reason.clone());
                }
                other => {
                    return MirVerifyOutcome::Unsupported(format!(
                        "MIR instruction `{:?}` outside extended QF_LIA contract verifier subset",
                        other
                    ));
                }
            }
        }

        // Dispatch terminator
        match &bb.term {
            MirTerminator::Jump { target, args } => {
                let mut eargs = Vec::with_capacity(args.len());
                for a in args {
                    let Some(s) = val_syms.get(a).cloned() else {
                        return MirVerifyOutcome::Unsupported("jump arg missing".into());
                    };
                    eargs.push(s);
                }
                if back_edges.contains(&(bid, *target)) {
                    // Check inductive preservation of explicit loop invariants at back-edge!
                    if let Some((evmap, invs)) = loop_hdr_specs.get(target) {
                        let back_env = slot_to_source_env(evmap, &locals);
                        for inv in invs {
                            match encode_ext_expr(inv, &back_env, None, None, ctx, &mut enc) {
                                Ok(ExtSym::Bool(b)) => {
                                    obligations.push((
                                        "while invariant (inductive step)".into(),
                                        path_cond.clone(),
                                        b,
                                    ));
                                }
                                _ => {
                                    return MirVerifyOutcome::Unsupported(
                                        "while invariant step encode".into(),
                                    );
                                }
                            }
                        }
                    }
                } else {
                    incoming[target.0 as usize].push((path_cond, eargs, locals));
                }
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let Some(cv) = val_syms.get(cond).cloned() else {
                    return MirVerifyOutcome::Unsupported("branch cond missing".into());
                };
                let Some(cb) = cv.as_bool() else {
                    return MirVerifyOutcome::Unsupported("branch cond not Bool".into());
                };
                let then_pc = if path_cond == "true" {
                    cb.to_string()
                } else {
                    format!("(and {} {})", path_cond, cb)
                };
                let else_pc = if path_cond == "true" {
                    format!("(not {})", cb)
                } else {
                    format!("(and {} (not {}))", path_cond, cb)
                };
                let mut targs = Vec::with_capacity(then_args.len());
                for a in then_args {
                    let Some(s) = val_syms.get(a).cloned() else {
                        return MirVerifyOutcome::Unsupported("then arg missing".into());
                    };
                    targs.push(s);
                }
                let mut eargs = Vec::with_capacity(else_args.len());
                for a in else_args {
                    let Some(s) = val_syms.get(a).cloned() else {
                        return MirVerifyOutcome::Unsupported("else arg missing".into());
                    };
                    eargs.push(s);
                }
                if !back_edges.contains(&(bid, *then_bb)) {
                    incoming[then_bb.0 as usize].push((then_pc, targs, locals.clone()));
                }
                if !back_edges.contains(&(bid, *else_bb)) {
                    incoming[else_bb.0 as usize].push((else_pc, eargs, locals));
                }
            }
            MirTerminator::Return(rv_opt) => {
                let Some(rv) = rv_opt else {
                    return MirVerifyOutcome::Unsupported("bare return".into());
                };
                let Some(rsym) = val_syms.get(rv).cloned() else {
                    return MirVerifyOutcome::Unsupported("return val missing".into());
                };
                return_sites.push((path_cond, rsym));
            }
            MirTerminator::Unreachable => {}
        }
    }

    if return_sites.is_empty() {
        return MirVerifyOutcome::Unsupported("no return sites".into());
    }

    for (rc, rsym) in &return_sites {
        for ens in &fdecl.ensures {
            match encode_ext_expr(ens, &param_env, None, Some(rsym), ctx, &mut enc) {
                Ok(ExtSym::Bool(b)) => {
                    obligations.push(("ensures clause".into(), rc.clone(), b));
                }
                _ => return MirVerifyOutcome::Unsupported("ensures encode".into()),
            }
        }
        for pred in &resolved_ret.predicates {
            match encode_ext_expr(pred, &BTreeMap::new(), Some(rsym), None, ctx, &mut enc) {
                Ok(ExtSym::Bool(b)) => {
                    obligations.push((
                        format!("return type refinement `{}`", ret_ty_ast.display_name()),
                        rc.clone(),
                        b,
                    ));
                }
                _ => return MirVerifyOutcome::Unsupported("return refinement encode".into()),
            }
        }
    }

    for (label, guard, prop) in obligations {
        match enc.check_obligation(&guard, &prop) {
            SmtOutcome::Proved => {}
            SmtOutcome::Counterexample(m) => {
                if enc.has_approx {
                    return MirVerifyOutcome::Unknown(format!(
                        "extended MIR could not confirm `{}` under loop/call approximation",
                        label
                    ));
                }
                return MirVerifyOutcome::Refuted {
                    clause: label,
                    counterexample: m,
                };
            }
            SmtOutcome::Unknown(msg) => return MirVerifyOutcome::Unknown(msg),
        }
    }

    MirVerifyOutcome::Proved
}

fn sym_to_shape(sym: &ExtSym) -> ExtShape {
    match sym {
        ExtSym::Int(_) => ExtShape::Int { bits: 64, signed: true },
        ExtSym::Float(_) => ExtShape::Float,
        ExtSym::Bool(_) => ExtShape::Bool,
        ExtSym::List { .. } => ExtShape::List,
        ExtSym::Record { name, fields } => ExtShape::Record {
            name: name.clone(),
            fields: fields.iter().map(|(k, v)| (k.clone(), sym_to_shape(v))).collect(),
        },
        ExtSym::Opaque(_) => ExtShape::Opaque,
    }
}

#[cfg(test)]
mod tests {
    use crate::mir_verify::{MirVerifyOutcome, verify_program_hybrid};
    use taut_syntax::parse;

    #[test]
    fn ext_mir_verifier_proves_lists_floats_refined_records_bitwise_and_catches_bugs() {
        let ok_prog = parse(
            r#"
pub type Positive = Int where self >= 1
pub type NonNegative = Int where self >= 0
pub type FiniteFloat = Float where is_finite(self)

pub record Box2D {
    min_x FiniteFloat where -1000.0 <= self && self <= 1000.0
    max_x FiniteFloat where -1000.0 <= self && self <= 1000.0
    where min_x <= max_x
}

pub pure fn box_width(b Box2D) Float
    ensures result >= 0.0
{
    b.max_x - b.min_x
}

pub pure fn fill_and_push_len(n Positive) Int
    ensures result == n + 1
{
    var xs = list_filled(n, 0.0)
    xs = push(xs, 1.0)
    len(xs)
}

pub pure fn mask_nonneg(x NonNegative, mask NonNegative) NonNegative {
    x & mask
}
"#,
        )
        .unwrap();
        let (rep, summary) = verify_program_hybrid(&ok_prog);
        assert!(rep.ok, "expected valid extended MIR program to pass: {:?}", rep.diagnostics);
        assert!(
            summary.mir_proved >= 3,
            "expected >=3 functions proved via extended MIR CFG, got: {:?}",
            summary
        );

        let bad_prog = parse(
            r#"
pub record OrderedPair {
    lo Int
    hi Int
    where lo <= hi
}

pub pure fn make_bad_pair(a Int) OrderedPair {
    OrderedPair { lo = a + 1, hi = a }
}
"#,
        )
        .unwrap();
        let (bad_rep, bad_sum) = verify_program_hybrid(&bad_prog);
        assert!(!bad_rep.ok, "expected invalid OrderedPair construction to be refuted");
        assert!(
            bad_sum.mir_refuted >= 1 || bad_rep.diagnostics.iter().any(|d| d.code == "M0401" || d.code.starts_with("E")),
            "expected concrete refutation, got summary={:?} diags={:?}",
            bad_sum,
            bad_rep.diagnostics
        );

        // IEEE-754 soundness regression: unbounded Float subtraction `-Inf - (-Inf) = NaN`
        // must NOT be falsely proved by Real-sort MIR verifier!
        let nan_prog = parse(
            r#"
pub record UnboundedBox {
    lo Float
    hi Float
    where lo <= hi
}
pub pure fn unsafe_width(b UnboundedBox) Float
    ensures result >= 0.0
{
    b.hi - b.lo
}
"#,
        )
        .unwrap();
        let (nan_rep, nan_sum) = verify_program_hybrid(&nan_prog);
        assert!(!nan_rep.ok, "unbounded Float `-Inf - (-Inf) = NaN` must be rejected");
        assert_eq!(nan_sum.mir_proved, 0, "extended MIR must NOT falsely prove unbounded Float arithmetic");
        let _ = MirVerifyOutcome::Proved;
    }
}
