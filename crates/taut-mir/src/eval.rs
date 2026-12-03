//! Independent Reference & Model-Checking Evaluator for `taut-mir` (`eval_mir_fn`).
//!
//! Directly executes MIR CFG basic blocks with MLIR-style block arguments and explicit local
//! variable slots so control-flow, exact two's-complement integer arithmetic, records, enums,
//! tuples, lists, and canonical value-semantic `Map`/`Set` operations share ONE semantics across
//! Cranelift JIT, LLVM AOT, and the executable `StateMachine` model checker.

use crate::{MirFunction, MirInst, MirProgram, MirTerminator, MirVal};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub enum MirValue {
    Int(i64),
    Bool(bool),
    Float(f64),
    Text(String),
    Record {
        name: String,
        fields: BTreeMap<String, MirValue>,
    },
    Enum {
        enum_name: String,
        variant: String,
        fields: Vec<MirValue>,
    },
    Tuple(Vec<MirValue>),
    List(Vec<MirValue>),
    Map(BTreeMap<MirValue, MirValue>),
    Set(BTreeSet<MirValue>),
    Unit,
}

impl MirValue {
    fn tag_rank(&self) -> u8 {
        match self {
            MirValue::Unit => 0,
            MirValue::Bool(_) => 1,
            MirValue::Int(_) => 2,
            MirValue::Float(_) => 3,
            MirValue::Text(_) => 4,
            MirValue::Tuple(_) => 5,
            MirValue::List(_) => 6,
            MirValue::Set(_) => 7,
            MirValue::Map(_) => 8,
            MirValue::Enum { .. } => 9,
            MirValue::Record { .. } => 10,
        }
    }

    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            MirValue::Int(n) => Ok(*n),
            MirValue::Bool(b) => Ok(if *b { 1 } else { 0 }),
            other => Err(format!("expected Int, found {:?}", other)),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            MirValue::Bool(b) => Ok(*b),
            MirValue::Int(n) => Ok(*n != 0),
            other => Err(format!("expected Bool, found {:?}", other)),
        }
    }

    /// Format a `MirValue` as valid, human-readable Taut expression syntax (used for
    /// counterexample trace display and compiled replay code generation).
    pub fn format_taut_expr(&self) -> String {
        match self {
            MirValue::Int(n) => n.to_string(),
            MirValue::Bool(b) => if *b { "true" } else { "false" }.into(),
            MirValue::Float(x) => format!("{:?}", x),
            MirValue::Text(s) => format!("{:?}", s),
            MirValue::Unit => "()".into(),
            MirValue::Tuple(es) => {
                let parts: Vec<String> = es.iter().map(|e| e.format_taut_expr()).collect();
                format!("({})", parts.join(", "))
            }
            MirValue::List(es) => {
                let parts: Vec<String> = es.iter().map(|e| e.format_taut_expr()).collect();
                format!("[{}]", parts.join(", "))
            }
            MirValue::Set(es) => {
                let parts: Vec<String> = es.iter().map(|e| e.format_taut_expr()).collect();
                format!("{{{}}}", parts.join(", "))
            }
            MirValue::Map(m) => {
                let parts: Vec<String> = m
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.format_taut_expr(), v.format_taut_expr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            MirValue::Enum {
                variant, fields, ..
            } => {
                if fields.is_empty() {
                    variant.clone()
                } else {
                    let parts: Vec<String> = fields.iter().map(|e| e.format_taut_expr()).collect();
                    format!("{}({})", variant, parts.join(", "))
                }
            }
            MirValue::Record { name, fields } => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{} = {}", k, v.format_taut_expr()))
                    .collect();
                format!("{} {{ {} }}", name, parts.join(", "))
            }
        }
    }
}

impl PartialEq for MirValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (MirValue::Unit, MirValue::Unit) => true,
            (MirValue::Bool(a), MirValue::Bool(b)) => a == b,
            (MirValue::Int(a), MirValue::Int(b)) => a == b,
            (MirValue::Float(a), MirValue::Float(b)) => a.to_bits() == b.to_bits(),
            (MirValue::Text(a), MirValue::Text(b)) => a == b,
            (MirValue::Tuple(a), MirValue::Tuple(b)) => a == b,
            (MirValue::List(a), MirValue::List(b)) => a == b,
            (MirValue::Set(a), MirValue::Set(b)) => a == b,
            (MirValue::Map(a), MirValue::Map(b)) => a == b,
            (
                MirValue::Enum {
                    enum_name: ea,
                    variant: va,
                    fields: fa,
                },
                MirValue::Enum {
                    enum_name: eb,
                    variant: vb,
                    fields: fb,
                },
            ) => ea == eb && va == vb && fa == fb,
            (
                MirValue::Record {
                    name: na,
                    fields: fa,
                },
                MirValue::Record {
                    name: nb,
                    fields: fb,
                },
            ) => na == nb && fa == fb,
            _ => false,
        }
    }
}

impl Eq for MirValue {}

impl PartialOrd for MirValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MirValue {
    fn cmp(&self, other: &Self) -> Ordering {
        let ra = self.tag_rank();
        let rb = other.tag_rank();
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (MirValue::Unit, MirValue::Unit) => Ordering::Equal,
            (MirValue::Bool(a), MirValue::Bool(b)) => a.cmp(b),
            (MirValue::Int(a), MirValue::Int(b)) => a.cmp(b),
            (MirValue::Float(a), MirValue::Float(b)) => a.to_bits().cmp(&b.to_bits()),
            (MirValue::Text(a), MirValue::Text(b)) => a.cmp(b),
            (MirValue::Tuple(a), MirValue::Tuple(b)) => a.cmp(b),
            (MirValue::List(a), MirValue::List(b)) => a.cmp(b),
            (MirValue::Set(a), MirValue::Set(b)) => a.cmp(b),
            (MirValue::Map(a), MirValue::Map(b)) => a.cmp(b),
            (
                MirValue::Enum {
                    enum_name: ea,
                    variant: va,
                    fields: fa,
                },
                MirValue::Enum {
                    enum_name: eb,
                    variant: vb,
                    fields: fb,
                },
            ) => ea.cmp(eb).then_with(|| va.cmp(vb)).then_with(|| fa.cmp(fb)),
            (
                MirValue::Record {
                    name: na,
                    fields: fa,
                },
                MirValue::Record {
                    name: nb,
                    fields: fb,
                },
            ) => na.cmp(nb).then_with(|| fa.cmp(fb)),
            _ => Ordering::Equal,
        }
    }
}

fn opt_some(v: MirValue) -> MirValue {
    MirValue::Enum {
        enum_name: "Option".into(),
        variant: "Some".into(),
        fields: vec![v],
    }
}

fn opt_none() -> MirValue {
    MirValue::Enum {
        enum_name: "Option".into(),
        variant: "None".into(),
        fields: Vec::new(),
    }
}

pub fn eval_mir_fn(
    prog: &MirProgram,
    fn_name: &str,
    args: &[MirValue],
) -> Result<MirValue, String> {
    let (val, _) = eval_mir_fn_with_output(prog, fn_name, args)?;
    Ok(val)
}

/// Evaluates `fn_name(args)` on `MirProgram`, capturing any stdout lines emitted via
/// `print_int`, `sys_write_stdout`, or `sys_write_stderr` (used by the browser WASM playground
/// and MIR execution tests).
pub fn eval_mir_fn_with_output(
    prog: &MirProgram,
    fn_name: &str,
    args: &[MirValue],
) -> Result<(MirValue, Vec<String>), String> {
    let mut steps_left = 1_000_000usize;
    let mut output = Vec::new();
    let val = eval_mir_fn_bounded(prog, fn_name, args, &mut steps_left, &mut output)?;
    Ok((val, output))
}

fn eval_mir_fn_bounded(
    prog: &MirProgram,
    fn_name: &str,
    args: &[MirValue],
    steps_left: &mut usize,
    output: &mut Vec<String>,
) -> Result<MirValue, String> {
    // Handle built-in & canonical stdlib static constructors before looking up MIR functions
    if let Some(res) = try_eval_builtin_call(fn_name, args, output)? {
        return Ok(res);
    }

    let f: &MirFunction = prog
        .functions
        .iter()
        .find(|f| f.name == fn_name)
        .ok_or_else(|| format!("MIR function `{}` not found", fn_name))?;
    if f.params.len() != args.len() {
        return Err(format!(
            "MIR function `{}` expects {} arg(s), got {}",
            fn_name,
            f.params.len(),
            args.len()
        ));
    }
    let mut locals: BTreeMap<String, MirValue> = BTreeMap::new();
    for ((pname, _), aval) in f.params.iter().zip(args.iter()) {
        locals.insert(pname.clone(), aval.clone());
    }
    let mut vals: BTreeMap<MirVal, MirValue> = BTreeMap::new();
    let mut cur_bb = 0usize;

    loop {
        if *steps_left == 0 {
            return Err(format!("MIR evaluator step budget exceeded in `{}`", fn_name));
        }
        *steps_left -= 1;
        let bb = f
            .blocks
            .get(cur_bb)
            .ok_or_else(|| format!("invalid block bb{} in `{}`", cur_bb, fn_name))?;
        for inst in &bb.insts {
            match inst {
                MirInst::ConstInt { dst, val } => {
                    vals.insert(*dst, MirValue::Int(*val));
                }
                MirInst::ConstFloat { dst, val } => {
                    vals.insert(*dst, MirValue::Float(*val));
                }
                MirInst::ConstBool { dst, val } => {
                    vals.insert(*dst, MirValue::Bool(*val));
                }
                MirInst::ConstText { dst, val } => {
                    vals.insert(*dst, MirValue::Text(val.clone()));
                }
                MirInst::ConstUnit { dst } => {
                    vals.insert(*dst, MirValue::Unit);
                }
                MirInst::LoadLocal { dst, name, .. } => {
                    let v = locals
                        .get(name)
                        .cloned()
                        .ok_or_else(|| format!("load of uninitialized local `${}` in `{}`", name, fn_name))?;
                    vals.insert(*dst, v);
                }
                MirInst::StoreLocal { name, val } => {
                    let v = vals
                        .get(val)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in store", val.0))?;
                    locals.insert(name.clone(), v);
                }
                MirInst::UnaryOp { dst, op, operand, .. } => {
                    let ov = vals
                        .get(operand)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in unary", operand.0))?;
                    let res = match (op.as_str(), ov) {
                        ("Neg", MirValue::Int(n)) => MirValue::Int(n.wrapping_neg()),
                        ("Neg", MirValue::Float(x)) => MirValue::Float(-x),
                        ("Not", MirValue::Bool(b)) => MirValue::Bool(!b),
                        ("BitNot", MirValue::Int(n)) => MirValue::Int(!n),
                        (other, v) => {
                            return Err(format!("unsupported MIR unary op `{}` on {:?}", other, v));
                        }
                    };
                    vals.insert(*dst, res);
                }
                MirInst::BinOp { dst, op, lhs, rhs, .. } => {
                    let lv = vals
                        .get(lhs)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in binop lhs", lhs.0))?;
                    let rv = vals
                        .get(rhs)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in binop rhs", rhs.0))?;
                    let res = eval_binop(op, lv, rv)?;
                    vals.insert(*dst, res);
                }
                MirInst::CastInt { dst, operand, bits, signed } => {
                    let ov = vals
                        .get(operand)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in cast", operand.0))?;
                    let MirValue::Int(n) = ov else {
                        return Err(format!("CastInt expected Int operand, got {:?}", ov));
                    };
                    let res = crate::eval_cast_int(n, *bits, *signed)?;
                    vals.insert(*dst, MirValue::Int(res));
                }
                MirInst::LoadIndex { dst, target, index, .. } => {
                    let tv = vals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in LoadIndex target", target.0))?;
                    let iv = vals
                        .get(index)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in LoadIndex index", index.0))?;
                    match (tv, iv) {
                        (MirValue::List(xs), MirValue::Int(i)) => {
                            if i < 0 || (i as usize) >= xs.len() {
                                return Err(format!("list index {} out of bounds (len={})", i, xs.len()));
                            }
                            vals.insert(*dst, xs[i as usize].clone());
                        }
                        (MirValue::Map(m), key) => {
                            let v = m
                                .get(&key)
                                .cloned()
                                .ok_or_else(|| format!("map key `{}` not found", key.format_taut_expr()))?;
                            vals.insert(*dst, v);
                        }
                        (t, i) => {
                            return Err(format!("unsupported LoadIndex on ({:?})[{:?}]", t, i));
                        }
                    }
                }
                MirInst::StoreIndex { target, index, val, .. } => {
                    let iv = vals
                        .get(index)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in StoreIndex index", index.0))?;
                    let nv = vals
                        .get(val)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in StoreIndex val", val.0))?;
                    let cur = locals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("StoreIndex on uninitialized local `${}`", target))?;
                    match (cur, iv) {
                        (MirValue::List(mut xs), MirValue::Int(i)) => {
                            if i < 0 || (i as usize) >= xs.len() {
                                return Err(format!("list store index {} out of bounds (len={})", i, xs.len()));
                            }
                            xs[i as usize] = nv;
                            locals.insert(target.clone(), MirValue::List(xs));
                        }
                        (MirValue::Map(mut m), key) => {
                            m.insert(key, nv);
                            locals.insert(target.clone(), MirValue::Map(m));
                        }
                        (t, i) => {
                            return Err(format!("unsupported StoreIndex on ({:?})[{:?}]", t, i));
                        }
                    }
                }
                MirInst::AllocRecord { dst, record, fields, .. } => {
                    let mut map = BTreeMap::new();
                    for (fname, fval) in fields {
                        let v = vals
                            .get(fval)
                            .cloned()
                            .ok_or_else(|| format!("undefined SSA value %{} in record field `{}`", fval.0, fname))?;
                        map.insert(fname.clone(), v);
                    }
                    vals.insert(
                        *dst,
                        MirValue::Record {
                            name: record.clone(),
                            fields: map,
                        },
                    );
                }
                MirInst::AllocEnum { dst, enum_name, variant, fields } => {
                    let mut fvs = Vec::with_capacity(fields.len());
                    for fv in fields {
                        fvs.push(
                            vals.get(fv)
                                .cloned()
                                .ok_or_else(|| format!("undefined SSA value %{} in enum field", fv.0))?,
                        );
                    }
                    vals.insert(
                        *dst,
                        MirValue::Enum {
                            enum_name: enum_name.clone(),
                            variant: variant.clone(),
                            fields: fvs,
                        },
                    );
                }
                MirInst::EnumTagEq { dst, target, variant } => {
                    let tv = vals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in EnumTagEq", target.0))?;
                    let matched = match tv {
                        MirValue::Enum { variant: v, .. } => v == *variant,
                        _ => false,
                    };
                    vals.insert(*dst, MirValue::Bool(matched));
                }
                MirInst::EnumFieldLoad { dst, target, index, .. } => {
                    let tv = vals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in EnumFieldLoad", target.0))?;
                    let MirValue::Enum { variant, fields, .. } = tv else {
                        return Err(format!("EnumFieldLoad on non-enum {:?}", tv));
                    };
                    let fv = fields
                        .get(*index)
                        .cloned()
                        .ok_or_else(|| format!("enum variant `{}` has no field index {}", variant, index))?;
                    vals.insert(*dst, fv);
                }
                MirInst::AllocTuple { dst, elems } => {
                    let mut es = Vec::with_capacity(elems.len());
                    for e in elems {
                        es.push(
                            vals.get(e)
                                .cloned()
                                .ok_or_else(|| format!("undefined SSA value %{} in tuple elem", e.0))?,
                        );
                    }
                    vals.insert(*dst, MirValue::Tuple(es));
                }
                MirInst::TupleLoad { dst, target, index, .. } => {
                    let tv = vals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in TupleLoad", target.0))?;
                    let MirValue::Tuple(es) = tv else {
                        return Err(format!("TupleLoad on non-tuple {:?}", tv));
                    };
                    let ev = es
                        .get(*index)
                        .cloned()
                        .ok_or_else(|| format!("tuple index {} out of bounds (len={})", index, es.len()))?;
                    vals.insert(*dst, ev);
                }
                MirInst::AllocList { dst, elems } => {
                    let mut es = Vec::with_capacity(elems.len());
                    for e in elems {
                        es.push(
                            vals.get(e)
                                .cloned()
                                .ok_or_else(|| format!("undefined SSA value %{} in list elem", e.0))?,
                        );
                    }
                    vals.insert(*dst, MirValue::List(es));
                }
                MirInst::FieldLoad { dst, target, field, .. } => {
                    let tv = vals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in field load", target.0))?;
                    let MirValue::Record { name, fields } = tv else {
                        return Err(format!("FieldLoad `{}` on non-record {:?}", field, tv));
                    };
                    let fv = fields
                        .get(field)
                        .cloned()
                        .ok_or_else(|| format!("record `{}` has no field `{}`", name, field))?;
                    vals.insert(*dst, fv);
                }
                MirInst::FieldStore { dst, target, field, val } => {
                    let tv = vals
                        .get(target)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in field store", target.0))?;
                    let nv = vals
                        .get(val)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in field store value", val.0))?;
                    let MirValue::Record { name, mut fields } = tv else {
                        return Err(format!("FieldStore `{}` on non-record {:?}", field, tv));
                    };
                    if !fields.contains_key(field) {
                        return Err(format!("record `{}` has no field `{}`", name, field));
                    }
                    fields.insert(field.clone(), nv);
                    vals.insert(*dst, MirValue::Record { name, fields });
                }
                MirInst::Call { dst, callee, args, .. } => {
                    let mut cargs = Vec::with_capacity(args.len());
                    for a in args {
                        cargs.push(
                            vals.get(a)
                                .cloned()
                                .ok_or_else(|| format!("undefined SSA value %{} in call", a.0))?,
                        );
                    }
                    let rv = eval_mir_fn_bounded(prog, callee, &cargs, steps_left, output)?;
                    vals.insert(*dst, rv);
                }
                MirInst::MethodCall {
                    dst,
                    receiver,
                    method,
                    args,
                    inout_slot,
                    inout_field,
                    ..
                } => {
                    let rv = vals
                        .get(receiver)
                        .cloned()
                        .ok_or_else(|| format!("undefined SSA value %{} in method receiver", receiver.0))?;
                    let mut margs = Vec::with_capacity(args.len());
                    for a in args {
                        margs.push(
                            vals.get(a)
                                .cloned()
                                .ok_or_else(|| format!("undefined SSA value %{} in method arg", a.0))?,
                        );
                    }
                    let (ret_val, updated_recv) =
                        eval_method_call(prog, rv, method, &margs, steps_left, output)?;
                    if let Some(new_r) = updated_recv {
                        if let Some(slot) = inout_slot {
                            locals.insert(slot.clone(), new_r);
                        } else if let Some((slot, fname)) = inout_field {
                            let cur = locals.get(slot).cloned().ok_or_else(|| {
                                format!("inout field writeback on missing local `${}`", slot)
                            })?;
                            let MirValue::Record { name, mut fields } = cur else {
                                return Err(format!(
                                    "inout field `{}.{}` writeback on non-record",
                                    slot, fname
                                ));
                            };
                            fields.insert(fname.clone(), new_r);
                            locals.insert(slot.clone(), MirValue::Record { name, fields });
                        }
                    }
                    vals.insert(*dst, ret_val);
                }
                MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. } => {
                    return Err(format!("unsupported MIR op in `{}`: {}", fn_name, reason));
                }
            }
        }
        match &bb.term {
            MirTerminator::Jump { target, args } => {
                let ti = target.0 as usize;
                let next_bb = f
                    .blocks
                    .get(ti)
                    .ok_or_else(|| format!("invalid jump target bb{}", target.0))?;
                if args.len() != next_bb.params.len() {
                    return Err(format!(
                        "jump bb{} -> bb{} arg count mismatch ({} vs {})",
                        cur_bb,
                        ti,
                        args.len(),
                        next_bb.params.len()
                    ));
                }
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(
                        vals.get(a)
                            .cloned()
                            .ok_or_else(|| format!("undefined edge arg %{}", a.0))?,
                    );
                }
                for (bp, av) in next_bb.params.iter().zip(eval_args.into_iter()) {
                    vals.insert(bp.val, av);
                }
                cur_bb = ti;
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cv = vals
                    .get(cond)
                    .ok_or_else(|| format!("undefined branch cond %{}", cond.0))?
                    .as_bool()?;
                let (target, edge_args) = if cv {
                    (*then_bb, then_args.as_slice())
                } else {
                    (*else_bb, else_args.as_slice())
                };
                let ti = target.0 as usize;
                let next_bb = f
                    .blocks
                    .get(ti)
                    .ok_or_else(|| format!("invalid branch target bb{}", target.0))?;
                if edge_args.len() != next_bb.params.len() {
                    return Err(format!(
                        "branch bb{} -> bb{} arg count mismatch ({} vs {})",
                        cur_bb,
                        ti,
                        edge_args.len(),
                        next_bb.params.len()
                    ));
                }
                let mut eval_args = Vec::with_capacity(edge_args.len());
                for a in edge_args {
                    eval_args.push(
                        vals.get(a)
                            .cloned()
                            .ok_or_else(|| format!("undefined edge arg %{}", a.0))?,
                    );
                }
                for (bp, av) in next_bb.params.iter().zip(eval_args.into_iter()) {
                    vals.insert(bp.val, av);
                }
                cur_bb = ti;
            }
            MirTerminator::Return(Some(v)) => {
                return vals
                    .get(v)
                    .cloned()
                    .ok_or_else(|| format!("undefined return value %{}", v.0));
            }
            MirTerminator::Return(None) => return Ok(MirValue::Unit),
            MirTerminator::Unreachable => {
                return Err(format!("executed unreachable block bb{} in `{}`", cur_bb, fn_name));
            }
        }
    }
}

fn try_eval_builtin_call(
    fn_name: &str,
    args: &[MirValue],
    output: &mut Vec<String>,
) -> Result<Option<MirValue>, String> {
    match fn_name {
        "print" if args.len() == 1 => {
            let text = match &args[0] {
                MirValue::Int(n) => n.to_string(),
                MirValue::Float(x) => {
                    let clean = if *x == 0.0 { 0.0 } else { *x };
                    format!("{}", clean)
                }
                MirValue::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
                MirValue::Text(s) => s.clone(),
                other => other.format_taut_expr(),
            };
            output.push(text);
            Ok(Some(MirValue::Unit))
        }
        "print_int" if args.len() == 1 => {
            let n = args[0].as_i64()?;
            output.push(n.to_string());
            Ok(Some(MirValue::Int(n)))
        }
        "sys_write_stdout" | "sys_write_stderr" if args.len() == 1 => {
            let text = match &args[0] {
                MirValue::Text(s) => s.clone(),
                other => other.format_taut_expr(),
            };
            let n = text.len() as i64;
            output.push(text);
            Ok(Some(MirValue::Int(n)))
        }
        "panic" if args.len() == 1 => {
            let msg = match &args[0] {
                MirValue::Text(s) => s.clone(),
                other => other.format_taut_expr(),
            };
            Err(format!("panic: {}", msg))
        }
        "Ok" if args.len() == 1 => Ok(Some(MirValue::Enum {
            enum_name: "Result".into(),
            variant: "Ok".into(),
            fields: vec![args[0].clone()],
        })),
        "Err" if args.len() == 1 => Ok(Some(MirValue::Enum {
            enum_name: "Result".into(),
            variant: "Err".into(),
            fields: vec![args[0].clone()],
        })),
        "Some" if args.len() == 1 => Ok(Some(opt_some(args[0].clone()))),
        "str_concat" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Text(a), MirValue::Text(b)) => Ok(Some(MirValue::Text(format!("{a}{b}")))),
            _ => Err("`str_concat` expects (Text, Text)".into()),
        },
        "byte_at" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Text(s), MirValue::Int(i)) => {
                if *i < 0 || (*i as usize) >= s.len() {
                    Ok(Some(MirValue::Int(-1)))
                } else {
                    Ok(Some(MirValue::Int(s.as_bytes()[*i as usize] as i64)))
                }
            }
            _ => Err("`byte_at` expects (Text, Int)".into()),
        },
        "str_slice" if args.len() == 3 => match (&args[0], &args[1], &args[2]) {
            (MirValue::Text(s), MirValue::Int(a), MirValue::Int(b)) => {
                let start = (*a).clamp(0, s.len() as i64) as usize;
                let end = (*b).clamp(start as i64, s.len() as i64) as usize;
                Ok(Some(MirValue::Text(
                    String::from_utf8_lossy(&s.as_bytes()[start..end]).into_owned(),
                )))
            }
            _ => Err("`str_slice` expects (Text, Int, Int)".into()),
        },
        "byte_to_text" if args.len() == 1 => {
            let b = (args[0].as_i64()? & 0xff) as u8;
            Ok(Some(MirValue::Text(
                String::from_utf8_lossy(&[b]).into_owned(),
            )))
        }
        "int_to_float" if args.len() == 1 => {
            Ok(Some(MirValue::Float(args[0].as_i64()? as f64)))
        }
        "float_to_int" if args.len() == 1 => match &args[0] {
            MirValue::Float(x) => Ok(Some(MirValue::Int(*x as i64))),
            other => Err(format!("`float_to_int` expects Float, got {:?}", other)),
        },
        "float_to_text" if args.len() == 1 => match &args[0] {
            MirValue::Float(x) => Ok(Some(MirValue::Text(format!("{}", x)))),
            other => Err(format!("`float_to_text` expects Float, got {:?}", other)),
        },
        "clz" if args.len() == 1 => Ok(Some(MirValue::Int(
            (args[0].as_i64()? as u64).leading_zeros() as i64,
        ))),
        "ctz" if args.len() == 1 => Ok(Some(MirValue::Int(
            (args[0].as_i64()? as u64).trailing_zeros() as i64,
        ))),
        "popcnt" if args.len() == 1 => Ok(Some(MirValue::Int(
            (args[0].as_i64()? as u64).count_ones() as i64,
        ))),
        "Map.new" | "Map.with_capacity" | "Map.with_seed" | "OrderedMap.new" => {
            Ok(Some(MirValue::Map(BTreeMap::new())))
        }
        "Set.new" | "Set.with_capacity" | "Set.with_seed" | "OrderedSet.new" => {
            Ok(Some(MirValue::Set(BTreeSet::new())))
        }
        "Set.from_list" | "OrderedSet.from_list" => {
            if args.len() != 1 {
                return Err(format!("`{}` expects 1 arg, got {}", fn_name, args.len()));
            }
            let MirValue::List(xs) = &args[0] else {
                return Err(format!("`{}` expects List, got {:?}", fn_name, args[0]));
            };
            let set: BTreeSet<MirValue> = xs.iter().cloned().collect();
            Ok(Some(MirValue::Set(set)))
        }
        "len" => {
            if args.len() != 1 {
                return Err(format!("`len` expects 1 arg, got {}", args.len()));
            }
            let n = match &args[0] {
                MirValue::List(xs) => xs.len() as i64,
                MirValue::Set(s) => s.len() as i64,
                MirValue::Map(m) => m.len() as i64,
                MirValue::Text(t) => t.len() as i64,
                other => return Err(format!("`len` unsupported on {:?}", other)),
            };
            Ok(Some(MirValue::Int(n)))
        }
        "push" => {
            if args.len() != 2 {
                return Err(format!("`push` expects 2 args, got {}", args.len()));
            }
            let MirValue::List(mut xs) = args[0].clone() else {
                return Err(format!("`push` expects List first arg, got {:?}", args[0]));
            };
            xs.push(args[1].clone());
            Ok(Some(MirValue::List(xs)))
        }
        "list_filled" | "List.filled" => {
            if args.len() != 2 {
                return Err(format!("`list_filled` expects 2 args, got {}", args.len()));
            }
            let n = args[0].as_i64()?;
            if n < 0 {
                return Err(format!("`list_filled` negative length {}", n));
            }
            Ok(Some(MirValue::List(vec![args[1].clone(); n as usize])))
        }
        "min" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int((*a).min(*b)))),
            _ => Ok(None),
        },
        "max" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int((*a).max(*b)))),
            _ => Ok(None),
        },
        "abs" if args.len() == 1 => match &args[0] {
            MirValue::Int(a) => Ok(Some(MirValue::Int(a.wrapping_abs()))),
            _ => Ok(None),
        },
        "wrapping_add" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int(a.wrapping_add(*b)))),
            _ => Ok(None),
        },
        "wrapping_sub" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int(a.wrapping_sub(*b)))),
            _ => Ok(None),
        },
        "wrapping_mul" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int(a.wrapping_mul(*b)))),
            _ => Ok(None),
        },
        "saturating_add" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int(a.saturating_add(*b)))),
            _ => Ok(None),
        },
        "saturating_sub" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int(a.saturating_sub(*b)))),
            _ => Ok(None),
        },
        "saturating_mul" if args.len() == 2 => match (&args[0], &args[1]) {
            (MirValue::Int(a), MirValue::Int(b)) => Ok(Some(MirValue::Int(a.saturating_mul(*b)))),
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}

/// Evaluates `recv.method(args)`. Returns `(return_value, Option<updated_receiver>)`.
fn eval_method_call(
    prog: &MirProgram,
    recv: MirValue,
    method: &str,
    args: &[MirValue],
    steps_left: &mut usize,
    output: &mut Vec<String>,
) -> Result<(MirValue, Option<MirValue>), String> {
    match recv {
        MirValue::Map(mut m) => match method {
            "len" => Ok((MirValue::Int(m.len() as i64), None)),
            "is_empty" => Ok((MirValue::Bool(m.is_empty()), None)),
            "has" | "contains_key" => {
                if args.len() != 1 {
                    return Err(format!("Map.{} expects 1 arg", method));
                }
                Ok((MirValue::Bool(m.contains_key(&args[0])), None))
            }
            "get" => {
                if args.len() != 1 {
                    return Err("Map.get expects 1 arg".into());
                }
                let out = match m.get(&args[0]) {
                    Some(v) => opt_some(v.clone()),
                    None => opt_none(),
                };
                Ok((out, None))
            }
            "get_or" => {
                if args.len() != 2 {
                    return Err("Map.get_or expects 2 args".into());
                }
                let out = m.get(&args[0]).cloned().unwrap_or_else(|| args[1].clone());
                Ok((out, None))
            }
            "with" => {
                if args.len() != 2 {
                    return Err("Map.with expects 2 args".into());
                }
                m.insert(args[0].clone(), args[1].clone());
                Ok((MirValue::Map(m), None))
            }
            "set" => {
                if args.len() != 2 {
                    return Err("Map.set expects 2 args".into());
                }
                m.insert(args[0].clone(), args[1].clone());
                Ok((MirValue::Unit, Some(MirValue::Map(m))))
            }
            "insert" => {
                if args.len() != 2 {
                    return Err("Map.insert expects 2 args".into());
                }
                let prev = m.insert(args[0].clone(), args[1].clone());
                let out = match prev {
                    Some(v) => opt_some(v),
                    None => opt_none(),
                };
                Ok((out, Some(MirValue::Map(m))))
            }
            "remove" => {
                if args.len() != 1 {
                    return Err("Map.remove expects 1 arg".into());
                }
                let prev = m.remove(&args[0]);
                let out = match prev {
                    Some(v) => opt_some(v),
                    None => opt_none(),
                };
                Ok((out, Some(MirValue::Map(m))))
            }
            "clear" => {
                m.clear();
                Ok((MirValue::Unit, Some(MirValue::Map(m))))
            }
            "keys" => Ok((MirValue::List(m.keys().cloned().collect()), None)),
            "values" => Ok((MirValue::List(m.values().cloned().collect()), None)),
            "extend" => {
                if args.len() != 1 {
                    return Err("Map.extend expects 1 arg".into());
                }
                let MirValue::Map(other) = &args[0] else {
                    return Err("Map.extend expects Map arg".into());
                };
                for (k, v) in other {
                    m.insert(k.clone(), v.clone());
                }
                Ok((MirValue::Unit, Some(MirValue::Map(m))))
            }
            other => Err(format!("unsupported Map method `.{}` in MIR evaluator", other)),
        },
        MirValue::Set(mut s) => match method {
            "len" => Ok((MirValue::Int(s.len() as i64), None)),
            "is_empty" => Ok((MirValue::Bool(s.is_empty()), None)),
            "contains" => {
                if args.len() != 1 {
                    return Err("Set.contains expects 1 arg".into());
                }
                Ok((MirValue::Bool(s.contains(&args[0])), None))
            }
            "insert" => {
                if args.len() != 1 {
                    return Err("Set.insert expects 1 arg".into());
                }
                let added = s.insert(args[0].clone());
                Ok((MirValue::Bool(added), Some(MirValue::Set(s))))
            }
            "remove" => {
                if args.len() != 1 {
                    return Err("Set.remove expects 1 arg".into());
                }
                let removed = s.remove(&args[0]);
                Ok((MirValue::Bool(removed), Some(MirValue::Set(s))))
            }
            "clear" => {
                s.clear();
                Ok((MirValue::Unit, Some(MirValue::Set(s))))
            }
            "union_with" => {
                if args.len() != 1 {
                    return Err("Set.union_with expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.union_with expects Set arg".into());
                };
                let u: BTreeSet<MirValue> = s.union(o).cloned().collect();
                Ok((MirValue::Set(u), None))
            }
            "intersection" => {
                if args.len() != 1 {
                    return Err("Set.intersection expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.intersection expects Set arg".into());
                };
                let inter: BTreeSet<MirValue> = s.intersection(o).cloned().collect();
                Ok((MirValue::Set(inter), None))
            }
            "difference" => {
                if args.len() != 1 {
                    return Err("Set.difference expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.difference expects Set arg".into());
                };
                let diff: BTreeSet<MirValue> = s.difference(o).cloned().collect();
                Ok((MirValue::Set(diff), None))
            }
            "symmetric_difference" => {
                if args.len() != 1 {
                    return Err("Set.symmetric_difference expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.symmetric_difference expects Set arg".into());
                };
                let sd: BTreeSet<MirValue> = s.symmetric_difference(o).cloned().collect();
                Ok((MirValue::Set(sd), None))
            }
            "is_subset" => {
                if args.len() != 1 {
                    return Err("Set.is_subset expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.is_subset expects Set arg".into());
                };
                Ok((MirValue::Bool(s.is_subset(o)), None))
            }
            "is_superset" => {
                if args.len() != 1 {
                    return Err("Set.is_superset expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.is_superset expects Set arg".into());
                };
                Ok((MirValue::Bool(s.is_superset(o)), None))
            }
            "is_disjoint" => {
                if args.len() != 1 {
                    return Err("Set.is_disjoint expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.is_disjoint expects Set arg".into());
                };
                Ok((MirValue::Bool(s.is_disjoint(o)), None))
            }
            "extend" => {
                if args.len() != 1 {
                    return Err("Set.extend expects 1 arg".into());
                }
                let MirValue::Set(o) = &args[0] else {
                    return Err("Set.extend expects Set arg".into());
                };
                for x in o {
                    s.insert(x.clone());
                }
                Ok((MirValue::Unit, Some(MirValue::Set(s))))
            }
            "items" => Ok((MirValue::List(s.into_iter().collect()), None)),
            other => Err(format!("unsupported Set method `.{}` in MIR evaluator", other)),
        },
        MirValue::List(mut xs) => match method {
            "len" => Ok((MirValue::Int(xs.len() as i64), None)),
            "is_empty" => Ok((MirValue::Bool(xs.is_empty()), None)),
            "get" => {
                if args.len() != 1 {
                    return Err("List.get expects 1 arg".into());
                }
                let idx = args[0].as_i64()?;
                if idx < 0 || (idx as usize) >= xs.len() {
                    Ok((opt_none(), None))
                } else {
                    Ok((opt_some(xs[idx as usize].clone()), None))
                }
            }
            "set" => {
                if args.len() != 2 {
                    return Err("List.set expects 2 args".into());
                }
                let idx = args[0].as_i64()?;
                if idx < 0 || (idx as usize) >= xs.len() {
                    Ok((MirValue::Bool(false), None))
                } else {
                    xs[idx as usize] = args[1].clone();
                    Ok((MirValue::Bool(true), Some(MirValue::List(xs))))
                }
            }
            "first" => match xs.first() {
                Some(v) => Ok((opt_some(v.clone()), None)),
                None => Ok((opt_none(), None)),
            },
            "last" => match xs.last() {
                Some(v) => Ok((opt_some(v.clone()), None)),
                None => Ok((opt_none(), None)),
            },
            "push" => {
                if args.len() != 1 {
                    return Err("List.push expects 1 arg".into());
                }
                xs.push(args[0].clone());
                Ok((MirValue::Unit, Some(MirValue::List(xs))))
            }
            "contains" => {
                if args.len() != 1 {
                    return Err("List.contains expects 1 arg".into());
                }
                Ok((MirValue::Bool(xs.contains(&args[0])), None))
            }
            other => Err(format!("unsupported List method `.{}` in MIR evaluator", other)),
        },
        MirValue::Record { ref name, .. } => {
            let qname = format!("{}.{}", name, method);
            let mut full_args = Vec::with_capacity(args.len() + 1);
            full_args.push(recv);
            full_args.extend(args.iter().cloned());
            let rv = eval_mir_fn_bounded(prog, &qname, &full_args, steps_left, output)?;
            Ok((rv, None))
        }
        MirValue::Enum { ref enum_name, .. } => {
            let qname = format!("{}.{}", enum_name, method);
            let mut full_args = Vec::with_capacity(args.len() + 1);
            full_args.push(recv);
            full_args.extend(args.iter().cloned());
            let rv = eval_mir_fn_bounded(prog, &qname, &full_args, steps_left, output)?;
            Ok((rv, None))
        }
        other => Err(format!(
            "unsupported method call `.{}` on {:?}",
            method, other
        )),
    }
}

fn eval_binop(op: &str, lhs: MirValue, rhs: MirValue) -> Result<MirValue, String> {
    match (op, lhs, rhs) {
        ("Add", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_add(b))),
        ("Sub", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_sub(b))),
        ("Mul", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_mul(b))),
        ("Div", MirValue::Int(a), MirValue::Int(b)) => {
            if b == 0 || (a == i64::MIN && b == -1) {
                Err(format!("invalid integer division {} / {} in MIR evaluator", a, b))
            } else {
                Ok(MirValue::Int(a.wrapping_div(b)))
            }
        }
        ("Mod", MirValue::Int(a), MirValue::Int(b)) => {
            if b == 0 || (a == i64::MIN && b == -1) {
                Err(format!("invalid integer modulo {} % {} in MIR evaluator", a, b))
            } else {
                Ok(MirValue::Int(a.wrapping_rem(b)))
            }
        }
        ("BitAnd", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a & b)),
        ("BitOr", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a | b)),
        ("BitXor", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a ^ b)),
        ("Shl", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_shl(b as u32))),
        ("Shr", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_shr(b as u32))),
        ("Lt", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a < b)),
        ("Le", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a <= b)),
        ("Gt", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a > b)),
        ("Ge", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a >= b)),
        ("And", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a && b)),
        ("Or", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a || b)),
        ("Implies", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(!a || b)),
        ("Add", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a + b)),
        ("Sub", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a - b)),
        ("Mul", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a * b)),
        ("Div", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a / b)),
        ("Lt", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a < b)),
        ("Le", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a <= b)),
        ("Gt", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a > b)),
        ("Ge", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a >= b)),
        ("Concat", MirValue::Text(a), MirValue::Text(b)) => Ok(MirValue::Text(format!("{}{}", a, b))),
        // Structural value equality across all Taut types (IEEE-754 for Float)
        ("Eq", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a == b)),
        ("Ne", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a != b)),
        ("Eq", l, r) => Ok(MirValue::Bool(l == r)),
        ("Ne", l, r) => Ok(MirValue::Bool(l != r)),
        (other, l, r) => Err(format!("unsupported MIR binop `{}` on ({:?}, {:?})", other, l, r)),
    }
}
