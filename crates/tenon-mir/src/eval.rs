//! Independent Reference Evaluator for `tenon-mir` (`eval_mir_fn`).
//!
//! Directly executes MIR CFG basic blocks with MLIR-style block arguments and explicit local
//! variable slots so control-flow semantics (`if`, short-circuit `&&`/`||`/`=>`, early `return`,
//! `var` side effects) can be cross-checked independently against Cranelift JIT and LLVM AOT.

use crate::{MirFunction, MirInst, MirProgram, MirTerminator, MirVal};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum MirValue {
    Int(i64),
    Bool(bool),
    Float(f64),
    Text(String),
    Record {
        name: String,
        fields: BTreeMap<String, MirValue>,
    },
    Unit,
}

impl MirValue {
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
}

pub fn eval_mir_fn(
    prog: &MirProgram,
    fn_name: &str,
    args: &[MirValue],
) -> Result<MirValue, String> {
    let mut steps_left = 1_000_000usize;
    eval_mir_fn_bounded(prog, fn_name, args, &mut steps_left)
}

fn eval_mir_fn_bounded(
    prog: &MirProgram,
    fn_name: &str,
    args: &[MirValue],
    steps_left: &mut usize,
) -> Result<MirValue, String> {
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
                    let rv = eval_mir_fn_bounded(prog, callee, &cargs, steps_left)?;
                    vals.insert(*dst, rv);
                }
                MirInst::RcMove { .. } => {}
                MirInst::Unsupported { reason, .. } => {
                    return Err(format!("unsupported MIR op in `{}`: {}", fn_name, reason));
                }
                other => {
                    return Err(format!(
                        "unsupported MIR instruction in Milestone-1 evaluator: {:?}",
                        other
                    ));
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

fn eval_binop(op: &str, lhs: MirValue, rhs: MirValue) -> Result<MirValue, String> {
    match (op, lhs, rhs) {
        ("Add", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_add(b))),
        ("Sub", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_sub(b))),
        ("Mul", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_mul(b))),
        ("Div", MirValue::Int(a), MirValue::Int(b)) => {
            if b == 0 {
                Err("division by zero in MIR evaluator".into())
            } else {
                Ok(MirValue::Int(a.wrapping_div(b)))
            }
        }
        ("Mod", MirValue::Int(a), MirValue::Int(b)) => {
            if b == 0 {
                Err("modulo by zero in MIR evaluator".into())
            } else {
                Ok(MirValue::Int(a.wrapping_rem(b)))
            }
        }
        ("BitAnd", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a & b)),
        ("BitOr", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a | b)),
        ("BitXor", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a ^ b)),
        ("Shl", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_shl(b as u32))),
        ("Shr", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Int(a.wrapping_shr(b as u32))),
        ("Eq", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a == b)),
        ("Ne", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a != b)),
        ("Lt", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a < b)),
        ("Le", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a <= b)),
        ("Gt", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a > b)),
        ("Ge", MirValue::Int(a), MirValue::Int(b)) => Ok(MirValue::Bool(a >= b)),
        ("Eq", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a == b)),
        ("Ne", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a != b)),
        ("And", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a && b)),
        ("Or", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(a || b)),
        ("Implies", MirValue::Bool(a), MirValue::Bool(b)) => Ok(MirValue::Bool(!a || b)),
        ("Add", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a + b)),
        ("Sub", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a - b)),
        ("Mul", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a * b)),
        ("Div", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Float(a / b)),
        ("Eq", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a == b)),
        ("Ne", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a != b)),
        ("Lt", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a < b)),
        ("Le", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a <= b)),
        ("Gt", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a > b)),
        ("Ge", MirValue::Float(a), MirValue::Float(b)) => Ok(MirValue::Bool(a >= b)),
        (other, l, r) => Err(format!("unsupported MIR binop `{}` on ({:?}, {:?})", other, l, r)),
    }
}
