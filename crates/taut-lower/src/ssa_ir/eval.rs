//! Independent Reference Interpreter for [`LoweredModule`] with exact Perceus RC heap tracking.
//!
//! Used as the canonical semantic & memory-safety oracle against Cranelift JIT and LLVM AOT:
//! verifies exact return values, `live_objects == 0` leak freedom, COW clones, stack promotions,
//! and FIP drop-reuse hits.

use std::collections::BTreeMap;
use taut_mir::eval_cast_int;

use crate::ssa_ir::{
    LoweredBinOp, LoweredBlockId, LoweredFn, LoweredInst, LoweredModule, LoweredTerminator,
    LoweredType, LoweredUnaryOp, LoweredVal,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoweredValue {
    I64(i64),
    Bool(bool),
    F64(f64),
    RcPtr(u64),
    StackPtr(u64),
    Unit,
}

impl LoweredValue {
    pub fn as_i64(self) -> Result<i64, String> {
        match self {
            LoweredValue::I64(v) => Ok(v),
            LoweredValue::Bool(b) => Ok(if b { 1 } else { 0 }),
            LoweredValue::F64(f) => Ok(f.to_bits() as i64),
            LoweredValue::RcPtr(p) | LoweredValue::StackPtr(p) => Ok(p as i64),
            LoweredValue::Unit => Ok(0),
        }
    }

    fn as_bool(self) -> Result<bool, String> {
        match self {
            LoweredValue::Bool(b) => Ok(b),
            LoweredValue::I64(v) => Ok(v != 0),
            other => Err(format!("expected Bool, got {:?}", other)),
        }
    }

    fn as_f64(self) -> Result<f64, String> {
        match self {
            LoweredValue::F64(f) => Ok(f),
            LoweredValue::I64(v) => Ok(f64::from_bits(v as u64)),
            other => Err(format!("expected F64, got {:?}", other)),
        }
    }

    fn as_ptr(self) -> Result<u64, String> {
        match self {
            LoweredValue::RcPtr(p) | LoweredValue::StackPtr(p) => Ok(p),
            LoweredValue::I64(v) => Ok(v as u64),
            other => Err(format!("expected pointer, got {:?}", other)),
        }
    }

    fn default_for(ty: LoweredType) -> Self {
        match ty {
            LoweredType::I64 => LoweredValue::I64(0),
            LoweredType::Bool => LoweredValue::Bool(false),
            LoweredType::F64 => LoweredValue::F64(0.0),
            LoweredType::RcPtr => LoweredValue::RcPtr(0),
            LoweredType::StackPtr => LoweredValue::StackPtr(0),
            LoweredType::Unit => LoweredValue::Unit,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoweredExecStats {
    pub live_objects: usize,
    pub heap_allocs: usize,
    pub stack_allocs: usize,
    pub fip_reuses: usize,
    pub cow_clones: usize,
    pub rc_incs: usize,
    pub rc_decs: usize,
    pub steps: usize,
}

#[derive(Debug, Clone)]
struct HeapObj {
    rc: i64,
    tag: i64,
    rc_mask: u64,
    cap: usize,
    fields: Vec<LoweredValue>,
}

#[derive(Debug, Clone)]
struct StackObj {
    tag: i64,
    fields: Vec<LoweredValue>,
}

struct ExecState {
    next_heap_id: u64,
    next_stack_id: u64,
    heap: BTreeMap<u64, HeapObj>,
    stack: BTreeMap<u64, StackObj>,
    stats: LoweredExecStats,
    max_steps: usize,
}

impl ExecState {
    fn new() -> Self {
        Self {
            next_heap_id: 1,
            next_stack_id: 1,
            heap: BTreeMap::new(),
            stack: BTreeMap::new(),
            stats: LoweredExecStats::default(),
            max_steps: 2_000_000,
        }
    }

    fn alloc_heap(&mut self, tag: i64, field_count: usize, rc_mask: i64) -> u64 {
        let id = self.next_heap_id;
        self.next_heap_id += 1;
        self.heap.insert(
            id,
            HeapObj {
                rc: 1,
                tag,
                rc_mask: rc_mask as u64,
                cap: field_count,
                fields: vec![LoweredValue::I64(0); field_count],
            },
        );
        self.stats.heap_allocs += 1;
        self.stats.live_objects = self.heap.len();
        id
    }

    fn alloc_stack(&mut self, tag: i64, field_count: usize) -> u64 {
        let id = self.next_stack_id;
        self.next_stack_id += 1;
        self.stack.insert(
            id,
            StackObj {
                tag,
                fields: vec![LoweredValue::I64(0); field_count],
            },
        );
        self.stats.stack_allocs += 1;
        id
    }

    fn rc_inc(&mut self, ptr: u64) -> Result<(), String> {
        if ptr == 0 {
            return Ok(());
        }
        let obj = self
            .heap
            .get_mut(&ptr)
            .ok_or_else(|| format!("use-after-free in RcInc on handle {}", ptr))?;
        obj.rc += 1;
        self.stats.rc_incs += 1;
        Ok(())
    }

    fn rc_dec(&mut self, ptr: u64) -> Result<(), String> {
        if ptr == 0 {
            return Ok(());
        }
        self.stats.rc_decs += 1;
        let rc_after = {
            let obj = self
                .heap
                .get_mut(&ptr)
                .ok_or_else(|| format!("double-free / UAF in RcDec on handle {}", ptr))?;
            obj.rc -= 1;
            obj.rc
        };
        if rc_after == 0 {
            let obj = self.heap.remove(&ptr).unwrap();
            self.stats.live_objects = self.heap.len();
            for (idx, fv) in obj.fields.into_iter().enumerate() {
                if idx < 64 && ((obj.rc_mask >> idx) & 1) != 0 {
                    let child = fv.as_ptr()?;
                    self.rc_dec(child)?;
                }
            }
        }
        Ok(())
    }

    fn drop_reuse(
        &mut self,
        ptr: u64,
        tag: i64,
        field_count: usize,
        rc_mask: i64,
    ) -> Result<u64, String> {
        if ptr != 0 {
            let can_reuse = self
                .heap
                .get(&ptr)
                .is_some_and(|o| o.rc == 1 && o.cap >= field_count);
            if can_reuse {
                let (old_mask, old_fields) = {
                    let obj = self.heap.get_mut(&ptr).unwrap();
                    let om = obj.rc_mask;
                    let of = std::mem::replace(
                        &mut obj.fields,
                        vec![LoweredValue::I64(0); field_count],
                    );
                    obj.tag = tag;
                    obj.rc_mask = rc_mask as u64;
                    (om, of)
                };
                for (idx, fv) in old_fields.into_iter().enumerate() {
                    if idx < 64 && ((old_mask >> idx) & 1) != 0 {
                        self.rc_dec(fv.as_ptr()?)?;
                    }
                }
                self.stats.fip_reuses += 1;
                return Ok(ptr);
            }
            self.rc_dec(ptr)?;
        }
        Ok(self.alloc_heap(tag, field_count, rc_mask))
    }

    fn ensure_unique(&mut self, ptr: u64) -> Result<u64, String> {
        if ptr == 0 {
            return Err("null object in StoreObjFieldCow".into());
        }
        let is_unique = self
            .heap
            .get(&ptr)
            .ok_or_else(|| format!("UAF in ensure_unique on handle {}", ptr))?
            .rc
            == 1;
        if is_unique {
            return Ok(ptr);
        }
        let cloned = self.heap.get(&ptr).unwrap().clone();
        let new_id = self.next_heap_id;
        self.next_heap_id += 1;
        for (idx, fv) in cloned.fields.iter().enumerate() {
            if idx < 64 && ((cloned.rc_mask >> idx) & 1) != 0 {
                self.rc_inc(fv.as_ptr()?)?;
            }
        }
        self.heap.insert(
            new_id,
            HeapObj {
                rc: 1,
                tag: cloned.tag,
                rc_mask: cloned.rc_mask,
                cap: cloned.fields.len(),
                fields: cloned.fields,
            },
        );
        self.stats.heap_allocs += 1;
        self.stats.cow_clones += 1;
        self.rc_dec(ptr)?;
        self.stats.live_objects = self.heap.len();
        Ok(new_id)
    }

    fn eval_fn(
        &mut self,
        module: &LoweredModule,
        f: &LoweredFn,
        args: &[LoweredValue],
    ) -> Result<LoweredValue, String> {
        if args.len() != f.params.len() {
            return Err(format!(
                "fn `{}` expects {} args, got {}",
                f.name,
                f.params.len(),
                args.len()
            ));
        }
        let bb_map: BTreeMap<LoweredBlockId, usize> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut slots: Vec<LoweredValue> = f
            .slots
            .iter()
            .map(|s| LoweredValue::default_for(s.ty))
            .collect();
        let mut ssa: BTreeMap<LoweredVal, LoweredValue> = BTreeMap::new();
        let mut cur_bb_idx = 0usize;
        let mut incoming_args: Vec<LoweredValue> = args.to_vec();
        let mut frame_stack_ids: Vec<u64> = Vec::new();

        loop {
            let bb = &f.blocks[cur_bb_idx];
            if incoming_args.len() != bb.params.len() {
                return Err(format!(
                    "block `{}` expected {} params, got {}",
                    bb.label,
                    bb.params.len(),
                    incoming_args.len()
                ));
            }
            for (bp, val) in bb.params.iter().zip(incoming_args.iter()) {
                ssa.insert(bp.val, *val);
            }
            for inst in &bb.insts {
                self.stats.steps += 1;
                if self.stats.steps > self.max_steps {
                    return Err("lowered IR interpreter step limit exceeded".into());
                }
                match inst {
                    LoweredInst::ConstI64 { dst, val } => {
                        ssa.insert(*dst, LoweredValue::I64(*val));
                    }
                    LoweredInst::ConstBool { dst, val } => {
                        ssa.insert(*dst, LoweredValue::Bool(*val));
                    }
                    LoweredInst::ConstF64 { dst, val } => {
                        ssa.insert(*dst, LoweredValue::F64(*val));
                    }
                    LoweredInst::ConstUnit { dst } => {
                        ssa.insert(*dst, LoweredValue::Unit);
                    }
                    LoweredInst::LoadSlot { dst, slot, .. } => {
                        ssa.insert(*dst, slots[*slot]);
                    }
                    LoweredInst::MoveSlot { dst, slot, ty } => {
                        let v = slots[*slot];
                        slots[*slot] = LoweredValue::default_for(*ty);
                        ssa.insert(*dst, v);
                    }
                    LoweredInst::StoreSlot { slot, val, .. } => {
                        slots[*slot] = ssa[val];
                    }
                    LoweredInst::Unary {
                        dst, op, operand, ..
                    } => {
                        let v = ssa[operand];
                        let out = match op {
                            LoweredUnaryOp::NegI64 => LoweredValue::I64(v.as_i64()?.wrapping_neg()),
                            LoweredUnaryOp::NegF64 => LoweredValue::F64(-v.as_f64()?),
                            LoweredUnaryOp::NotBool => LoweredValue::Bool(!v.as_bool()?),
                            LoweredUnaryOp::BitNotI64 => LoweredValue::I64(!v.as_i64()?),
                        };
                        ssa.insert(*dst, out);
                    }
                    LoweredInst::Binary {
                        dst, op, lhs, rhs, ..
                    } => {
                        let lv = ssa[lhs];
                        let rv = ssa[rhs];
                        let out = eval_binop(*op, lv, rv)?;
                        ssa.insert(*dst, out);
                    }
                    LoweredInst::CastInt {
                        dst,
                        operand,
                        bits,
                        signed,
                    } => {
                        let v = eval_cast_int(ssa[operand].as_i64()?, *bits, *signed)?;
                        ssa.insert(*dst, LoweredValue::I64(v));
                    }
                    LoweredInst::AllocObj {
                        dst,
                        tag,
                        field_count,
                        rc_mask,
                        stack_promoted,
                    } => {
                        if *stack_promoted {
                            let id = self.alloc_stack(*tag, *field_count);
                            frame_stack_ids.push(id);
                            ssa.insert(*dst, LoweredValue::StackPtr(id));
                        } else {
                            let id = self.alloc_heap(*tag, *field_count, *rc_mask);
                            ssa.insert(*dst, LoweredValue::RcPtr(id));
                        }
                    }
                    LoweredInst::AllocReuseObj {
                        dst,
                        reuse_from,
                        tag,
                        field_count,
                        rc_mask,
                    } => {
                        let old_ptr = ssa[reuse_from].as_ptr()?;
                        let id = self.drop_reuse(old_ptr, *tag, *field_count, *rc_mask)?;
                        ssa.insert(*dst, LoweredValue::RcPtr(id));
                    }
                    LoweredInst::InitObjField {
                        obj,
                        field_idx,
                        val,
                        stack_promoted,
                    } => {
                        let p = ssa[obj].as_ptr()?;
                        let v = ssa[val];
                        if *stack_promoted {
                            self.stack
                                .get_mut(&p)
                                .ok_or("missing stack obj")?
                                .fields[*field_idx] = v;
                        } else {
                            self.heap
                                .get_mut(&p)
                                .ok_or("missing heap obj")?
                                .fields[*field_idx] = v;
                        }
                    }
                    LoweredInst::LoadObjField {
                        dst,
                        obj,
                        field_idx,
                        stack_promoted,
                        ..
                    } => {
                        let p = ssa[obj].as_ptr()?;
                        let v = if *stack_promoted {
                            self.stack.get(&p).ok_or("missing stack obj")?.fields[*field_idx]
                        } else {
                            self.heap.get(&p).ok_or("missing heap obj")?.fields[*field_idx]
                        };
                        ssa.insert(*dst, v);
                    }
                    LoweredInst::LoadObjTag {
                        dst,
                        obj,
                        stack_promoted,
                    } => {
                        let p = ssa[obj].as_ptr()?;
                        let t = if *stack_promoted {
                            self.stack.get(&p).ok_or("missing stack obj")?.tag
                        } else {
                            self.heap.get(&p).ok_or("missing heap obj")?.tag
                        };
                        ssa.insert(*dst, LoweredValue::I64(t));
                    }
                    LoweredInst::StoreObjFieldCow {
                        dst,
                        obj,
                        field_idx,
                        val,
                        stack_promoted,
                        ..
                    } => {
                        let p = ssa[obj].as_ptr()?;
                        let v = ssa[val];
                        if *stack_promoted {
                            self.stack
                                .get_mut(&p)
                                .ok_or("missing stack obj")?
                                .fields[*field_idx] = v;
                            ssa.insert(*dst, LoweredValue::StackPtr(p));
                        } else {
                            let uniq = self.ensure_unique(p)?;
                            let old_rc = {
                                let ho = self.heap.get_mut(&uniq).ok_or("missing heap obj")?;
                                let is_rc = *field_idx < 64 && ((ho.rc_mask >> *field_idx) & 1) != 0;
                                let old = ho.fields[*field_idx];
                                ho.fields[*field_idx] = v;
                                if is_rc { Some(old.as_ptr()?) } else { None }
                            };
                            if let Some(op) = old_rc {
                                self.rc_dec(op)?;
                            }
                            ssa.insert(*dst, LoweredValue::RcPtr(uniq));
                        }
                    }
                    LoweredInst::RcInc { val } => {
                        self.rc_inc(ssa[val].as_ptr()?)?;
                    }
                    LoweredInst::RcDec { val } => {
                        self.rc_dec(ssa[val].as_ptr()?)?;
                    }
                    LoweredInst::Call {
                        dst, callee, args, ..
                    } => {
                        let cf = module
                            .fns
                            .get(callee)
                            .ok_or_else(|| format!("unknown lowered callee `{}`", callee))?;
                        let cargs: Vec<LoweredValue> = args.iter().map(|a| ssa[a]).collect();
                        let res = self.eval_fn(module, cf, &cargs)?;
                        ssa.insert(*dst, res);
                    }
                }
            }

            match &bb.term {
                LoweredTerminator::Jump { target, args } => {
                    incoming_args = args.iter().map(|a| ssa[a]).collect();
                    cur_bb_idx = bb_map[target];
                }
                LoweredTerminator::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    if ssa[cond].as_bool()? {
                        incoming_args = then_args.iter().map(|a| ssa[a]).collect();
                        cur_bb_idx = bb_map[then_bb];
                    } else {
                        incoming_args = else_args.iter().map(|a| ssa[a]).collect();
                        cur_bb_idx = bb_map[else_bb];
                    }
                }
                LoweredTerminator::Return(opt_v) => {
                    for sid in frame_stack_ids {
                        self.stack.remove(&sid);
                    }
                    let rv = match opt_v {
                        Some(v) => ssa[v],
                        None => LoweredValue::Unit,
                    };
                    return Ok(rv);
                }
                LoweredTerminator::Unreachable => {
                    return Err("executed Unreachable terminator in lowered IR".into());
                }
            }
        }
    }
}

fn eval_binop(op: LoweredBinOp, l: LoweredValue, r: LoweredValue) -> Result<LoweredValue, String> {
    Ok(match op {
        LoweredBinOp::AddI64 => LoweredValue::I64(l.as_i64()?.wrapping_add(r.as_i64()?)),
        LoweredBinOp::SubI64 => LoweredValue::I64(l.as_i64()?.wrapping_sub(r.as_i64()?)),
        LoweredBinOp::MulI64 => LoweredValue::I64(l.as_i64()?.wrapping_mul(r.as_i64()?)),
        LoweredBinOp::DivI64 => {
            let rv = r.as_i64()?;
            if rv == 0 {
                return Err("division by zero".into());
            }
            LoweredValue::I64(l.as_i64()?.wrapping_div(rv))
        }
        LoweredBinOp::ModI64 => {
            let rv = r.as_i64()?;
            if rv == 0 {
                return Err("modulo by zero".into());
            }
            LoweredValue::I64(l.as_i64()?.wrapping_rem(rv))
        }
        LoweredBinOp::BitAndI64 => LoweredValue::I64(l.as_i64()? & r.as_i64()?),
        LoweredBinOp::BitOrI64 => LoweredValue::I64(l.as_i64()? | r.as_i64()?),
        LoweredBinOp::BitXorI64 => LoweredValue::I64(l.as_i64()? ^ r.as_i64()?),
        LoweredBinOp::ShlI64 => LoweredValue::I64(l.as_i64()?.wrapping_shl(r.as_i64()? as u32)),
        LoweredBinOp::ShrI64 => LoweredValue::I64(l.as_i64()?.wrapping_shr(r.as_i64()? as u32)),
        LoweredBinOp::EqI64 => LoweredValue::Bool(l.as_i64()? == r.as_i64()?),
        LoweredBinOp::NeI64 => LoweredValue::Bool(l.as_i64()? != r.as_i64()?),
        LoweredBinOp::LtI64 => LoweredValue::Bool(l.as_i64()? < r.as_i64()?),
        LoweredBinOp::LeI64 => LoweredValue::Bool(l.as_i64()? <= r.as_i64()?),
        LoweredBinOp::GtI64 => LoweredValue::Bool(l.as_i64()? > r.as_i64()?),
        LoweredBinOp::GeI64 => LoweredValue::Bool(l.as_i64()? >= r.as_i64()?),
        LoweredBinOp::AddF64 => LoweredValue::F64(l.as_f64()? + r.as_f64()?),
        LoweredBinOp::SubF64 => LoweredValue::F64(l.as_f64()? - r.as_f64()?),
        LoweredBinOp::MulF64 => LoweredValue::F64(l.as_f64()? * r.as_f64()?),
        LoweredBinOp::DivF64 => LoweredValue::F64(l.as_f64()? / r.as_f64()?),
        LoweredBinOp::EqF64 => LoweredValue::Bool(l.as_f64()? == r.as_f64()?),
        LoweredBinOp::NeF64 => LoweredValue::Bool(l.as_f64()? != r.as_f64()?),
        LoweredBinOp::LtF64 => LoweredValue::Bool(l.as_f64()? < r.as_f64()?),
        LoweredBinOp::LeF64 => LoweredValue::Bool(l.as_f64()? <= r.as_f64()?),
        LoweredBinOp::GtF64 => LoweredValue::Bool(l.as_f64()? > r.as_f64()?),
        LoweredBinOp::GeF64 => LoweredValue::Bool(l.as_f64()? >= r.as_f64()?),
        LoweredBinOp::EqBool => LoweredValue::Bool(l.as_bool()? == r.as_bool()?),
        LoweredBinOp::NeBool => LoweredValue::Bool(l.as_bool()? != r.as_bool()?),
        LoweredBinOp::AndBool => LoweredValue::Bool(l.as_bool()? && r.as_bool()?),
        LoweredBinOp::OrBool => LoweredValue::Bool(l.as_bool()? || r.as_bool()?),
    })
}

pub fn eval_lowered_module(
    module: &LoweredModule,
    entry: &str,
    args: &[LoweredValue],
) -> Result<(LoweredValue, LoweredExecStats), String> {
    let f = module
        .fns
        .get(entry)
        .ok_or_else(|| format!("entry function `{}` not found in LoweredModule", entry))?;
    let mut st = ExecState::new();
    let res = st.eval_fn(module, f, args)?;
    if let LoweredValue::RcPtr(p) = res {
        // Release caller-owned returned handle if caller only inspects scalar result; wait —
        // keep return value intact and let caller see live_objects! For scalar return, live_objects MUST be 0!
        let _ = p;
    }
    st.stats.live_objects = st.heap.len();
    Ok((res, st.stats))
}
