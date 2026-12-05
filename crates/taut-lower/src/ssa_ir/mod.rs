//! Unified Backend-Agnostic Typed SSA Lowered-IR (`taut_lower::ssa_ir`).
//!
//! Bridges `taut_mir::MirProgram`, [`crate::LayoutTable`], and [`crate::OwnershipPlan`] into a
//! single typed SSA CFG with:
//! - Canonical ABI tags, field indices, and Perceus `rc_mask` resolved once from [`crate::LayoutTable`]
//! - Explicit Perceus reference-counting instructions (`RcInc`, `RcDec`, `AllocReuseObj`)
//! - Shared backend-agnostic optimization passes (stack promotion for POD records, Last-Use Move
//!   RC elision, FIP drop-reuse pairing, constant folding, and DCE)
//! - Strict static IR well-formedness verification (`verify_lowered_fn` / `verify_lowered_module`)
//! - An independent reference interpreter (`eval_lowered_module`) with tracked Perceus heap stats
//!
//! Consumed identically by thin code emitters in Cranelift JIT (`taut-codegen`) and
//! LLVM AOT (`taut-llvm`), ensuring bit-exact semantics and zero RC leaks across all backends.

pub mod eval;
pub mod lower;

pub use eval::{LoweredExecStats, LoweredValue, eval_lowered_module};
pub use lower::lower_to_ssa_ir;

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoweredVal(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoweredBlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoweredType {
    I64,
    Bool,
    F64,
    /// Heap-allocated Perceus RC object pointer (`*mut TautObj` represented as `i64`).
    RcPtr,
    /// Stack-promoted POD object pointer (`alloca` / `StackSlot` represented as `i64`, zero RC).
    StackPtr,
    Unit,
}

impl LoweredType {
    #[inline]
    pub fn is_rc(self) -> bool {
        matches!(self, LoweredType::RcPtr)
    }

    #[inline]
    pub fn is_ptr(self) -> bool {
        matches!(self, LoweredType::RcPtr | LoweredType::StackPtr)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredBlockParam {
    pub val: LoweredVal,
    pub ty: LoweredType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredSlot {
    pub name: String,
    pub ty: LoweredType,
    pub is_rc: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweredUnaryOp {
    NegI64,
    NegF64,
    NotBool,
    BitNotI64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweredBinOp {
    AddI64,
    SubI64,
    MulI64,
    DivI64,
    ModI64,
    BitAndI64,
    BitOrI64,
    BitXorI64,
    ShlI64,
    ShrI64,
    EqI64,
    NeI64,
    LtI64,
    LeI64,
    GtI64,
    GeI64,
    AddF64,
    SubF64,
    MulF64,
    DivF64,
    EqF64,
    NeF64,
    LtF64,
    LeF64,
    GtF64,
    GeF64,
    EqBool,
    NeBool,
    AndBool,
    OrBool,
}

impl LoweredBinOp {
    pub fn result_type(self) -> LoweredType {
        match self {
            LoweredBinOp::AddI64
            | LoweredBinOp::SubI64
            | LoweredBinOp::MulI64
            | LoweredBinOp::DivI64
            | LoweredBinOp::ModI64
            | LoweredBinOp::BitAndI64
            | LoweredBinOp::BitOrI64
            | LoweredBinOp::BitXorI64
            | LoweredBinOp::ShlI64
            | LoweredBinOp::ShrI64 => LoweredType::I64,
            LoweredBinOp::AddF64
            | LoweredBinOp::SubF64
            | LoweredBinOp::MulF64
            | LoweredBinOp::DivF64 => LoweredType::F64,
            _ => LoweredType::Bool,
        }
    }
}

#[derive(Debug, Clone)]
pub enum LoweredInst {
    ConstI64 {
        dst: LoweredVal,
        val: i64,
    },
    ConstBool {
        dst: LoweredVal,
        val: bool,
    },
    ConstF64 {
        dst: LoweredVal,
        val: f64,
    },
    ConstUnit {
        dst: LoweredVal,
    },
    /// Read local slot (non-consuming).
    LoadSlot {
        dst: LoweredVal,
        slot: usize,
        ty: LoweredType,
    },
    /// Last-Use Move out of an RC slot: reads the handle and zeroes the slot so neither
    /// `RcInc` nor a later slot `RcDec` is needed.
    MoveSlot {
        dst: LoweredVal,
        slot: usize,
        ty: LoweredType,
    },
    /// Overwrite local slot with `val` (caller emits `RcDec` of previous RC value when needed).
    StoreSlot {
        slot: usize,
        val: LoweredVal,
        ty: LoweredType,
    },
    Unary {
        dst: LoweredVal,
        op: LoweredUnaryOp,
        operand: LoweredVal,
        ty: LoweredType,
    },
    Binary {
        dst: LoweredVal,
        op: LoweredBinOp,
        lhs: LoweredVal,
        rhs: LoweredVal,
        ty: LoweredType,
        proved_no_overflow: bool,
    },
    CastInt {
        dst: LoweredVal,
        operand: LoweredVal,
        bits: u8,
        signed: bool,
    },
    /// Allocate a fresh heap (`RcPtr`) or stack-promoted POD (`StackPtr`) object with exact
    /// canonical `tag`, `field_count`, and Perceus `rc_mask` from [`crate::LayoutTable`].
    AllocObj {
        dst: LoweredVal,
        tag: i64,
        field_count: usize,
        rc_mask: i64,
        stack_promoted: bool,
    },
    /// Functional-In-Place Perceus drop-reuse allocation (`taut_rc_drop_reuse`):
    /// consumes owned `reuse_from`; if uniquely owned with sufficient capacity, drops old RC
    /// children and reuses the allocation in-place with zero `malloc`/`free`.
    AllocReuseObj {
        dst: LoweredVal,
        reuse_from: LoweredVal,
        tag: i64,
        field_count: usize,
        rc_mask: i64,
    },
    /// Initialize field `field_idx` of a freshly allocated object (transfers ownership of `val`).
    InitObjField {
        obj: LoweredVal,
        field_idx: usize,
        val: LoweredVal,
        stack_promoted: bool,
    },
    /// Load field `field_idx` from a heap or stack-promoted object.
    LoadObjField {
        dst: LoweredVal,
        obj: LoweredVal,
        field_idx: usize,
        ty: LoweredType,
        stack_promoted: bool,
    },
    /// Load runtime tag of a heap or stack-promoted object (used for enum `match` dispatch).
    LoadObjTag {
        dst: LoweredVal,
        obj: LoweredVal,
        stack_promoted: bool,
    },
    /// Value-semantic COW field update (`taut_rc_ensure_unique` + `taut_rc_set_field`):
    /// consumes owned `obj` and owned `val`, producing owned `dst`.
    StoreObjFieldCow {
        dst: LoweredVal,
        obj: LoweredVal,
        field_idx: usize,
        val: LoweredVal,
        field_count: usize,
        tag: i64,
        rc_mask: i64,
        stack_promoted: bool,
    },
    /// Explicit Perceus RC retain (`taut_rc_inc`).
    RcInc {
        val: LoweredVal,
    },
    /// Explicit Perceus RC release (`taut_rc_dec`).
    RcDec {
        val: LoweredVal,
    },
    /// Direct call to another lowered function in the same [`LoweredModule`].
    Call {
        dst: LoweredVal,
        callee: String,
        args: Vec<LoweredVal>,
        ret_ty: LoweredType,
    },
}

impl LoweredInst {
    pub fn defined_val(&self) -> Option<(LoweredVal, LoweredType)> {
        match self {
            LoweredInst::ConstI64 { dst, .. } => Some((*dst, LoweredType::I64)),
            LoweredInst::ConstBool { dst, .. } => Some((*dst, LoweredType::Bool)),
            LoweredInst::ConstF64 { dst, .. } => Some((*dst, LoweredType::F64)),
            LoweredInst::ConstUnit { dst } => Some((*dst, LoweredType::Unit)),
            LoweredInst::LoadSlot { dst, ty, .. } | LoweredInst::MoveSlot { dst, ty, .. } => {
                Some((*dst, *ty))
            }
            LoweredInst::Unary { dst, ty, .. } | LoweredInst::Binary { dst, ty, .. } => {
                Some((*dst, *ty))
            }
            LoweredInst::CastInt { dst, .. } => Some((*dst, LoweredType::I64)),
            LoweredInst::AllocObj {
                dst,
                stack_promoted,
                ..
            } => Some((
                *dst,
                if *stack_promoted {
                    LoweredType::StackPtr
                } else {
                    LoweredType::RcPtr
                },
            )),
            LoweredInst::AllocReuseObj { dst, .. } => Some((*dst, LoweredType::RcPtr)),
            LoweredInst::LoadObjField { dst, ty, .. } => Some((*dst, *ty)),
            LoweredInst::LoadObjTag { dst, .. } => Some((*dst, LoweredType::I64)),
            LoweredInst::StoreObjFieldCow {
                dst,
                stack_promoted,
                ..
            } => Some((
                *dst,
                if *stack_promoted {
                    LoweredType::StackPtr
                } else {
                    LoweredType::RcPtr
                },
            )),
            LoweredInst::Call { dst, ret_ty, .. } => Some((*dst, *ret_ty)),
            LoweredInst::StoreSlot { .. }
            | LoweredInst::InitObjField { .. }
            | LoweredInst::RcInc { .. }
            | LoweredInst::RcDec { .. } => None,
        }
    }

    pub fn used_vals(&self) -> Vec<LoweredVal> {
        match self {
            LoweredInst::ConstI64 { .. }
            | LoweredInst::ConstBool { .. }
            | LoweredInst::ConstF64 { .. }
            | LoweredInst::ConstUnit { .. }
            | LoweredInst::LoadSlot { .. }
            | LoweredInst::MoveSlot { .. }
            | LoweredInst::AllocObj { .. } => Vec::new(),
            LoweredInst::StoreSlot { val, .. }
            | LoweredInst::Unary { operand: val, .. }
            | LoweredInst::CastInt { operand: val, .. }
            | LoweredInst::AllocReuseObj {
                reuse_from: val, ..
            }
            | LoweredInst::LoadObjField { obj: val, .. }
            | LoweredInst::LoadObjTag { obj: val, .. }
            | LoweredInst::RcInc { val }
            | LoweredInst::RcDec { val } => vec![*val],
            LoweredInst::Binary { lhs, rhs, .. } => vec![*lhs, *rhs],
            LoweredInst::InitObjField { obj, val, .. }
            | LoweredInst::StoreObjFieldCow { obj, val, .. } => vec![*obj, *val],
            LoweredInst::Call { args, .. } => args.clone(),
        }
    }

    pub fn is_pure(&self) -> bool {
        matches!(
            self,
            LoweredInst::ConstI64 { .. }
                | LoweredInst::ConstBool { .. }
                | LoweredInst::ConstF64 { .. }
                | LoweredInst::ConstUnit { .. }
                | LoweredInst::Unary { .. }
                | LoweredInst::CastInt { .. }
                | LoweredInst::LoadObjTag { .. }
        ) || matches!(
            self,
            LoweredInst::Binary { op, .. }
                if !matches!(op, LoweredBinOp::DivI64 | LoweredBinOp::ModI64)
        )
    }
}

#[derive(Debug, Clone)]
pub enum LoweredTerminator {
    Jump {
        target: LoweredBlockId,
        args: Vec<LoweredVal>,
    },
    Branch {
        cond: LoweredVal,
        then_bb: LoweredBlockId,
        then_args: Vec<LoweredVal>,
        else_bb: LoweredBlockId,
        else_args: Vec<LoweredVal>,
    },
    Return(Option<LoweredVal>),
    Unreachable,
}

#[derive(Debug, Clone)]
pub struct LoweredBlock {
    pub id: LoweredBlockId,
    pub label: String,
    pub params: Vec<LoweredBlockParam>,
    pub insts: Vec<LoweredInst>,
    pub term: LoweredTerminator,
}

#[derive(Debug, Clone, Default)]
pub struct LoweredOptStats {
    pub rc_elided_moves: usize,
    pub fip_reuses: usize,
    pub stack_promoted_allocs: usize,
    pub folded_constants: usize,
    pub dce_removed: usize,
}

#[derive(Debug, Clone)]
pub struct LoweredFn {
    pub name: String,
    pub params: Vec<(String, LoweredType)>,
    pub ret_ty: LoweredType,
    pub slots: Vec<LoweredSlot>,
    pub blocks: Vec<LoweredBlock>,
    pub stats: LoweredOptStats,
}

#[derive(Debug, Clone, Default)]
pub struct LoweredModule {
    pub fns: BTreeMap<String, LoweredFn>,
    pub skipped_reasons: BTreeMap<String, String>,
}

/// Static SSA & ABI well-formedness verifier for [`LoweredFn`].
pub fn verify_lowered_fn(f: &LoweredFn) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    if f.blocks.is_empty() {
        errs.push(format!("lowered fn `{}` has no basic blocks", f.name));
        return Err(errs);
    }
    let mut bb_index: BTreeMap<LoweredBlockId, usize> = BTreeMap::new();
    for (idx, bb) in f.blocks.iter().enumerate() {
        if bb_index.insert(bb.id, idx).is_some() {
            errs.push(format!("fn `{}` duplicate block id {:?}", f.name, bb.id));
        }
    }
    // Collect all SSA value definitions and verify uniqueness.
    let mut def_types: BTreeMap<LoweredVal, LoweredType> = BTreeMap::new();
    for bb in &f.blocks {
        for p in &bb.params {
            if def_types.insert(p.val, p.ty).is_some() {
                errs.push(format!("fn `{}` duplicate SSA def {:?}", f.name, p.val));
            }
        }
        for inst in &bb.insts {
            if let Some((v, ty)) = inst.defined_val() {
                if def_types.insert(v, ty).is_some() {
                    errs.push(format!("fn `{}` duplicate SSA def {:?}", f.name, v));
                }
            }
        }
    }
    // Check instructions, slot indices, and terminator edge signatures.
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                LoweredInst::LoadSlot { slot, .. }
                | LoweredInst::MoveSlot { slot, .. }
                | LoweredInst::StoreSlot { slot, .. } => {
                    if *slot >= f.slots.len() {
                        errs.push(format!(
                            "fn `{}` block `{}` out-of-bounds slot {}",
                            f.name, bb.label, slot
                        ));
                    }
                }
                LoweredInst::RcInc { val } | LoweredInst::RcDec { val } => {
                    if let Some(ty) = def_types.get(val) {
                        if !ty.is_rc() {
                            errs.push(format!(
                                "fn `{}` block `{}` RC op on non-RcPtr {:?} ({:?})",
                                f.name, bb.label, val, ty
                            ));
                        }
                    }
                }
                _ => {}
            }
            for u in inst.used_vals() {
                if !def_types.contains_key(&u) {
                    errs.push(format!(
                        "fn `{}` block `{}` uses undefined SSA value {:?}",
                        f.name, bb.label, u
                    ));
                }
            }
        }
        let check_edge = |target: LoweredBlockId, args: &[LoweredVal], errs: &mut Vec<String>| {
            let Some(&tidx) = bb_index.get(&target) else {
                errs.push(format!(
                    "fn `{}` block `{}` jumps to missing block {:?}",
                    f.name, bb.label, target
                ));
                return;
            };
            let tbb = &f.blocks[tidx];
            if tbb.params.len() != args.len() {
                errs.push(format!(
                    "fn `{}` edge `{}` -> `{}` arity mismatch: expected {}, got {}",
                    f.name,
                    bb.label,
                    tbb.label,
                    tbb.params.len(),
                    args.len()
                ));
                return;
            }
            for (a, p) in args.iter().zip(tbb.params.iter()) {
                match def_types.get(a) {
                    None => errs.push(format!(
                        "fn `{}` edge `{}` -> `{}` uses undefined arg {:?}",
                        f.name, bb.label, tbb.label, a
                    )),
                    Some(at) if *at != p.ty => errs.push(format!(
                        "fn `{}` edge `{}` -> `{}` arg type mismatch: got {:?}, expected {:?}",
                        f.name, bb.label, tbb.label, at, p.ty
                    )),
                    _ => {}
                }
            }
        };
        match &bb.term {
            LoweredTerminator::Jump { target, args } => check_edge(*target, args, &mut errs),
            LoweredTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if !def_types.contains_key(cond) {
                    errs.push(format!(
                        "fn `{}` block `{}` branch uses undefined cond {:?}",
                        f.name, bb.label, cond
                    ));
                }
                check_edge(*then_bb, then_args, &mut errs);
                check_edge(*else_bb, else_args, &mut errs);
            }
            LoweredTerminator::Return(Some(v)) => {
                if !def_types.contains_key(v) {
                    errs.push(format!(
                        "fn `{}` block `{}` returns undefined value {:?}",
                        f.name, bb.label, v
                    ));
                }
            }
            LoweredTerminator::Return(None) | LoweredTerminator::Unreachable => {}
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

pub fn verify_lowered_module(module: &LoweredModule) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    let mut seen = BTreeSet::new();
    for (name, f) in &module.fns {
        seen.insert(name.clone());
        if let Err(fe) = verify_lowered_fn(f) {
            errs.extend(fe);
        }
    }
    for f in module.fns.values() {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let LoweredInst::Call { callee, args, .. } = inst {
                    match module.fns.get(callee) {
                        None => errs.push(format!(
                            "fn `{}` calls unknown lowered callee `{}`",
                            f.name, callee
                        )),
                        Some(cf) if cf.params.len() != args.len() => errs.push(format!(
                            "fn `{}` calls `{}` with {} args, expected {}",
                            f.name,
                            callee,
                            args.len(),
                            cf.params.len()
                        )),
                        _ => {}
                    }
                }
            }
        }
    }
    let _ = seen;
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}
