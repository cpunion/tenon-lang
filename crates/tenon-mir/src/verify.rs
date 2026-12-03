//! Static MIR IR Verifier (`verify_mir_program` / `verify_mir_fn`).
//!
//! Enforces MLIR-style block-argument SSA invariants:
//! 1. Every `MirVal` has a unique definition site (either a block parameter or an instruction `dst`).
//! 2. Every outgoing CFG edge (`Jump` / `Branch`) targets a valid block and passes the exact
//!    number and compatible `MirType` of arguments required by that block's `params`.
//! 3. Every `MirVal` use in an instruction or terminator is strictly dominated by its definition
//!    (e.g. a value defined only inside `if_then` CANNOT be used after `if_merge` without passing
//!    through a block parameter).
//! 4. Every `Branch.cond` has type `Bool` (or `Any`), and reachable blocks end in a valid terminator.

use crate::{BasicBlock, BlockId, MirFunction, MirInst, MirProgram, MirTerminator, MirType, MirVal};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirVerifyError {
    pub fn_name: String,
    pub block: BlockId,
    pub message: String,
}

impl std::fmt::Display for MirVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MIR error in `{}` bb{}: {}", self.fn_name, self.block.0, self.message)
    }
}

pub fn verify_mir_program(prog: &MirProgram) -> Result<(), Vec<MirVerifyError>> {
    let mut all_errors = Vec::new();
    for f in &prog.functions {
        if let Err(errs) = verify_mir_fn(f) {
            all_errors.extend(errs);
        }
    }
    if all_errors.is_empty() {
        Ok(())
    } else {
        Err(all_errors)
    }
}

pub fn verify_mir_fn(f: &MirFunction) -> Result<(), Vec<MirVerifyError>> {
    let mut errs = Vec::new();
    let n = f.blocks.len();
    if n == 0 {
        errs.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: BlockId(0),
            message: "function has no basic blocks".into(),
        });
        return Err(errs);
    }

    for (bi, bb) in f.blocks.iter().enumerate() {
        if bb.id.0 as usize != bi {
            errs.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: bb.id,
                message: format!("block id bb{} does not match index {}", bb.id.0, bi),
            });
        }
    }
    if !f.blocks[0].params.is_empty() {
        errs.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: BlockId(0),
            message: "entry block bb0 must not declare block parameters".into(),
        });
    }

    // 1. Discover reachable blocks & predecessor lists from bb0.
    let mut reachable = vec![false; n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut queue = VecDeque::new();
    reachable[0] = true;
    queue.push_back(0usize);
    while let Some(bi) = queue.pop_front() {
        let bb = &f.blocks[bi];
        for (target, _) in terminator_edges(&bb.term) {
            let ti = target.0 as usize;
            if ti >= n {
                errs.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: bb.id,
                    message: format!("terminator references out-of-range block bb{}", target.0),
                });
                continue;
            }
            if !preds[ti].contains(&bi) {
                preds[ti].push(bi);
            }
            if !reachable[ti] {
                reachable[ti] = true;
                queue.push_back(ti);
            }
        }
    }

    // 2. Compute exact dominator sets over reachable blocks via iterative fixed point.
    let all_reach: BTreeSet<usize> = (0..n).filter(|&i| reachable[i]).collect();
    let mut dom: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    dom[0].insert(0);
    for &i in &all_reach {
        if i != 0 {
            dom[i] = all_reach.clone();
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in &all_reach {
            if bi == 0 {
                continue;
            }
            let rpreds: Vec<usize> = preds[bi].iter().copied().filter(|&p| reachable[p]).collect();
            if rpreds.is_empty() {
                continue;
            }
            let mut new_dom = dom[rpreds[0]].clone();
            for &p in &rpreds[1..] {
                new_dom = new_dom.intersection(&dom[p]).copied().collect();
            }
            new_dom.insert(bi);
            if new_dom != dom[bi] {
                dom[bi] = new_dom;
                changed = true;
            }
        }
    }

    // 3. Collect unique SSA definitions `(block_idx, pos, MirType)` across reachable blocks.
    //    Block parameters have `pos = 0`; instruction `ii` has `pos = ii + 1`.
    let mut defs: BTreeMap<MirVal, (usize, usize, MirType)> = BTreeMap::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for bp in &bb.params {
            if defs.insert(bp.val, (bi, 0, bp.ty)).is_some() {
                errs.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: bb.id,
                    message: format!("duplicate SSA definition of block param %{}", bp.val.0),
                });
            }
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some((dst, ty)) = inst_def(inst) {
                if defs.insert(dst, (bi, ii + 1, ty)).is_some() {
                    errs.push(MirVerifyError {
                        fn_name: f.name.clone(),
                        block: bb.id,
                        message: format!("duplicate SSA definition of %{}", dst.0),
                    });
                }
            }
        }
    }

    // Helper: check that `val` is defined and strictly dominates `(use_bb, use_pos)`.
    let check_dom = |errs: &mut Vec<MirVerifyError>,
                     use_bb: usize,
                     use_pos: usize,
                     val: MirVal,
                     ctx: &str|
     -> Option<MirType> {
        let Some(&(def_bb, def_pos, def_ty)) = defs.get(&val) else {
            errs.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: BlockId(use_bb as u32),
                message: format!("use of undefined SSA value %{} in {}", val.0, ctx),
            });
            return None;
        };
        let dominated = if def_bb == use_bb {
            def_pos < use_pos
        } else {
            dom[use_bb].contains(&def_bb)
        };
        if !dominated {
            errs.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: BlockId(use_bb as u32),
                message: format!(
                    "SSA value %{} defined in bb{} does not dominate use in bb{} ({})",
                    val.0, def_bb, use_bb, ctx
                ),
            });
        }
        Some(def_ty)
    };

    // 4. Verify instruction uses, terminator uses, condition types, and edge argument arity/types.
    for (bi, bb) in f.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            let use_pos = ii + 1;
            for u in inst_uses(inst) {
                let _ = check_dom(&mut errs, bi, use_pos, u, "instruction");
            }
        }
        let term_pos = bb.insts.len() + 1;
        match &bb.term {
            MirTerminator::Jump { target, args } => {
                check_edge(
                    &mut errs,
                    f,
                    bb,
                    bi,
                    term_pos,
                    *target,
                    args,
                    &defs,
                    &dom,
                );
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if let Some(cty) = check_dom(&mut errs, bi, term_pos, *cond, "branch condition") {
                    if !cty.compatible_with(MirType::Bool) {
                        errs.push(MirVerifyError {
                            fn_name: f.name.clone(),
                            block: bb.id,
                            message: format!(
                                "branch condition %{} has type {:?}, expected Bool",
                                cond.0, cty
                            ),
                        });
                    }
                }
                check_edge(
                    &mut errs,
                    f,
                    bb,
                    bi,
                    term_pos,
                    *then_bb,
                    then_args,
                    &defs,
                    &dom,
                );
                check_edge(
                    &mut errs,
                    f,
                    bb,
                    bi,
                    term_pos,
                    *else_bb,
                    else_args,
                    &defs,
                    &dom,
                );
            }
            MirTerminator::Return(Some(v)) => {
                if let Some(rty) = check_dom(&mut errs, bi, term_pos, *v, "return") {
                    if !rty.compatible_with(f.ret_mir_ty) {
                        errs.push(MirVerifyError {
                            fn_name: f.name.clone(),
                            block: bb.id,
                            message: format!(
                                "return value %{} has type {:?}, expected {:?}",
                                v.0, rty, f.ret_mir_ty
                            ),
                        });
                    }
                }
            }
            MirTerminator::Return(None) => {}
            MirTerminator::Unreachable => {
                // Reachable block with explicit `Unreachable` is only valid if all paths terminated
                // before reaching it — if reachable from entry, flag it so malformed CFGs cannot slip by!
                errs.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: bb.id,
                    message: format!(
                        "reachable block bb{} ({}) ends with `unreachable` terminator",
                        bb.id.0, bb.label
                    ),
                });
            }
        }
    }

    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

#[allow(clippy::too_many_arguments)]
fn check_edge(
    errs: &mut Vec<MirVerifyError>,
    f: &MirFunction,
    src_bb: &BasicBlock,
    src_bi: usize,
    term_pos: usize,
    target: BlockId,
    args: &[MirVal],
    defs: &BTreeMap<MirVal, (usize, usize, MirType)>,
    dom: &[BTreeSet<usize>],
) {
    let ti = target.0 as usize;
    if ti >= f.blocks.len() {
        return;
    }
    let dst_bb = &f.blocks[ti];
    if args.len() != dst_bb.params.len() {
        errs.push(MirVerifyError {
            fn_name: f.name.clone(),
            block: src_bb.id,
            message: format!(
                "edge bb{} -> bb{} passes {} argument(s), but bb{} declares {} block parameter(s)",
                src_bb.id.0,
                target.0,
                args.len(),
                target.0,
                dst_bb.params.len()
            ),
        });
    }
    for (idx, &arg) in args.iter().enumerate() {
        let Some(&(def_bb, def_pos, arg_ty)) = defs.get(&arg) else {
            errs.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: src_bb.id,
                message: format!(
                    "edge bb{} -> bb{} arg #{} references undefined value %{}",
                    src_bb.id.0, target.0, idx, arg.0
                ),
            });
            continue;
        };
        let dominated = if def_bb == src_bi {
            def_pos < term_pos
        } else {
            dom[src_bi].contains(&def_bb)
        };
        if !dominated {
            errs.push(MirVerifyError {
                fn_name: f.name.clone(),
                block: src_bb.id,
                message: format!(
                    "edge bb{} -> bb{} arg %{} defined in bb{} does not dominate bb{}",
                    src_bb.id.0, target.0, arg.0, def_bb, src_bi
                ),
            });
        }
        if let Some(param) = dst_bb.params.get(idx) {
            if !arg_ty.compatible_with(param.ty) {
                errs.push(MirVerifyError {
                    fn_name: f.name.clone(),
                    block: src_bb.id,
                    message: format!(
                        "edge bb{} -> bb{} arg #{} (%{} : {:?}) mismatches block param %{} : {:?}",
                        src_bb.id.0, target.0, idx, arg.0, arg_ty, param.val.0, param.ty
                    ),
                });
            }
        }
    }
}

pub fn terminator_edges(term: &MirTerminator) -> Vec<(BlockId, &[MirVal])> {
    match term {
        MirTerminator::Jump { target, args } => vec![(*target, args.as_slice())],
        MirTerminator::Branch {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } => vec![(*then_bb, then_args.as_slice()), (*else_bb, else_args.as_slice())],
        MirTerminator::Return(_) | MirTerminator::Unreachable => Vec::new(),
    }
}

pub fn inst_def(inst: &MirInst) -> Option<(MirVal, MirType)> {
    match inst {
        MirInst::ConstInt { dst, .. } => Some((*dst, MirType::Int)),
        MirInst::ConstFloat { dst, .. } => Some((*dst, MirType::Float)),
        MirInst::ConstBool { dst, .. } => Some((*dst, MirType::Bool)),
        MirInst::ConstText { dst, .. } => Some((*dst, MirType::Text)),
        MirInst::ConstUnit { dst } => Some((*dst, MirType::Unit)),
        MirInst::LoadLocal { dst, ty, .. } => Some((*dst, *ty)),
        MirInst::UnaryOp { dst, ty, .. } => Some((*dst, *ty)),
        MirInst::BinOp { dst, ty, .. } => Some((*dst, *ty)),
        MirInst::LoadIndex { dst, .. } => Some((*dst, MirType::Any)),
        MirInst::CastInt { dst, .. } => Some((*dst, MirType::Int)),
        MirInst::AllocRecord { dst, .. }
        | MirInst::AllocEnum { dst, .. }
        | MirInst::AllocTuple { dst, .. }
        | MirInst::AllocList { dst, .. } => Some((*dst, MirType::Any)),
        MirInst::EnumTagEq { dst, .. } => Some((*dst, MirType::Bool)),
        MirInst::EnumFieldLoad { dst, ty, .. } | MirInst::TupleLoad { dst, ty, .. } => {
            Some((*dst, *ty))
        }
        MirInst::FieldLoad { dst, ty, .. } => Some((*dst, *ty)),
        MirInst::FieldStore { dst, .. } => Some((*dst, MirType::Any)),
        MirInst::Call { dst, ty, .. } | MirInst::MethodCall { dst, ty, .. } => Some((*dst, *ty)),
        MirInst::Unsupported { dst, .. } => Some((*dst, MirType::Any)),
        MirInst::StoreLocal { .. } | MirInst::StoreIndex { .. } | MirInst::RcMove { .. } => None,
    }
}

pub fn inst_uses(inst: &MirInst) -> Vec<MirVal> {
    match inst {
        MirInst::StoreLocal { val, .. } => vec![*val],
        MirInst::UnaryOp { operand, .. } => vec![*operand],
        MirInst::BinOp { lhs, rhs, .. } => vec![*lhs, *rhs],
        MirInst::LoadIndex { target, index, .. } => vec![*target, *index],
        MirInst::StoreIndex { index, val, .. } => vec![*index, *val],
        MirInst::CastInt { operand, .. } => vec![*operand],
        MirInst::AllocRecord { fields, .. } => fields.iter().map(|(_, v)| *v).collect(),
        MirInst::AllocEnum { fields, .. } => fields.clone(),
        MirInst::EnumTagEq { target, .. }
        | MirInst::EnumFieldLoad { target, .. }
        | MirInst::TupleLoad { target, .. } => vec![*target],
        MirInst::AllocTuple { elems, .. } | MirInst::AllocList { elems, .. } => elems.clone(),
        MirInst::FieldLoad { target, .. } => vec![*target],
        MirInst::FieldStore { target, val, .. } => vec![*target, *val],
        MirInst::Call { args, .. } => args.clone(),
        MirInst::MethodCall { receiver, args, .. } => {
            let mut v = Vec::with_capacity(args.len() + 1);
            v.push(*receiver);
            v.extend(args.iter().copied());
            v
        }
        MirInst::ConstInt { .. }
        | MirInst::ConstFloat { .. }
        | MirInst::ConstBool { .. }
        | MirInst::ConstText { .. }
        | MirInst::ConstUnit { .. }
        | MirInst::LoadLocal { .. }
        | MirInst::RcMove { .. }
        | MirInst::Unsupported { .. } => Vec::new(),
    }
}
