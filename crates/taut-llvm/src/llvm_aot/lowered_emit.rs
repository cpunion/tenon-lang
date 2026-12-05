//! Thin LLVM 22 IR emitter consuming the unified [`taut_lower::ssa_ir::LoweredModule`].
//!
//! Performs ZERO AST traversal and ZERO layout/ownership recomputation: consumes the exact
//! same [`LoweredModule`] as Cranelift JIT (`taut-codegen::jit::lowered_emit`) and links
//! against the shared C11 Perceus core (`taut_perceus_core.c`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::process::Command;
use std::sync::atomic::Ordering;
use taut_lower::ssa_ir::{
    LoweredBinOp, LoweredBlockId, LoweredFn, LoweredInst, LoweredModule, LoweredTerminator,
    LoweredType, LoweredUnaryOp, LoweredVal, verify_lowered_module,
};

use super::AOT_TMP_SEQ;
use crate::llvm_aot_rt::taut_aot_runtime_c;

fn llvm_ty(ty: LoweredType) -> &'static str {
    match ty {
        LoweredType::F64 => "double",
        _ => "i64",
    }
}

fn vname(v: LoweredVal) -> String {
    format!("%v{}", v.0)
}

fn bname(id: LoweredBlockId) -> String {
    format!("bb{}", id.0)
}

fn sanitize_sym(name: &str) -> String {
    format!("taut_ssa_{}", name.replace('.', "__"))
}

/// Emits a complete, self-contained LLVM IR module for a verified [`LoweredModule`], plus a
/// thin `taut_lowered_entry` wrapper calling `entry` and printing `<ret> <live_objects>` for AOT tests.
pub fn emit_llvm_ir_from_lowered(module: &LoweredModule, entry: &str) -> Result<String, String> {
    if let Err(errs) = verify_lowered_module(module) {
        return Err(format!("invalid LoweredModule: {}", errs.join("; ")));
    }
    let entry_fn = module
        .fns
        .get(entry)
        .ok_or_else(|| format!("entry `{}` not in LoweredModule", entry))?;

    let mut ir = String::with_capacity(8192);
    ir.push_str("; Taut Unified Typed SSA Lowered-IR -> LLVM 22 IR\n");
    ir.push_str("declare i64 @taut_rc_alloc(i64, i64)\n");
    ir.push_str("declare void @taut_rc_set_rc_mask(i64, i64)\n");
    ir.push_str("declare i64 @taut_rc_inc(i64)\n");
    ir.push_str("declare void @taut_rc_dec(i64)\n");
    ir.push_str("declare i64 @taut_rc_ensure_unique(i64)\n");
    ir.push_str("declare i64 @taut_rc_drop_reuse(i64, i64, i64, i64)\n");
    ir.push_str("declare i64 @taut_rc_get_field(i64, i64)\n");
    ir.push_str("declare void @taut_rc_set_field(i64, i64, i64)\n");
    ir.push_str("declare void @taut_rc_set_field_raw(i64, i64, i64)\n");
    ir.push_str("declare i64 @taut_rc_get_tag(i64)\n\n");

    for lf in module.fns.values() {
        emit_fn_llvm(&mut ir, lf, module)?;
        ir.push('\n');
    }

    // Export C-callable entry wrapper returning `i64` (bitcast for F64).
    let mut params_str = Vec::new();
    let mut args_str = Vec::new();
    for (i, (_, pty)) in entry_fn.params.iter().enumerate() {
        params_str.push(format!("i64 %a{}", i));
        if *pty == LoweredType::F64 {
            args_str.push(format!("double %fa{}", i));
        } else {
            args_str.push(format!("i64 %a{}", i));
        }
    }
    let _ = writeln!(
        ir,
        "define i64 @taut_lowered_run({}) {{",
        params_str.join(", ")
    );
    ir.push_str("entry:\n");
    for (i, (_, pty)) in entry_fn.params.iter().enumerate() {
        if *pty == LoweredType::F64 {
            let _ = writeln!(ir, "  %fa{} = bitcast i64 %a{} to double", i, i);
        }
    }
    let rty = llvm_ty(entry_fn.ret_ty);
    let _ = writeln!(
        ir,
        "  %res = call {} @{}({})",
        rty,
        sanitize_sym(entry),
        args_str.join(", ")
    );
    if entry_fn.ret_ty == LoweredType::F64 {
        ir.push_str("  %bits = bitcast double %res to i64\n");
        ir.push_str("  ret i64 %bits\n");
    } else {
        ir.push_str("  ret i64 %res\n");
    }
    ir.push_str("}\n");
    Ok(ir)
}

fn emit_fn_llvm(ir: &mut String, lf: &LoweredFn, module: &LoweredModule) -> Result<(), String> {
    let mut param_sig = Vec::new();
    let mut val_tys: BTreeMap<LoweredVal, LoweredType> = BTreeMap::new();
    for bb in &lf.blocks {
        for p in &bb.params {
            val_tys.insert(p.val, p.ty);
        }
        for inst in &bb.insts {
            if let Some((dv, dt)) = inst.defined_val() {
                val_tys.insert(dv, dt);
            }
        }
    }

    let entry_bb = &lf.blocks[0];
    for bp in &entry_bb.params {
        param_sig.push(format!("{} {}", llvm_ty(bp.ty), vname(bp.val)));
    }
    let _ = writeln!(
        ir,
        "define {} @{}({}) {{",
        llvm_ty(lf.ret_ty),
        sanitize_sym(&lf.name),
        param_sig.join(", ")
    );

    // Pre-compute incoming PHI edges for every non-entry block.
    let mut incoming: BTreeMap<LoweredBlockId, Vec<(String, Vec<LoweredVal>)>> = BTreeMap::new();
    for bb in &lf.blocks {
        let pred_lbl = bname(bb.id);
        match &bb.term {
            LoweredTerminator::Jump { target, args } => {
                incoming
                    .entry(*target)
                    .or_default()
                    .push((pred_lbl, args.clone()));
            }
            LoweredTerminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                incoming
                    .entry(*then_bb)
                    .or_default()
                    .push((pred_lbl.clone(), then_args.clone()));
                if else_bb != then_bb {
                    incoming
                        .entry(*else_bb)
                        .or_default()
                        .push((pred_lbl, else_args.clone()));
                }
            }
            _ => {}
        }
    }

    let mut tmp_seq: u32 = 0;
    let mut fresh = || {
        let id = tmp_seq;
        tmp_seq += 1;
        format!("%t{}", id)
    };

    for (bb_idx, bb) in lf.blocks.iter().enumerate() {
        let _ = writeln!(ir, "{}:", bname(bb.id));
        if bb_idx == 0 {
            for (sidx, slot) in lf.slots.iter().enumerate() {
                let sty = llvm_ty(slot.ty);
                let _ = writeln!(ir, "  %slot{} = alloca {}, align 8", sidx, sty);
                if slot.ty == LoweredType::F64 {
                    let _ = writeln!(ir, "  store double 0.0, ptr %slot{}, align 8", sidx);
                } else {
                    let _ = writeln!(ir, "  store i64 0, ptr %slot{}, align 8", sidx);
                }
            }
        } else if !bb.params.is_empty() {
            let preds = incoming.get(&bb.id).cloned().unwrap_or_default();
            for (pidx, bp) in bb.params.iter().enumerate() {
                let entries: Vec<String> = preds
                    .iter()
                    .map(|(plbl, pargs)| format!("[ {}, %{} ]", vname(pargs[pidx]), plbl))
                    .collect();
                let _ = writeln!(
                    ir,
                    "  {} = phi {} {}",
                    vname(bp.val),
                    llvm_ty(bp.ty),
                    entries.join(", ")
                );
            }
        }

        for inst in &bb.insts {
            match inst {
                LoweredInst::ConstI64 { dst, val } => {
                    let _ = writeln!(ir, "  {} = add i64 0, {}", vname(*dst), val);
                }
                LoweredInst::ConstBool { dst, val } => {
                    let _ = writeln!(
                        ir,
                        "  {} = add i64 0, {}",
                        vname(*dst),
                        if *val { 1 } else { 0 }
                    );
                }
                LoweredInst::ConstF64 { dst, val } => {
                    let _ = writeln!(
                        ir,
                        "  {} = bitcast i64 {} to double",
                        vname(*dst),
                        val.to_bits() as i64
                    );
                }
                LoweredInst::ConstUnit { dst } => {
                    let _ = writeln!(ir, "  {} = add i64 0, 0", vname(*dst));
                }
                LoweredInst::LoadSlot { dst, slot, ty } => {
                    let _ = writeln!(
                        ir,
                        "  {} = load {}, ptr %slot{}, align 8",
                        vname(*dst),
                        llvm_ty(*ty),
                        slot
                    );
                }
                LoweredInst::MoveSlot { dst, slot, ty } => {
                    let _ = writeln!(
                        ir,
                        "  {} = load {}, ptr %slot{}, align 8",
                        vname(*dst),
                        llvm_ty(*ty),
                        slot
                    );
                    let _ = writeln!(ir, "  store i64 0, ptr %slot{}, align 8", slot);
                }
                LoweredInst::StoreSlot { slot, val, ty } => {
                    let _ = writeln!(
                        ir,
                        "  store {} {}, ptr %slot{}, align 8",
                        llvm_ty(*ty),
                        vname(*val),
                        slot
                    );
                }
                LoweredInst::Unary {
                    dst, op, operand, ..
                } => match op {
                    LoweredUnaryOp::NegI64 => {
                        let _ = writeln!(ir, "  {} = sub i64 0, {}", vname(*dst), vname(*operand));
                    }
                    LoweredUnaryOp::NegF64 => {
                        let _ = writeln!(ir, "  {} = fneg double {}", vname(*dst), vname(*operand));
                    }
                    LoweredUnaryOp::NotBool => {
                        let c = fresh();
                        let _ = writeln!(ir, "  {} = icmp eq i64 {}, 0", c, vname(*operand));
                        let _ = writeln!(ir, "  {} = zext i1 {} to i64", vname(*dst), c);
                    }
                    LoweredUnaryOp::BitNotI64 => {
                        let _ = writeln!(ir, "  {} = xor i64 {}, -1", vname(*dst), vname(*operand));
                    }
                },
                LoweredInst::Binary {
                    dst, op, lhs, rhs, ..
                } => {
                    let l = vname(*lhs);
                    let r = vname(*rhs);
                    let d = vname(*dst);
                    match op {
                        LoweredBinOp::AddI64 => {
                            let _ = writeln!(ir, "  {} = add i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::SubI64 => {
                            let _ = writeln!(ir, "  {} = sub i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::MulI64 => {
                            let _ = writeln!(ir, "  {} = mul i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::DivI64 => {
                            let _ = writeln!(ir, "  {} = sdiv i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::ModI64 => {
                            let _ = writeln!(ir, "  {} = srem i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::BitAndI64 | LoweredBinOp::AndBool => {
                            let _ = writeln!(ir, "  {} = and i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::BitOrI64 | LoweredBinOp::OrBool => {
                            let _ = writeln!(ir, "  {} = or i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::BitXorI64 => {
                            let _ = writeln!(ir, "  {} = xor i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::ShlI64 => {
                            let _ = writeln!(ir, "  {} = shl i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::ShrI64 => {
                            let _ = writeln!(ir, "  {} = ashr i64 {}, {}", d, l, r);
                        }
                        LoweredBinOp::EqI64 | LoweredBinOp::EqBool => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = icmp eq i64 {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::NeI64 | LoweredBinOp::NeBool => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = icmp ne i64 {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::LtI64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = icmp slt i64 {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::LeI64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = icmp sle i64 {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::GtI64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = icmp sgt i64 {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::GeI64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = icmp sge i64 {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::AddF64 => {
                            let _ = writeln!(ir, "  {} = fadd double {}, {}", d, l, r);
                        }
                        LoweredBinOp::SubF64 => {
                            let _ = writeln!(ir, "  {} = fsub double {}, {}", d, l, r);
                        }
                        LoweredBinOp::MulF64 => {
                            let _ = writeln!(ir, "  {} = fmul double {}, {}", d, l, r);
                        }
                        LoweredBinOp::DivF64 => {
                            let _ = writeln!(ir, "  {} = fdiv double {}, {}", d, l, r);
                        }
                        LoweredBinOp::EqF64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = fcmp oeq double {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::NeF64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = fcmp one double {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::LtF64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = fcmp olt double {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::LeF64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = fcmp ole double {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::GtF64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = fcmp ogt double {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                        LoweredBinOp::GeF64 => {
                            let c = fresh();
                            let _ = writeln!(ir, "  {} = fcmp oge double {}, {}", c, l, r);
                            let _ = writeln!(ir, "  {} = zext i1 {} to i64", d, c);
                        }
                    }
                }
                LoweredInst::CastInt {
                    dst,
                    operand,
                    bits,
                    signed,
                } => {
                    let o = vname(*operand);
                    let d = vname(*dst);
                    match (*bits, *signed) {
                        (8 | 16 | 32, true) => {
                            let t = fresh();
                            let _ = writeln!(ir, "  {} = trunc i64 {} to i{}", t, o, bits);
                            let _ = writeln!(ir, "  {} = sext i{} {} to i64", d, bits, t);
                        }
                        (8 | 16 | 32, false) => {
                            let t = fresh();
                            let _ = writeln!(ir, "  {} = trunc i64 {} to i{}", t, o, bits);
                            let _ = writeln!(ir, "  {} = zext i{} {} to i64", d, bits, t);
                        }
                        _ => {
                            let _ = writeln!(ir, "  {} = add i64 0, {}", d, o);
                        }
                    }
                }
                LoweredInst::AllocObj {
                    dst,
                    tag,
                    field_count,
                    rc_mask,
                    stack_promoted,
                } => {
                    if *stack_promoted {
                        let ap = fresh();
                        let _ = writeln!(
                            ir,
                            "  {} = alloca i64, i64 {}, align 8",
                            ap,
                            field_count + 1
                        );
                        let _ = writeln!(ir, "  store i64 {}, ptr {}, align 8", tag, ap);
                        let _ = writeln!(ir, "  {} = ptrtoint ptr {} to i64", vname(*dst), ap);
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})",
                            vname(*dst),
                            tag,
                            field_count
                        );
                        if *rc_mask != 0 {
                            let _ = writeln!(
                                ir,
                                "  call void @taut_rc_set_rc_mask(i64 {}, i64 {})",
                                vname(*dst),
                                rc_mask
                            );
                        }
                    }
                }
                LoweredInst::AllocReuseObj {
                    dst,
                    reuse_from,
                    tag,
                    field_count,
                    rc_mask,
                } => {
                    let _ = writeln!(
                        ir,
                        "  {} = call i64 @taut_rc_drop_reuse(i64 {}, i64 {}, i64 {}, i64 {})",
                        vname(*dst),
                        vname(*reuse_from),
                        tag,
                        field_count,
                        rc_mask
                    );
                }
                LoweredInst::InitObjField {
                    obj,
                    field_idx,
                    val,
                    stack_promoted,
                } => {
                    let vty = val_tys[val];
                    let raw_v = if vty == LoweredType::F64 {
                        let b = fresh();
                        let _ = writeln!(ir, "  {} = bitcast double {} to i64", b, vname(*val));
                        b
                    } else {
                        vname(*val)
                    };
                    if *stack_promoted {
                        let bp = fresh();
                        let fp = fresh();
                        let _ = writeln!(ir, "  {} = inttoptr i64 {} to ptr", bp, vname(*obj));
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr i64, ptr {}, i64 {}",
                            fp,
                            bp,
                            field_idx + 1
                        );
                        let _ = writeln!(ir, "  store i64 {}, ptr {}, align 8", raw_v, fp);
                    } else {
                        let _ = writeln!(
                            ir,
                            "  call void @taut_rc_set_field_raw(i64 {}, i64 {}, i64 {})",
                            vname(*obj),
                            field_idx,
                            raw_v
                        );
                    }
                }
                LoweredInst::LoadObjField {
                    dst,
                    obj,
                    field_idx,
                    ty,
                    stack_promoted,
                } => {
                    let raw_dst = if *ty == LoweredType::F64 {
                        fresh()
                    } else {
                        vname(*dst)
                    };
                    if *stack_promoted {
                        let bp = fresh();
                        let fp = fresh();
                        let _ = writeln!(ir, "  {} = inttoptr i64 {} to ptr", bp, vname(*obj));
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr i64, ptr {}, i64 {}",
                            fp,
                            bp,
                            field_idx + 1
                        );
                        let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8", raw_dst, fp);
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = call i64 @taut_rc_get_field(i64 {}, i64 {})",
                            raw_dst,
                            vname(*obj),
                            field_idx
                        );
                    }
                    if *ty == LoweredType::F64 {
                        let _ = writeln!(ir, "  {} = bitcast i64 {} to double", vname(*dst), raw_dst);
                    }
                }
                LoweredInst::LoadObjTag {
                    dst,
                    obj,
                    stack_promoted,
                } => {
                    if *stack_promoted {
                        let bp = fresh();
                        let _ = writeln!(ir, "  {} = inttoptr i64 {} to ptr", bp, vname(*obj));
                        let _ = writeln!(ir, "  {} = load i64, ptr {}, align 8", vname(*dst), bp);
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = call i64 @taut_rc_get_tag(i64 {})",
                            vname(*dst),
                            vname(*obj)
                        );
                    }
                }
                LoweredInst::StoreObjFieldCow {
                    dst,
                    obj,
                    field_idx,
                    val,
                    stack_promoted,
                    ..
                } => {
                    let vty = val_tys[val];
                    let raw_v = if vty == LoweredType::F64 {
                        let b = fresh();
                        let _ = writeln!(ir, "  {} = bitcast double {} to i64", b, vname(*val));
                        b
                    } else {
                        vname(*val)
                    };
                    if *stack_promoted {
                        let bp = fresh();
                        let fp = fresh();
                        let _ = writeln!(ir, "  {} = inttoptr i64 {} to ptr", bp, vname(*obj));
                        let _ = writeln!(
                            ir,
                            "  {} = getelementptr i64, ptr {}, i64 {}",
                            fp,
                            bp,
                            field_idx + 1
                        );
                        let _ = writeln!(ir, "  store i64 {}, ptr {}, align 8", raw_v, fp);
                        let _ = writeln!(ir, "  {} = add i64 0, {}", vname(*dst), vname(*obj));
                    } else {
                        let _ = writeln!(
                            ir,
                            "  {} = call i64 @taut_rc_ensure_unique(i64 {})",
                            vname(*dst),
                            vname(*obj)
                        );
                        let _ = writeln!(
                            ir,
                            "  call void @taut_rc_set_field(i64 {}, i64 {}, i64 {})",
                            vname(*dst),
                            field_idx,
                            raw_v
                        );
                    }
                }
                LoweredInst::RcInc { val } => {
                    let _ = writeln!(ir, "  call i64 @taut_rc_inc(i64 {})", vname(*val));
                }
                LoweredInst::RcDec { val } => {
                    let _ = writeln!(ir, "  call void @taut_rc_dec(i64 {})", vname(*val));
                }
                LoweredInst::Call {
                    dst,
                    callee,
                    args,
                    ret_ty,
                } => {
                    let cf = &module.fns[callee];
                    let arg_strs: Vec<String> = args
                        .iter()
                        .zip(cf.params.iter())
                        .map(|(a, (_, pty))| format!("{} {}", llvm_ty(*pty), vname(*a)))
                        .collect();
                    let _ = writeln!(
                        ir,
                        "  {} = call {} @{}({})",
                        vname(*dst),
                        llvm_ty(*ret_ty),
                        sanitize_sym(callee),
                        arg_strs.join(", ")
                    );
                }
            }
        }

        match &bb.term {
            LoweredTerminator::Jump { target, .. } => {
                let _ = writeln!(ir, "  br label %{}", bname(*target));
            }
            LoweredTerminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => {
                let c = fresh();
                let _ = writeln!(ir, "  {} = icmp ne i64 {}, 0", c, vname(*cond));
                let _ = writeln!(
                    ir,
                    "  br i1 {}, label %{}, label %{}",
                    c,
                    bname(*then_bb),
                    bname(*else_bb)
                );
            }
            LoweredTerminator::Return(opt_v) => {
                let rty = llvm_ty(lf.ret_ty);
                match opt_v {
                    Some(v) => {
                        let _ = writeln!(ir, "  ret {} {}", rty, vname(*v));
                    }
                    None => {
                        let z = if lf.ret_ty == LoweredType::F64 {
                            "0.0"
                        } else {
                            "0"
                        };
                        let _ = writeln!(ir, "  ret {} {}", rty, z);
                    }
                }
            }
            LoweredTerminator::Unreachable => {
                ir.push_str("  unreachable\n");
            }
        }
    }
    ir.push_str("}\n");
    Ok(())
}

/// Compiles a [`LoweredModule`] via LLVM IR + `clang -O2` linked against the shared C11 Perceus
/// runtime (`taut_perceus_core.c`) and executes `entry(args)`, returning `(result_i64, live_objects)`.
pub fn compile_and_run_lowered_aot(
    module: &LoweredModule,
    entry: &str,
    args: &[i64],
) -> Result<(i64, i64), String> {
    let ir = emit_llvm_ir_from_lowered(module, entry)?;
    let pid = std::process::id();
    let seq = AOT_TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let tmp_ll = std::env::temp_dir().join(format!("taut_lowered_{}_{}.ll", pid, seq));
    let tmp_c = std::env::temp_dir().join(format!("taut_lowered_rt_{}_{}.c", pid, seq));
    let tmp_bin = std::env::temp_dir().join(format!("taut_lowered_bin_{}_{}", pid, seq));

    let arg_decl: String = (0..args.len())
        .map(|_| "int64_t")
        .collect::<Vec<_>>()
        .join(", ");
    let arg_vals: String = args
        .iter()
        .map(|a| format!("{}LL", a))
        .collect::<Vec<_>>()
        .join(", ");
    let driver_c = format!(
        "{rt}\n#include <stdio.h>\nextern int64_t taut_lowered_run({arg_decl});\nint main(void) {{\n    int64_t r = taut_lowered_run({arg_vals});\n    int64_t live = taut_rt_live_objects();\n    printf(\"%lld %lld\\n\", (long long)r, (long long)live);\n    return 0;\n}}\n",
        rt = taut_aot_runtime_c(),
        arg_decl = if arg_decl.is_empty() { "void" } else { &arg_decl },
        arg_vals = arg_vals,
    );

    fs::write(&tmp_ll, &ir).map_err(|e| e.to_string())?;
    fs::write(&tmp_c, &driver_c).map_err(|e| e.to_string())?;

    let status = Command::new("clang")
        .args(["-O2", "-Wno-override-module"])
        .arg(&tmp_ll)
        .arg(&tmp_c)
        .arg("-o")
        .arg(&tmp_bin)
        .output()
        .map_err(|e| format!("failed to invoke clang: {}", e))?;

    let _ = fs::remove_file(&tmp_ll);
    let _ = fs::remove_file(&tmp_c);
    if !status.status.success() {
        let _ = fs::remove_file(&tmp_bin);
        return Err(format!(
            "clang lowered AOT compile failed:\n{}\nIR:\n{}",
            String::from_utf8_lossy(&status.stderr),
            ir
        ));
    }

    let run = Command::new(&tmp_bin)
        .output()
        .map_err(|e| format!("failed to run lowered AOT binary: {}", e))?;
    let _ = fs::remove_file(&tmp_bin);
    if !run.status.success() {
        return Err(format!(
            "lowered AOT binary exited with {:?}: {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    let out_str = String::from_utf8_lossy(&run.stdout);
    let mut parts = out_str.split_whitespace();
    let res: i64 = parts
        .next()
        .ok_or_else(|| format!("missing result in stdout: {:?}", out_str))?
        .parse()
        .map_err(|e| format!("bad result int: {}", e))?;
    let live: i64 = parts
        .next()
        .ok_or_else(|| format!("missing live_objects in stdout: {:?}", out_str))?
        .parse()
        .map_err(|e| format!("bad live int: {}", e))?;
    Ok((res, live))
}
