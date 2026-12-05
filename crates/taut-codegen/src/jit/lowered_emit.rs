//! Thin Cranelift JIT emitter consuming the unified [`taut_lower::ssa_ir::LoweredModule`].
//!
//! Performs ZERO AST traversal and ZERO layout/ownership recomputation: every canonical tag,
//! field offset, stack promotion, Last-Use Move, and Perceus `RcInc`/`RcDec`/`AllocReuseObj`
//! comes directly from [`taut_lower::ssa_ir`].

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, Block as ClifBlock, InstBuilder, MemFlags, StackSlotData, StackSlotKind, Value,
    types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use std::collections::BTreeMap;
use taut_lower::ssa_ir::{
    LoweredBinOp, LoweredBlockId, LoweredFn, LoweredInst, LoweredModule, LoweredTerminator,
    LoweredType, LoweredUnaryOp, LoweredVal, verify_lowered_module,
};
use taut_rt::perceus::{
    taut_rc_alloc, taut_rc_dec, taut_rc_drop_reuse, taut_rc_ensure_unique, taut_rc_get_field,
    taut_rc_get_tag, taut_rc_inc, taut_rc_set_field, taut_rc_set_field_raw, taut_rc_set_rc_mask,
};

struct LoweredRtFuncs {
    rc_alloc: FuncId,
    rc_set_rc_mask: FuncId,
    rc_inc: FuncId,
    rc_dec: FuncId,
    rc_ensure_unique: FuncId,
    rc_drop_reuse: FuncId,
    rc_get_field: FuncId,
    rc_set_field: FuncId,
    rc_set_field_raw: FuncId,
    rc_get_tag: FuncId,
}

fn clif_ty(ty: LoweredType) -> cranelift_codegen::ir::Type {
    match ty {
        LoweredType::F64 => types::F64,
        _ => types::I64,
    }
}

/// Compiles every function in a verified [`LoweredModule`] with Cranelift JIT and invokes `entry`
/// with up to 4 `i64` arguments, returning `(return_i64, live_objects_after)`.
pub fn jit_compile_and_run_lowered(
    module: &LoweredModule,
    entry: &str,
    args: &[i64],
) -> Result<(i64, i64), String> {
    if let Err(errs) = verify_lowered_module(module) {
        return Err(format!("invalid LoweredModule: {}", errs.join("; ")));
    }
    let entry_fn = module
        .fns
        .get(entry)
        .ok_or_else(|| format!("entry `{}` not in LoweredModule", entry))?;
    if entry_fn.params.len() != args.len() {
        return Err(format!(
            "entry `{}` expects {} args, got {}",
            entry,
            entry_fn.params.len(),
            args.len()
        ));
    }

    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", "speed").map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())?;

    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    builder.symbol("taut_rc_alloc", taut_rc_alloc as *const u8);
    builder.symbol("taut_rc_set_rc_mask", taut_rc_set_rc_mask as *const u8);
    builder.symbol("taut_rc_inc", taut_rc_inc as *const u8);
    builder.symbol("taut_rc_dec", taut_rc_dec as *const u8);
    builder.symbol("taut_rc_ensure_unique", taut_rc_ensure_unique as *const u8);
    builder.symbol("taut_rc_drop_reuse", taut_rc_drop_reuse as *const u8);
    builder.symbol("taut_rc_get_field", taut_rc_get_field as *const u8);
    builder.symbol("taut_rc_set_field", taut_rc_set_field as *const u8);
    builder.symbol("taut_rc_set_field_raw", taut_rc_set_field_raw as *const u8);
    builder.symbol("taut_rc_get_tag", taut_rc_get_tag as *const u8);

    let mut jit = JITModule::new(builder);
    let rt = declare_rt_funcs(&mut jit)?;

    // Declare all lowered functions upfront for direct calls.
    let mut fn_ids: BTreeMap<String, FuncId> = BTreeMap::new();
    for (fname, lf) in &module.fns {
        let mut sig = jit.make_signature();
        for (_, pty) in &lf.params {
            sig.params.push(AbiParam::new(clif_ty(*pty)));
        }
        sig.returns.push(AbiParam::new(clif_ty(lf.ret_ty)));
        let fid = jit
            .declare_function(fname, Linkage::Export, &sig)
            .map_err(|e| e.to_string())?;
        fn_ids.insert(fname.clone(), fid);
    }

    let mut fb_ctx = FunctionBuilderContext::new();
    let mut ctx = jit.make_context();
    for (fname, lf) in &module.fns {
        let fid = fn_ids[fname];
        ctx.func.signature = jit
            .declarations()
            .get_function_decl(fid)
            .signature
            .clone();
        emit_lowered_fn(&mut jit, &mut ctx, &mut fb_ctx, lf, &fn_ids, &rt)?;
        jit.define_function(fid, &mut ctx)
            .map_err(|e| format!("Cranelift define `{}` failed: {}", fname, e))?;
        jit.clear_context(&mut ctx);
    }

    jit.finalize_definitions().map_err(|e| e.to_string())?;
    let ptr = jit.get_finalized_function(fn_ids[entry]);

    taut_rt::perceus::reset_stats();
    let result_i64: i64 = match (args.len(), entry_fn.ret_ty) {
        (0, LoweredType::F64) => {
            let f: extern "C" fn() -> f64 = unsafe { std::mem::transmute(ptr) };
            f().to_bits() as i64
        }
        (0, _) => {
            let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
            f()
        }
        (1, _) => {
            let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
            f(args[0])
        }
        (2, _) => {
            let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
            f(args[0], args[1])
        }
        (3, _) => {
            let f: extern "C" fn(i64, i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
            f(args[0], args[1], args[2])
        }
        (4, _) => {
            let f: extern "C" fn(i64, i64, i64, i64) -> i64 = unsafe { std::mem::transmute(ptr) };
            f(args[0], args[1], args[2], args[3])
        }
        (n, _) => return Err(format!("unsupported arity {} for lowered JIT invocation", n)),
    };
    let live_after = taut_rt::perceus::snapshot_stats().live_objects as i64;
    unsafe {
        jit.free_memory();
    }
    Ok((result_i64, live_after))
}

fn declare_rt_funcs(jit: &mut JITModule) -> Result<LoweredRtFuncs, String> {
    let mut decl = |name: &str, params: usize, ret: bool| -> Result<FuncId, String> {
        let mut sig = jit.make_signature();
        for _ in 0..params {
            sig.params.push(AbiParam::new(types::I64));
        }
        if ret {
            sig.returns.push(AbiParam::new(types::I64));
        }
        jit.declare_function(name, Linkage::Import, &sig)
            .map_err(|e| e.to_string())
    };
    Ok(LoweredRtFuncs {
        rc_alloc: decl("taut_rc_alloc", 2, true)?,
        rc_set_rc_mask: decl("taut_rc_set_rc_mask", 2, false)?,
        rc_inc: decl("taut_rc_inc", 1, true)?,
        rc_dec: decl("taut_rc_dec", 1, false)?,
        rc_ensure_unique: decl("taut_rc_ensure_unique", 1, true)?,
        rc_drop_reuse: decl("taut_rc_drop_reuse", 4, true)?,
        rc_get_field: decl("taut_rc_get_field", 2, true)?,
        rc_set_field: decl("taut_rc_set_field", 3, false)?,
        rc_set_field_raw: decl("taut_rc_set_field_raw", 3, false)?,
        rc_get_tag: decl("taut_rc_get_tag", 1, true)?,
    })
}

fn emit_lowered_fn(
    jit: &mut JITModule,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    lf: &LoweredFn,
    fn_ids: &BTreeMap<String, FuncId>,
    rt: &LoweredRtFuncs,
) -> Result<(), String> {
    let mut fb = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    let rc_alloc_ref = jit.declare_func_in_func(rt.rc_alloc, fb.func);
    let rc_set_mask_ref = jit.declare_func_in_func(rt.rc_set_rc_mask, fb.func);
    let rc_inc_ref = jit.declare_func_in_func(rt.rc_inc, fb.func);
    let rc_dec_ref = jit.declare_func_in_func(rt.rc_dec, fb.func);
    let rc_ensure_unique_ref = jit.declare_func_in_func(rt.rc_ensure_unique, fb.func);
    let rc_drop_reuse_ref = jit.declare_func_in_func(rt.rc_drop_reuse, fb.func);
    let rc_get_field_ref = jit.declare_func_in_func(rt.rc_get_field, fb.func);
    let rc_set_field_ref = jit.declare_func_in_func(rt.rc_set_field, fb.func);
    let rc_set_field_raw_ref = jit.declare_func_in_func(rt.rc_set_field_raw, fb.func);
    let rc_get_tag_ref = jit.declare_func_in_func(rt.rc_get_tag, fb.func);

    let mut callee_refs: BTreeMap<String, cranelift_codegen::ir::FuncRef> = BTreeMap::new();
    for (cname, cfid) in fn_ids {
        callee_refs.insert(cname.clone(), jit.declare_func_in_func(*cfid, fb.func));
    }

    // Create all Cranelift blocks and declare their block parameters upfront.
    let mut clif_blocks: BTreeMap<LoweredBlockId, ClifBlock> = BTreeMap::new();
    for (idx, bb) in lf.blocks.iter().enumerate() {
        let cb = fb.create_block();
        if idx == 0 {
            fb.append_block_params_for_function_params(cb);
        } else {
            for bp in &bb.params {
                fb.append_block_param(cb, clif_ty(bp.ty));
            }
        }
        clif_blocks.insert(bb.id, cb);
    }

    // Declare one Cranelift Variable per LoweredSlot and initialize to 0 at entry.
    let mut slot_vars: Vec<Variable> = Vec::with_capacity(lf.slots.len());
    for slot in &lf.slots {
        let var = fb.declare_var(clif_ty(slot.ty));
        slot_vars.push(var);
    }

    let mut vals: BTreeMap<LoweredVal, Value> = BTreeMap::new();
    let mut val_tys: BTreeMap<LoweredVal, LoweredType> = BTreeMap::new();

    for (bb_idx, bb) in lf.blocks.iter().enumerate() {
        let cb = clif_blocks[&bb.id];
        fb.switch_to_block(cb);
        let bparams: Vec<Value> = fb.block_params(cb).to_vec();
        for (bp, cv) in bb.params.iter().zip(bparams.into_iter()) {
            vals.insert(bp.val, cv);
            val_tys.insert(bp.val, bp.ty);
        }
        if bb_idx == 0 {
            for (sidx, slot) in lf.slots.iter().enumerate() {
                let z = match slot.ty {
                    LoweredType::F64 => fb.ins().f64const(0.0),
                    _ => fb.ins().iconst(types::I64, 0),
                };
                fb.def_var(slot_vars[sidx], z);
            }
        }

        for inst in &bb.insts {
            match inst {
                LoweredInst::ConstI64 { dst, val } => {
                    let v = fb.ins().iconst(types::I64, *val);
                    vals.insert(*dst, v);
                    val_tys.insert(*dst, LoweredType::I64);
                }
                LoweredInst::ConstBool { dst, val } => {
                    let v = fb.ins().iconst(types::I64, if *val { 1 } else { 0 });
                    vals.insert(*dst, v);
                    val_tys.insert(*dst, LoweredType::Bool);
                }
                LoweredInst::ConstF64 { dst, val } => {
                    let v = fb.ins().f64const(*val);
                    vals.insert(*dst, v);
                    val_tys.insert(*dst, LoweredType::F64);
                }
                LoweredInst::ConstUnit { dst } => {
                    let v = fb.ins().iconst(types::I64, 0);
                    vals.insert(*dst, v);
                    val_tys.insert(*dst, LoweredType::Unit);
                }
                LoweredInst::LoadSlot { dst, slot, ty } => {
                    let v = fb.use_var(slot_vars[*slot]);
                    vals.insert(*dst, v);
                    val_tys.insert(*dst, *ty);
                }
                LoweredInst::MoveSlot { dst, slot, ty } => {
                    let v = fb.use_var(slot_vars[*slot]);
                    let z = fb.ins().iconst(types::I64, 0);
                    fb.def_var(slot_vars[*slot], z);
                    vals.insert(*dst, v);
                    val_tys.insert(*dst, *ty);
                }
                LoweredInst::StoreSlot { slot, val, .. } => {
                    let v = vals[val];
                    fb.def_var(slot_vars[*slot], v);
                }
                LoweredInst::Unary {
                    dst,
                    op,
                    operand,
                    ty,
                } => {
                    let ov = vals[operand];
                    let res = match op {
                        LoweredUnaryOp::NegI64 => fb.ins().ineg(ov),
                        LoweredUnaryOp::NegF64 => fb.ins().fneg(ov),
                        LoweredUnaryOp::NotBool => {
                            let z = fb.ins().iconst(types::I64, 0);
                            let c = fb.ins().icmp(IntCC::Equal, ov, z);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredUnaryOp::BitNotI64 => fb.ins().bnot(ov),
                    };
                    vals.insert(*dst, res);
                    val_tys.insert(*dst, *ty);
                }
                LoweredInst::Binary {
                    dst,
                    op,
                    lhs,
                    rhs,
                    ty,
                    ..
                } => {
                    let lv = vals[lhs];
                    let rv = vals[rhs];
                    let res = match op {
                        LoweredBinOp::AddI64 => fb.ins().iadd(lv, rv),
                        LoweredBinOp::SubI64 => fb.ins().isub(lv, rv),
                        LoweredBinOp::MulI64 => fb.ins().imul(lv, rv),
                        LoweredBinOp::DivI64 => fb.ins().sdiv(lv, rv),
                        LoweredBinOp::ModI64 => fb.ins().srem(lv, rv),
                        LoweredBinOp::BitAndI64 => fb.ins().band(lv, rv),
                        LoweredBinOp::BitOrI64 => fb.ins().bor(lv, rv),
                        LoweredBinOp::BitXorI64 => fb.ins().bxor(lv, rv),
                        LoweredBinOp::ShlI64 => fb.ins().ishl(lv, rv),
                        LoweredBinOp::ShrI64 => fb.ins().sshr(lv, rv),
                        LoweredBinOp::EqI64 | LoweredBinOp::EqBool => {
                            let c = fb.ins().icmp(IntCC::Equal, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::NeI64 | LoweredBinOp::NeBool => {
                            let c = fb.ins().icmp(IntCC::NotEqual, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::LtI64 => {
                            let c = fb.ins().icmp(IntCC::SignedLessThan, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::LeI64 => {
                            let c = fb.ins().icmp(IntCC::SignedLessThanOrEqual, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::GtI64 => {
                            let c = fb.ins().icmp(IntCC::SignedGreaterThan, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::GeI64 => {
                            let c = fb.ins().icmp(IntCC::SignedGreaterThanOrEqual, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::AddF64 => fb.ins().fadd(lv, rv),
                        LoweredBinOp::SubF64 => fb.ins().fsub(lv, rv),
                        LoweredBinOp::MulF64 => fb.ins().fmul(lv, rv),
                        LoweredBinOp::DivF64 => fb.ins().fdiv(lv, rv),
                        LoweredBinOp::EqF64 => {
                            let c = fb.ins().fcmp(FloatCC::Equal, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::NeF64 => {
                            let c = fb.ins().fcmp(FloatCC::NotEqual, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::LtF64 => {
                            let c = fb.ins().fcmp(FloatCC::LessThan, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::LeF64 => {
                            let c = fb.ins().fcmp(FloatCC::LessThanOrEqual, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::GtF64 => {
                            let c = fb.ins().fcmp(FloatCC::GreaterThan, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::GeF64 => {
                            let c = fb.ins().fcmp(FloatCC::GreaterThanOrEqual, lv, rv);
                            fb.ins().uextend(types::I64, c)
                        }
                        LoweredBinOp::AndBool => fb.ins().band(lv, rv),
                        LoweredBinOp::OrBool => fb.ins().bor(lv, rv),
                    };
                    vals.insert(*dst, res);
                    val_tys.insert(*dst, *ty);
                }
                LoweredInst::CastInt {
                    dst,
                    operand,
                    bits,
                    signed,
                } => {
                    let ov = vals[operand];
                    let res = match (*bits, *signed) {
                        (8, true) => {
                            let t = fb.ins().ireduce(types::I8, ov);
                            fb.ins().sextend(types::I64, t)
                        }
                        (8, false) => {
                            let t = fb.ins().ireduce(types::I8, ov);
                            fb.ins().uextend(types::I64, t)
                        }
                        (16, true) => {
                            let t = fb.ins().ireduce(types::I16, ov);
                            fb.ins().sextend(types::I64, t)
                        }
                        (16, false) => {
                            let t = fb.ins().ireduce(types::I16, ov);
                            fb.ins().uextend(types::I64, t)
                        }
                        (32, true) => {
                            let t = fb.ins().ireduce(types::I32, ov);
                            fb.ins().sextend(types::I64, t)
                        }
                        (32, false) => {
                            let t = fb.ins().ireduce(types::I32, ov);
                            fb.ins().uextend(types::I64, t)
                        }
                        _ => ov,
                    };
                    vals.insert(*dst, res);
                    val_tys.insert(*dst, LoweredType::I64);
                }
                LoweredInst::AllocObj {
                    dst,
                    tag,
                    field_count,
                    rc_mask,
                    stack_promoted,
                } => {
                    if *stack_promoted {
                        let bytes = ((*field_count + 1) * 8) as u32;
                        let ss = fb.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            bytes,
                            3,
                        ));
                        let addr = fb.ins().stack_addr(types::I64, ss, 0);
                        let tval = fb.ins().iconst(types::I64, *tag);
                        fb.ins().store(MemFlags::trusted(), tval, addr, 0);
                        vals.insert(*dst, addr);
                        val_tys.insert(*dst, LoweredType::StackPtr);
                    } else {
                        let tval = fb.ins().iconst(types::I64, *tag);
                        let lval = fb.ins().iconst(types::I64, *field_count as i64);
                        let call = fb.ins().call(rc_alloc_ref, &[tval, lval]);
                        let ptr = fb.inst_results(call)[0];
                        if *rc_mask != 0 {
                            let mval = fb.ins().iconst(types::I64, *rc_mask);
                            fb.ins().call(rc_set_mask_ref, &[ptr, mval]);
                        }
                        vals.insert(*dst, ptr);
                        val_tys.insert(*dst, LoweredType::RcPtr);
                    }
                }
                LoweredInst::AllocReuseObj {
                    dst,
                    reuse_from,
                    tag,
                    field_count,
                    rc_mask,
                } => {
                    let old_p = vals[reuse_from];
                    let tval = fb.ins().iconst(types::I64, *tag);
                    let lval = fb.ins().iconst(types::I64, *field_count as i64);
                    let mval = fb.ins().iconst(types::I64, *rc_mask);
                    let call = fb
                        .ins()
                        .call(rc_drop_reuse_ref, &[old_p, tval, lval, mval]);
                    let ptr = fb.inst_results(call)[0];
                    vals.insert(*dst, ptr);
                    val_tys.insert(*dst, LoweredType::RcPtr);
                }
                LoweredInst::InitObjField {
                    obj,
                    field_idx,
                    val,
                    stack_promoted,
                } => {
                    let op = vals[obj];
                    let raw_v = to_i64_bits(&mut fb, vals[val], val_tys[val]);
                    if *stack_promoted {
                        let off = ((*field_idx + 1) * 8) as i32;
                        fb.ins().store(MemFlags::trusted(), raw_v, op, off);
                    } else {
                        let idx_v = fb.ins().iconst(types::I64, *field_idx as i64);
                        fb.ins().call(rc_set_field_raw_ref, &[op, idx_v, raw_v]);
                    }
                }
                LoweredInst::LoadObjField {
                    dst,
                    obj,
                    field_idx,
                    ty,
                    stack_promoted,
                } => {
                    let op = vals[obj];
                    let raw_v = if *stack_promoted {
                        let off = ((*field_idx + 1) * 8) as i32;
                        fb.ins().load(types::I64, MemFlags::trusted(), op, off)
                    } else {
                        let idx_v = fb.ins().iconst(types::I64, *field_idx as i64);
                        let call = fb.ins().call(rc_get_field_ref, &[op, idx_v]);
                        fb.inst_results(call)[0]
                    };
                    let typed_v = from_i64_bits(&mut fb, raw_v, *ty);
                    vals.insert(*dst, typed_v);
                    val_tys.insert(*dst, *ty);
                }
                LoweredInst::LoadObjTag {
                    dst,
                    obj,
                    stack_promoted,
                } => {
                    let op = vals[obj];
                    let tv = if *stack_promoted {
                        fb.ins().load(types::I64, MemFlags::trusted(), op, 0)
                    } else {
                        let call = fb.ins().call(rc_get_tag_ref, &[op]);
                        fb.inst_results(call)[0]
                    };
                    vals.insert(*dst, tv);
                    val_tys.insert(*dst, LoweredType::I64);
                }
                LoweredInst::StoreObjFieldCow {
                    dst,
                    obj,
                    field_idx,
                    val,
                    stack_promoted,
                    ..
                } => {
                    let op = vals[obj];
                    let raw_v = to_i64_bits(&mut fb, vals[val], val_tys[val]);
                    if *stack_promoted {
                        let off = ((*field_idx + 1) * 8) as i32;
                        fb.ins().store(MemFlags::trusted(), raw_v, op, off);
                        vals.insert(*dst, op);
                        val_tys.insert(*dst, LoweredType::StackPtr);
                    } else {
                        let ucall = fb.ins().call(rc_ensure_unique_ref, &[op]);
                        let uniq = fb.inst_results(ucall)[0];
                        let idx_v = fb.ins().iconst(types::I64, *field_idx as i64);
                        fb.ins().call(rc_set_field_ref, &[uniq, idx_v, raw_v]);
                        vals.insert(*dst, uniq);
                        val_tys.insert(*dst, LoweredType::RcPtr);
                    }
                }
                LoweredInst::RcInc { val } => {
                    let v = vals[val];
                    fb.ins().call(rc_inc_ref, &[v]);
                }
                LoweredInst::RcDec { val } => {
                    let v = vals[val];
                    fb.ins().call(rc_dec_ref, &[v]);
                }
                LoweredInst::Call {
                    dst,
                    callee,
                    args,
                    ret_ty,
                } => {
                    let fref = callee_refs[callee];
                    let cargs: Vec<Value> = args.iter().map(|a| vals[a]).collect();
                    let call = fb.ins().call(fref, &cargs);
                    let res = fb.inst_results(call)[0];
                    vals.insert(*dst, res);
                    val_tys.insert(*dst, *ret_ty);
                }
            }
        }

        match &bb.term {
            LoweredTerminator::Jump { target, args } => {
                let cargs: Vec<cranelift_codegen::ir::BlockArg> = args
                    .iter()
                    .map(|a| cranelift_codegen::ir::BlockArg::Value(vals[a]))
                    .collect();
                fb.ins().jump(clif_blocks[target], &cargs);
            }
            LoweredTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cv = vals[cond];
                let targs: Vec<cranelift_codegen::ir::BlockArg> = then_args
                    .iter()
                    .map(|a| cranelift_codegen::ir::BlockArg::Value(vals[a]))
                    .collect();
                let eargs: Vec<cranelift_codegen::ir::BlockArg> = else_args
                    .iter()
                    .map(|a| cranelift_codegen::ir::BlockArg::Value(vals[a]))
                    .collect();
                fb.ins()
                    .brif(cv, clif_blocks[then_bb], &targs, clif_blocks[else_bb], &eargs);
            }
            LoweredTerminator::Return(opt_v) => {
                let rv = match opt_v {
                    Some(v) => vals[v],
                    None => match lf.ret_ty {
                        LoweredType::F64 => fb.ins().f64const(0.0),
                        _ => fb.ins().iconst(types::I64, 0),
                    },
                };
                fb.ins().return_(&[rv]);
            }
            LoweredTerminator::Unreachable => {
                let rv = match lf.ret_ty {
                    LoweredType::F64 => fb.ins().f64const(0.0),
                    _ => fb.ins().iconst(types::I64, 0),
                };
                fb.ins().return_(&[rv]);
            }
        }
    }

    fb.seal_all_blocks();
    fb.finalize();
    Ok(())
}

fn to_i64_bits(fb: &mut FunctionBuilder<'_>, v: Value, ty: LoweredType) -> Value {
    match ty {
        LoweredType::F64 => fb.ins().bitcast(types::I64, MemFlags::new(), v),
        _ => v,
    }
}

fn from_i64_bits(fb: &mut FunctionBuilder<'_>, v: Value, ty: LoweredType) -> Value {
    match ty {
        LoweredType::F64 => fb.ins().bitcast(types::F64, MemFlags::new(), v),
        _ => v,
    }
}
