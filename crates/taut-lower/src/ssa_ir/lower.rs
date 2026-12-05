//! Lowering from `taut_mir::MirProgram` + [`LayoutTable`] + [`OwnershipPlan`] into
//! unified Typed SSA Lowered-IR ([`LoweredModule`]), followed by shared backend-agnostic
//! optimization passes (stack promotion, Last-Use Move RC elision, FIP drop-reuse, const-fold/DCE).

use std::collections::{BTreeMap, BTreeSet};
use taut_mir::{BasicBlock, MirFunction, MirInst, MirProgram, MirTerminator, MirType, MirVal};
use taut_syntax::{Item, TypeExpr};

use crate::layout::{LayoutTable, RecordLayout, TAG_TUPLE};
use crate::lower_interfaces::PreparedProgram;
use crate::ownership::OwnershipPlan;
use crate::ssa_ir::{
    LoweredBinOp, LoweredBlock, LoweredBlockId, LoweredBlockParam, LoweredFn, LoweredInst,
    LoweredModule, LoweredOptStats, LoweredSlot, LoweredTerminator, LoweredType, LoweredUnaryOp,
    LoweredVal, verify_lowered_fn,
};

/// Lower all eligible functions in `mir` using canonical [`LayoutTable`] and [`OwnershipPlan`]
/// into a verified [`LoweredModule`]. Functions using constructs outside the unified SSA subset
/// are honestly recorded in `skipped_reasons` (Fail-Closed).
pub fn lower_to_ssa_ir(
    prepared: &PreparedProgram,
    mir: &MirProgram,
    layouts: &LayoutTable,
    ownership: &OwnershipPlan,
) -> LoweredModule {
    let mut module = LoweredModule::default();

    // Collect top-level function parameter & return TypeExpr metadata from PreparedProgram.
    let mut fn_sigs: BTreeMap<String, (Vec<(String, TypeExpr, bool)>, Option<TypeExpr>)> =
        BTreeMap::new();
    for item in &prepared.program.items {
        if let Item::Fn(f) = item {
            let ps: Vec<(String, TypeExpr, bool)> = f
                .params
                .iter()
                .map(|p| (p.name.clone(), p.effective_type(), p.is_inout))
                .collect();
            fn_sigs.insert(f.name.clone(), (ps, f.ret_ty.clone()));
        }
    }

    // Pass 1: lower each MirFunction independently.
    let mut lowered_candidates: BTreeMap<String, LoweredFn> = BTreeMap::new();
    for mf in &mir.functions {
        match lower_single_fn(mf, &fn_sigs, layouts, ownership) {
            Ok(mut lf) => {
                run_shared_opt_passes(&mut lf);
                match verify_lowered_fn(&lf) {
                    Ok(()) => {
                        lowered_candidates.insert(lf.name.clone(), lf);
                    }
                    Err(errs) => {
                        module.skipped_reasons.insert(
                            mf.name.clone(),
                            format!("SSA IR verification failed: {}", errs.join("; ")),
                        );
                    }
                }
            }
            Err(reason) => {
                module.skipped_reasons.insert(mf.name.clone(), reason);
            }
        }
    }

    // Pass 2: fixed-point prune any function that calls a callee not present in `lowered_candidates`.
    loop {
        let mut to_remove: Vec<(String, String)> = Vec::new();
        for (fname, lf) in &lowered_candidates {
            'outer: for bb in &lf.blocks {
                for inst in &bb.insts {
                    if let LoweredInst::Call { callee, args, .. } = inst {
                        match lowered_candidates.get(callee) {
                            None => {
                                to_remove.push((
                                    fname.clone(),
                                    format!("calls non-lowered callee `{}`", callee),
                                ));
                                break 'outer;
                            }
                            Some(cf) if cf.params.len() != args.len() => {
                                to_remove.push((
                                    fname.clone(),
                                    format!(
                                        "callee `{}` arity mismatch ({} vs {})",
                                        callee,
                                        args.len(),
                                        cf.params.len()
                                    ),
                                ));
                                break 'outer;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if to_remove.is_empty() {
            break;
        }
        for (fname, reason) in to_remove {
            lowered_candidates.remove(&fname);
            module.skipped_reasons.insert(fname, reason);
        }
    }

    module.fns = lowered_candidates;
    module
}

fn resolve_type_name(ty: &TypeExpr, layouts: &LayoutTable) -> String {
    let mut cur = ty.clone();
    let mut seen = BTreeSet::new();
    for _ in 0..16 {
        if let TypeExpr::Named { name, args, .. } = &cur {
            if args.is_empty() {
                if let Some(base) = layouts.alias_bases.get(name) {
                    if seen.insert(name.clone()) {
                        cur = base.clone();
                        continue;
                    }
                }
            }
        }
        break;
    }
    match cur {
        TypeExpr::Named { name, .. } => name,
        _ => cur.display_name(),
    }
}

fn type_expr_to_lowered(ty: &TypeExpr, layouts: &LayoutTable) -> Result<LoweredType, String> {
    if let TypeExpr::Tuple(elems, _) = ty {
        if elems.len() > 64 {
            return Err("tuple > 64 elements outside unified SSA subset".into());
        }
        for e in elems {
            let _ = type_expr_to_lowered(e, layouts)?;
        }
        return Ok(LoweredType::RcPtr);
    }
    let head = resolve_type_name(ty, layouts);
    match head.as_str() {
        "Int" | "Int64" | "ISize" | "Int32" | "UInt32" | "Int16" | "UInt16" | "Int8" | "UInt8"
        | "Byte" | "CInt" | "CUInt" | "CSize" => Ok(LoweredType::I64),
        "Bool" => Ok(LoweredType::Bool),
        "Float" | "Float64" | "Float32" => Ok(LoweredType::F64),
        "Unit" | "()" => Ok(LoweredType::Unit),
        other => {
            if let Some(rec) = layouts.records.get(other) {
                if rec.c_layout.is_some() || rec.has_drop || !rec.rc_mask_words.is_empty() {
                    return Err(format!(
                        "record `{}` requires specialized C-layout/Drop/overflow-RC lowering",
                        other
                    ));
                }
                Ok(LoweredType::RcPtr)
            } else if layouts.enum_names.contains(other) {
                Ok(LoweredType::RcPtr)
            } else {
                Err(format!("unsupported lowered type `{}`", other))
            }
        }
    }
}

fn mir_ty_to_lowered(ty: MirType) -> Result<LoweredType, String> {
    match ty {
        MirType::Int => Ok(LoweredType::I64),
        MirType::Bool => Ok(LoweredType::Bool),
        MirType::Float => Ok(LoweredType::F64),
        MirType::Unit => Ok(LoweredType::Unit),
        MirType::Any => Ok(LoweredType::RcPtr),
        MirType::Text => Err("Text values use runtime string pool lowering".into()),
    }
}

struct LowerFnBuilder<'a> {
    mf: &'a MirFunction,
    layouts: &'a LayoutTable,
    ownership: &'a OwnershipPlan,
    fn_sigs: &'a BTreeMap<String, (Vec<(String, TypeExpr, bool)>, Option<TypeExpr>)>,
    next_val: u32,
    val_map: BTreeMap<MirVal, LoweredVal>,
    val_types: BTreeMap<LoweredVal, LoweredType>,
    val_record: BTreeMap<LoweredVal, String>,
    val_enum: BTreeMap<LoweredVal, String>,
    val_tuple_elems: BTreeMap<LoweredVal, Vec<LoweredType>>,
    val_tuple_elem_noms: BTreeMap<LoweredVal, Vec<Option<(String, bool)>>>,
    slots: Vec<LoweredSlot>,
    slot_map: BTreeMap<String, usize>,
    slot_record: BTreeMap<String, String>,
    slot_enum: BTreeMap<String, String>,
    slot_tuple_elems: BTreeMap<String, Vec<LoweredType>>,
    slot_tuple_elem_noms: BTreeMap<String, Vec<Option<(String, bool)>>>,
    block_enum_variant: BTreeMap<taut_mir::BlockId, String>,
    stack_promoted_vals: BTreeSet<LoweredVal>,
    stack_promoted_slots: BTreeSet<usize>,
    loop_slots: BTreeSet<usize>,
    stats: LoweredOptStats,
}

impl<'a> LowerFnBuilder<'a> {
    fn fresh_val(&mut self, ty: LoweredType) -> LoweredVal {
        let v = LoweredVal(self.next_val);
        self.next_val += 1;
        self.val_types.insert(v, ty);
        v
    }

    fn ensure_slot(&mut self, name: &str, ty: LoweredType) -> usize {
        if let Some(&idx) = self.slot_map.get(name) {
            return idx;
        }
        let idx = self.slots.len();
        self.slots.push(LoweredSlot {
            name: name.to_string(),
            ty,
            is_rc: ty.is_rc(),
        });
        self.slot_map.insert(name.to_string(), idx);
        idx
    }

    fn map_mir_val(&self, mv: MirVal) -> Result<LoweredVal, String> {
        self.val_map
            .get(&mv)
            .copied()
            .ok_or_else(|| format!("unmapped MIR value {:?}", mv))
    }

    fn resolve_record_layout(&self, name: &str) -> Result<&'a RecordLayout, String> {
        let rec = self
            .layouts
            .records
            .get(name)
            .ok_or_else(|| format!("unknown record layout `{}`", name))?;
        if rec.c_layout.is_some() || rec.has_drop || !rec.rc_mask_words.is_empty() {
            return Err(format!(
                "record `{}` uses C-layout/Drop/overflow-RC outside unified SSA subset",
                name
            ));
        }
        Ok(rec)
    }

    fn map_binop(op: &str, lhs_ty: LoweredType) -> Result<LoweredBinOp, String> {
        match (lhs_ty, op) {
            (LoweredType::I64, "+" | "Add") => Ok(LoweredBinOp::AddI64),
            (LoweredType::I64, "-" | "Sub") => Ok(LoweredBinOp::SubI64),
            (LoweredType::I64, "*" | "Mul") => Ok(LoweredBinOp::MulI64),
            (LoweredType::I64, "/" | "Div") => Ok(LoweredBinOp::DivI64),
            (LoweredType::I64, "%" | "Mod") => Ok(LoweredBinOp::ModI64),
            (LoweredType::I64, "&" | "BitAnd") => Ok(LoweredBinOp::BitAndI64),
            (LoweredType::I64, "|" | "BitOr") => Ok(LoweredBinOp::BitOrI64),
            (LoweredType::I64, "^" | "BitXor") => Ok(LoweredBinOp::BitXorI64),
            (LoweredType::I64, "<<" | "Shl") => Ok(LoweredBinOp::ShlI64),
            (LoweredType::I64, ">>" | "Shr") => Ok(LoweredBinOp::ShrI64),
            (LoweredType::I64, "==" | "Eq") => Ok(LoweredBinOp::EqI64),
            (LoweredType::I64, "!=" | "Ne") => Ok(LoweredBinOp::NeI64),
            (LoweredType::I64, "<" | "Lt") => Ok(LoweredBinOp::LtI64),
            (LoweredType::I64, "<=" | "Le") => Ok(LoweredBinOp::LeI64),
            (LoweredType::I64, ">" | "Gt") => Ok(LoweredBinOp::GtI64),
            (LoweredType::I64, ">=" | "Ge") => Ok(LoweredBinOp::GeI64),
            (LoweredType::F64, "+" | "Add") => Ok(LoweredBinOp::AddF64),
            (LoweredType::F64, "-" | "Sub") => Ok(LoweredBinOp::SubF64),
            (LoweredType::F64, "*" | "Mul") => Ok(LoweredBinOp::MulF64),
            (LoweredType::F64, "/" | "Div") => Ok(LoweredBinOp::DivF64),
            (LoweredType::F64, "==" | "Eq") => Ok(LoweredBinOp::EqF64),
            (LoweredType::F64, "!=" | "Ne") => Ok(LoweredBinOp::NeF64),
            (LoweredType::F64, "<" | "Lt") => Ok(LoweredBinOp::LtF64),
            (LoweredType::F64, "<=" | "Le") => Ok(LoweredBinOp::LeF64),
            (LoweredType::F64, ">" | "Gt") => Ok(LoweredBinOp::GtF64),
            (LoweredType::F64, ">=" | "Ge") => Ok(LoweredBinOp::GeF64),
            (LoweredType::Bool, "==" | "Eq") => Ok(LoweredBinOp::EqBool),
            (LoweredType::Bool, "!=" | "Ne") => Ok(LoweredBinOp::NeBool),
            (LoweredType::Bool, "&&" | "And") => Ok(LoweredBinOp::AndBool),
            (LoweredType::Bool, "||" | "Or") => Ok(LoweredBinOp::OrBool),
            _ => Err(format!("unsupported binary op `{}` on {:?}", op, lhs_ty)),
        }
    }
}

/// Pre-scan which `MirVal`s / local slots holding a POD record do NOT escape into returns,
/// calls, other heap objects, or non-POD slots, making them safe for zero-malloc stack promotion.
fn compute_stack_promotable_set(
    mf: &MirFunction,
    layouts: &LayoutTable,
    ownership: &OwnershipPlan,
) -> (BTreeSet<MirVal>, BTreeSet<String>) {
    let mut pod_alloc_vals: BTreeSet<MirVal> = BTreeSet::new();
    let mut candidate_slots: BTreeSet<String> = BTreeSet::new();
    let mut disqualified_vals: BTreeSet<MirVal> = BTreeSet::new();
    let mut disqualified_slots: BTreeSet<String> = BTreeSet::new();

    for (pname, _) in &mf.params {
        disqualified_slots.insert(pname.clone());
    }

    for bb in &mf.blocks {
        for p in &bb.params {
            disqualified_vals.insert(p.val);
        }
        for inst in &bb.insts {
            match inst {
                MirInst::AllocRecord {
                    dst,
                    record,
                    fields,
                    stack_promoted,
                    ..
                } => {
                    let is_pod = layouts.records.get(record).is_some_and(|r| r.is_pod());
                    if is_pod
                        && (*stack_promoted || ownership.pod_records.contains(record))
                    {
                        pod_alloc_vals.insert(*dst);
                    } else {
                        disqualified_vals.insert(*dst);
                    }
                    // Anything stored inside another record escapes to heap if outer is heap.
                    for (_, fv) in fields {
                        disqualified_vals.insert(*fv);
                    }
                }
                MirInst::AllocEnum { fields, dst, .. }
                | MirInst::AllocTuple { elems: fields, dst }
                | MirInst::AllocList { elems: fields, dst } => {
                    disqualified_vals.insert(*dst);
                    for fv in fields {
                        disqualified_vals.insert(*fv);
                    }
                }
                MirInst::Call { dst, args, .. } => {
                    disqualified_vals.insert(*dst);
                    for a in args {
                        disqualified_vals.insert(*a);
                    }
                }
                MirInst::FieldStore {
                    dst, target, val, ..
                } => {
                    disqualified_vals.insert(*dst);
                    disqualified_vals.insert(*target);
                    disqualified_vals.insert(*val);
                }
                _ => {}
            }
        }
        match &bb.term {
            MirTerminator::Return(Some(v)) => {
                disqualified_vals.insert(*v);
            }
            MirTerminator::Jump { args, .. } => {
                for a in args {
                    disqualified_vals.insert(*a);
                }
            }
            MirTerminator::Branch {
                then_args,
                else_args,
                ..
            } => {
                for a in then_args.iter().chain(else_args.iter()) {
                    disqualified_vals.insert(*a);
                }
            }
            _ => {}
        }
    }

    // Track stores into slots: a slot is stack-promotable iff EVERY store into it is a
    // non-disqualified POD alloc (or load from another stack-promotable slot), it is NOT
    // mutated inside a loop, and it is never returned/passed to calls.
    let mut slot_store_vals: BTreeMap<String, Vec<MirVal>> = BTreeMap::new();
    let mut val_from_slot: BTreeMap<MirVal, String> = BTreeMap::new();
    for bb in &mf.blocks {
        for inst in &bb.insts {
            match inst {
                MirInst::StoreLocal { name, val } => {
                    slot_store_vals.entry(name.clone()).or_default().push(*val);
                }
                MirInst::LoadLocal { dst, name, .. } => {
                    val_from_slot.insert(*dst, name.clone());
                }
                _ => {}
            }
        }
    }
    // Any slot whose loaded value escapes is disqualified.
    for (v, sname) in &val_from_slot {
        if disqualified_vals.contains(v) {
            disqualified_slots.insert(sname.clone());
        }
    }
    // Any slot stored more than once (reassigned in loop or branches) stays heap for simplicity.
    for (sname, vals) in &slot_store_vals {
        if vals.len() != 1 {
            disqualified_slots.insert(sname.clone());
            continue;
        }
        let v = vals[0];
        if !disqualified_slots.contains(sname)
            && pod_alloc_vals.contains(&v)
            && !disqualified_vals.contains(&v)
            && (ownership.is_stack_promotable(&mf.name, sname)
                || mf.stack_promoted_locals.contains(sname))
        {
            candidate_slots.insert(sname.clone());
        } else {
            disqualified_slots.insert(sname.clone());
        }
    }
    // If a POD alloc is stored into a non-stack-promotable slot, it cannot be stack-promoted!
    for (sname, vals) in &slot_store_vals {
        if !candidate_slots.contains(sname) {
            for v in vals {
                disqualified_vals.insert(*v);
            }
        }
    }
    let final_vals: BTreeSet<MirVal> = pod_alloc_vals
        .into_iter()
        .filter(|v| !disqualified_vals.contains(v))
        .collect();
    (final_vals, candidate_slots)
}

fn lower_single_fn(
    mf: &MirFunction,
    fn_sigs: &BTreeMap<String, (Vec<(String, TypeExpr, bool)>, Option<TypeExpr>)>,
    layouts: &LayoutTable,
    ownership: &OwnershipPlan,
) -> Result<LoweredFn, String> {
    if mf.blocks.is_empty() {
        return Err("empty MIR function".into());
    }
    let Some((sig_params, sig_ret)) = fn_sigs.get(&mf.name) else {
        return Err(format!("missing AST signature for `{}`", mf.name));
    };
    if sig_params.iter().any(|(_, _, is_inout)| *is_inout) {
        return Err("inout parameters use specialized ABI".into());
    }
    let mut lowered_params = Vec::with_capacity(sig_params.len());
    for (pname, pty, _) in sig_params {
        let lty = type_expr_to_lowered(pty, layouts)?;
        lowered_params.push((pname.clone(), lty));
    }
    let ret_ty = match sig_ret {
        Some(rt) => type_expr_to_lowered(rt, layouts)?,
        None => LoweredType::Unit,
    };

    // Quick reject unsupported MIR instructions upfront.
    for bb in &mf.blocks {
        for inst in &bb.insts {
            match inst {
                MirInst::Unsupported { reason, .. }
                    if reason == "non-exhaustive match fallthrough" => {}
                MirInst::Unsupported { reason, .. } => {
                    return Err(format!("unsupported MIR inst: {}", reason));
                }
                MirInst::ConstText { .. }
                | MirInst::AllocList { .. }
                | MirInst::LoadIndex { .. }
                | MirInst::StoreIndex { .. }
                | MirInst::MethodCall { .. } => {
                    return Err(format!("instruction {:?} outside unified SSA subset", inst));
                }
                _ => {}
            }
        }
    }

    let (stack_mir_vals, stack_slot_names) = compute_stack_promotable_set(mf, layouts, ownership);

    let mut b = LowerFnBuilder {
        mf,
        layouts,
        ownership,
        fn_sigs,
        next_val: 0,
        val_map: BTreeMap::new(),
        val_types: BTreeMap::new(),
        val_record: BTreeMap::new(),
        val_enum: BTreeMap::new(),
        val_tuple_elems: BTreeMap::new(),
        val_tuple_elem_noms: BTreeMap::new(),
        slots: Vec::new(),
        slot_map: BTreeMap::new(),
        slot_record: BTreeMap::new(),
        slot_enum: BTreeMap::new(),
        slot_tuple_elems: BTreeMap::new(),
        slot_tuple_elem_noms: BTreeMap::new(),
        block_enum_variant: BTreeMap::new(),
        stack_promoted_vals: BTreeSet::new(),
        stack_promoted_slots: BTreeSet::new(),
        loop_slots: BTreeSet::new(),
        stats: LoweredOptStats::default(),
    };

    // Reserve slots for parameters first and record their record/enum nominal types.
    for (pname, pty, _) in sig_params {
        let lty = type_expr_to_lowered(pty, layouts)?;
        b.ensure_slot(pname, lty);
        let head = resolve_type_name(pty, layouts);
        if let TypeExpr::Tuple(elems, _) = pty {
            let mut etys = Vec::with_capacity(elems.len());
            let mut enoms = Vec::with_capacity(elems.len());
            for e in elems {
                etys.push(type_expr_to_lowered(e, layouts)?);
                let eh = resolve_type_name(e, layouts);
                if layouts.records.contains_key(&eh) {
                    enoms.push(Some((eh, false)));
                } else if layouts.enum_names.contains(&eh) {
                    enoms.push(Some((eh, true)));
                } else {
                    enoms.push(None);
                }
            }
            b.slot_tuple_elems.insert(pname.clone(), etys);
            b.slot_tuple_elem_noms.insert(pname.clone(), enoms);
        } else if layouts.records.contains_key(&head) {
            b.slot_record.insert(pname.clone(), head);
        } else if layouts.enum_names.contains(&head) {
            b.slot_enum.insert(pname.clone(), head);
        }
    }

    // Identify slots touched inside loops (so Last-Use Move never zeroes a loop-carried slot!).
    let mut loop_bb_ids: BTreeSet<taut_mir::BlockId> = BTreeSet::new();
    for lp in &mf.loops {
        loop_bb_ids.extend(lp.loop_blocks.iter().copied());
        loop_bb_ids.extend(lp.cond_blocks.iter().copied());
    }

    // Pre-allocate slots for concrete-typed local variables declared in MIR; defer `MirType::Any`
    // locals so `StoreLocal` binds their exact layout-resolved `LoweredType` (e.g. `I64` vs `RcPtr`).
    for (lname, mty) in &mf.local_types {
        if stack_slot_names.contains(lname) {
            let sidx = b.ensure_slot(lname, LoweredType::StackPtr);
            b.stack_promoted_slots.insert(sidx);
        } else if !matches!(mty, MirType::Any) {
            let lty = mir_ty_to_lowered(*mty)?;
            b.ensure_slot(lname, lty);
        }
    }
    // Pre-scan MIR to discover nominal record/enum types of slots & loop-touched slots.
    for bb in &mf.blocks {
        let in_loop = loop_bb_ids.contains(&bb.id);
        let mut local_rec_map: BTreeMap<MirVal, String> = BTreeMap::new();
        let mut local_enum_map: BTreeMap<MirVal, String> = BTreeMap::new();
        for inst in &bb.insts {
            match inst {
                MirInst::AllocRecord { dst, record, .. } => {
                    local_rec_map.insert(*dst, record.clone());
                }
                MirInst::AllocEnum { dst, enum_name, .. } => {
                    local_enum_map.insert(*dst, enum_name.clone());
                }
                MirInst::Call { dst, callee, .. } => {
                    if let Some((_, Some(rt))) = fn_sigs.get(callee) {
                        let head = resolve_type_name(rt, layouts);
                        if layouts.records.contains_key(&head) {
                            local_rec_map.insert(*dst, head);
                        } else if layouts.enum_names.contains(&head) {
                            local_enum_map.insert(*dst, head);
                        }
                    }
                }
                MirInst::FieldStore { dst, target, .. } => {
                    if let Some(rn) = local_rec_map.get(target).cloned() {
                        local_rec_map.insert(*dst, rn);
                    }
                }
                MirInst::LoadLocal { dst, name, .. } => {
                    if in_loop {
                        if let Some(&sidx) = b.slot_map.get(name) {
                            b.loop_slots.insert(sidx);
                        }
                    }
                    if let Some(rn) = b.slot_record.get(name).cloned() {
                        local_rec_map.insert(*dst, rn);
                    }
                    if let Some(en) = b.slot_enum.get(name).cloned() {
                        local_enum_map.insert(*dst, en);
                    }
                }
                MirInst::StoreLocal { name, val } => {
                    if in_loop {
                        if let Some(&sidx) = b.slot_map.get(name) {
                            b.loop_slots.insert(sidx);
                        }
                    }
                    if let Some(rn) = local_rec_map.get(val).cloned() {
                        b.slot_record.insert(name.clone(), rn);
                    }
                    if let Some(en) = local_enum_map.get(val).cloned() {
                        b.slot_enum.insert(name.clone(), en);
                    }
                }
                MirInst::FieldLoad {
                    dst, target, field, ..
                } => {
                    if let Some(rn) = local_rec_map.get(target) {
                        if let Some(rec) = layouts.records.get(rn) {
                            if let Some(fl) = rec.fields.iter().find(|f| f.name == *field) {
                                let head = resolve_type_name(&fl.ty, layouts);
                                if layouts.records.contains_key(&head) {
                                    local_rec_map.insert(*dst, head);
                                } else if layouts.enum_names.contains(&head) {
                                    local_enum_map.insert(*dst, head);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // Track `EnumTagEq(v, variant)` -> `Branch(cond, then_bb)` so `EnumFieldLoad` in `then_bb`
        // resolves exact payload `TypeExpr` (scalar vs RC record/enum) instead of `MirType::Any`.
        if let MirTerminator::Branch { cond, then_bb, .. } = &bb.term {
            for inst in &bb.insts {
                if let MirInst::EnumTagEq { dst, variant, .. } = inst {
                    if dst == cond {
                        b.block_enum_variant.insert(*then_bb, variant.clone());
                    }
                }
            }
        }
    }

    // Pre-allocate block IDs & block parameter LoweredVals for all MIR blocks so forward edges resolve!
    let mut bb_id_map: BTreeMap<taut_mir::BlockId, LoweredBlockId> = BTreeMap::new();
    let mut bb_params_map: BTreeMap<taut_mir::BlockId, Vec<LoweredBlockParam>> = BTreeMap::new();
    for (idx, bb) in mf.blocks.iter().enumerate() {
        let lbid = LoweredBlockId(idx as u32);
        bb_id_map.insert(bb.id, lbid);
        let mut lparams = Vec::new();
        if idx == 0 {
            if !bb.params.is_empty() {
                return Err("entry block unexpectedly has MIR block params".into());
            }
            for (_, pty) in &lowered_params {
                let pv = b.fresh_val(*pty);
                lparams.push(LoweredBlockParam { val: pv, ty: *pty });
            }
        } else {
            for bp in &bb.params {
                let bty = mir_ty_to_lowered(bp.ty)?;
                let lv = b.fresh_val(bty);
                b.val_map.insert(bp.val, lv);
                lparams.push(LoweredBlockParam { val: lv, ty: bty });
            }
        }
        bb_params_map.insert(bb.id, lparams);
    }

    // Compute Reverse Post-Order (RPO) over CFG blocks so every dominating block (including
    // `pat_v_ok` enum/tuple destructuring blocks) is lowered BEFORE blocks that consume its
    // `MirVal`s or local slots, while preserving original `LoweredBlockId` indices.
    let rpo_indices: Vec<usize> = {
        let mut visited = vec![false; mf.blocks.len()];
        let mut post = Vec::with_capacity(mf.blocks.len());
        fn dfs_post(
            idx: usize,
            blocks: &[BasicBlock],
            id_to_idx: &BTreeMap<taut_mir::BlockId, usize>,
            visited: &mut [bool],
            post: &mut Vec<usize>,
        ) {
            if idx >= blocks.len() || visited[idx] {
                return;
            }
            visited[idx] = true;
            let succs: Vec<taut_mir::BlockId> = match &blocks[idx].term {
                MirTerminator::Jump { target, .. } => vec![*target],
                MirTerminator::Branch {
                    then_bb, else_bb, ..
                } => vec![*then_bb, *else_bb],
                MirTerminator::Return(_) | MirTerminator::Unreachable => Vec::new(),
            };
            for s in succs {
                if let Some(&sidx) = id_to_idx.get(&s) {
                    dfs_post(sidx, blocks, id_to_idx, visited, post);
                }
            }
            post.push(idx);
        }
        let id_to_idx: BTreeMap<taut_mir::BlockId, usize> = mf
            .blocks
            .iter()
            .enumerate()
            .map(|(i, bb)| (bb.id, i))
            .collect();
        dfs_post(0, &mf.blocks, &id_to_idx, &mut visited, &mut post);
        post.reverse();
        for i in 0..mf.blocks.len() {
            if !visited[i] {
                post.push(i);
            }
        }
        post
    };

    // Lower each basic block in RPO order, placing results at their canonical `LoweredBlockId` index.
    let mut lowered_blocks_opt: Vec<Option<LoweredBlock>> = vec![None; mf.blocks.len()];
    // Track actual lowered edge argument types targeting each block parameter (for refining `MirType::Any` merge params).
    let mut incoming_param_tys: BTreeMap<(LoweredBlockId, usize), LoweredType> = BTreeMap::new();
    for bb_idx in rpo_indices {
        let bb = &mf.blocks[bb_idx];
        let lbid = bb_id_map[&bb.id];
        let mut lparams = bb_params_map[&bb.id].clone();
        if bb_idx > 0 {
            for (pidx, bp) in bb.params.iter().enumerate() {
                if matches!(bp.ty, MirType::Any) {
                    if let Some(&refined_ty) = incoming_param_tys.get(&(lbid, pidx)) {
                        lparams[pidx].ty = refined_ty;
                        b.val_types.insert(lparams[pidx].val, refined_ty);
                    }
                }
            }
        }
        let mut insts: Vec<LoweredInst> = Vec::new();
        // Track owned RcPtr SSA values produced in this block (excluding entry borrowed params).
        let mut owned_rc_vals: Vec<LoweredVal> = Vec::new();
        if bb_idx == 0 {
            // Entry block: copy function parameters into slots 0..N (with RcInc for RcPtr params
            // so callee owns its slot copy while caller keeps ownership of the argument).
            for (pidx, (_, pty)) in lowered_params.iter().enumerate() {
                let pv = lparams[pidx].val;
                if pty.is_rc() {
                    insts.push(LoweredInst::RcInc { val: pv });
                }
                insts.push(LoweredInst::StoreSlot {
                    slot: pidx,
                    val: pv,
                    ty: *pty,
                });
            }
        } else {
            // Non-entry block parameters of type RcPtr transfer ownership from predecessor edge.
            for bp in &lparams {
                if bp.ty.is_rc() {
                    owned_rc_vals.push(bp.val);
                }
            }
        }

        lower_block_body(
            bb,
            &mut b,
            &stack_mir_vals,
            &mut insts,
            &mut owned_rc_vals,
        )?;

        // Build terminator (mapping edge args) and insert Perceus RC cleanup!
        let mut term = match &bb.term {
            MirTerminator::Jump { target, args } => {
                let tbid = *bb_id_map
                    .get(target)
                    .ok_or_else(|| format!("missing target block {:?}", target))?;
                let mut largs = Vec::with_capacity(args.len());
                for a in args {
                    largs.push(b.map_mir_val(*a)?);
                }
                LoweredTerminator::Jump {
                    target: tbid,
                    args: largs,
                }
            }
            MirTerminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let lcond = b.map_mir_val(*cond)?;
                let ltbb = *bb_id_map
                    .get(then_bb)
                    .ok_or_else(|| format!("missing then block {:?}", then_bb))?;
                let lebb = *bb_id_map
                    .get(else_bb)
                    .ok_or_else(|| format!("missing else block {:?}", else_bb))?;
                let mut ltargs = Vec::with_capacity(then_args.len());
                for a in then_args {
                    ltargs.push(b.map_mir_val(*a)?);
                }
                let mut leargs = Vec::with_capacity(else_args.len());
                for a in else_args {
                    leargs.push(b.map_mir_val(*a)?);
                }
                LoweredTerminator::Branch {
                    cond: lcond,
                    then_bb: ltbb,
                    then_args: ltargs,
                    else_bb: lebb,
                    else_args: leargs,
                }
            }
            MirTerminator::Return(opt_v) => {
                let lv = match opt_v {
                    Some(v) => Some(b.map_mir_val(*v)?),
                    None => None,
                };
                LoweredTerminator::Return(lv)
            }
            MirTerminator::Unreachable => LoweredTerminator::Unreachable,
        };

        // Record concrete outgoing edge argument types to refine downstream `MirType::Any` merge params.
        let mut record_edge = |target_id: LoweredBlockId, args: &[LoweredVal]| {
            for (k, a) in args.iter().enumerate() {
                if let Some(&aty) = b.val_types.get(a) {
                    incoming_param_tys.entry((target_id, k)).or_insert(aty);
                }
            }
        };
        match &term {
            LoweredTerminator::Jump { target, args } => record_edge(*target, args),
            LoweredTerminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                record_edge(*then_bb, then_args);
                record_edge(*else_bb, else_args);
            }
            LoweredTerminator::Return(_) | LoweredTerminator::Unreachable => {}
        }

        // Insert exact Perceus RC temporary cleanup (consuming vs non-consuming uses) +
        // Return slot cleanup!
        finalize_block_perceus_rc(&mut b, &mut insts, &mut term, &owned_rc_vals);

        lowered_blocks_opt[bb_idx] = Some(LoweredBlock {
            id: lbid,
            label: bb.label.clone(),
            params: lparams,
            insts,
            term,
        });
    }

    let lowered_blocks: Vec<LoweredBlock> = lowered_blocks_opt
        .into_iter()
        .map(|o| o.expect("all MIR blocks lowered in RPO"))
        .collect();

    Ok(LoweredFn {
        name: mf.name.clone(),
        params: lowered_params,
        ret_ty,
        slots: b.slots,
        blocks: lowered_blocks,
        stats: b.stats,
    })
}

fn lower_block_body(
    bb: &BasicBlock,
    b: &mut LowerFnBuilder<'_>,
    stack_mir_vals: &BTreeSet<MirVal>,
    insts: &mut Vec<LoweredInst>,
    owned_rc_vals: &mut Vec<LoweredVal>,
) -> Result<(), String> {
    for inst in &bb.insts {
        match inst {
            MirInst::ConstInt { dst, val } => {
                let lv = b.fresh_val(LoweredType::I64);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::ConstI64 { dst: lv, val: *val });
            }
            MirInst::ConstBool { dst, val } => {
                let lv = b.fresh_val(LoweredType::Bool);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::ConstBool { dst: lv, val: *val });
            }
            MirInst::ConstFloat { dst, val } => {
                let lv = b.fresh_val(LoweredType::F64);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::ConstF64 { dst: lv, val: *val });
            }
            MirInst::ConstUnit { dst } => {
                let lv = b.fresh_val(LoweredType::Unit);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::ConstUnit { dst: lv });
            }
            MirInst::LoadLocal {
                dst,
                name,
                ty,
                is_last_use_move,
                span_start,
            } => {
                let default_ty = mir_ty_to_lowered(*ty)?;
                let slot = b.ensure_slot(name, default_ty);
                let sty = b.slots[slot].ty;
                let lv = b.fresh_val(sty);
                b.val_map.insert(*dst, lv);
                if let Some(rn) = b.slot_record.get(name).cloned() {
                    b.val_record.insert(lv, rn);
                }
                if let Some(en) = b.slot_enum.get(name).cloned() {
                    b.val_enum.insert(lv, en);
                }
                if let Some(te) = b.slot_tuple_elems.get(name).cloned() {
                    b.val_tuple_elems.insert(lv, te);
                }
                if let Some(tn) = b.slot_tuple_elem_noms.get(name).cloned() {
                    b.val_tuple_elem_noms.insert(lv, tn);
                }
                if b.stack_promoted_slots.contains(&slot) {
                    b.stack_promoted_vals.insert(lv);
                    insts.push(LoweredInst::LoadSlot {
                        dst: lv,
                        slot,
                        ty: sty,
                    });
                } else if sty.is_rc() {
                    let is_move = (*is_last_use_move
                        || b.ownership.is_last_use_move(&b.mf.name, *span_start))
                        && !b.loop_slots.contains(&slot);
                    if is_move {
                        insts.push(LoweredInst::MoveSlot {
                            dst: lv,
                            slot,
                            ty: sty,
                        });
                        b.stats.rc_elided_moves += 1;
                    } else {
                        insts.push(LoweredInst::LoadSlot {
                            dst: lv,
                            slot,
                            ty: sty,
                        });
                        insts.push(LoweredInst::RcInc { val: lv });
                    }
                    owned_rc_vals.push(lv);
                } else {
                    insts.push(LoweredInst::LoadSlot {
                        dst: lv,
                        slot,
                        ty: sty,
                    });
                }
            }
            MirInst::StoreLocal { name, val } => {
                let lval = b.map_mir_val(*val)?;
                let vty = b.val_types[&lval];
                let slot = b.ensure_slot(name, vty);
                let sty = b.slots[slot].ty;
                if let Some(rn) = b.val_record.get(&lval).cloned() {
                    b.slot_record.insert(name.clone(), rn);
                }
                if let Some(en) = b.val_enum.get(&lval).cloned() {
                    b.slot_enum.insert(name.clone(), en);
                }
                if let Some(te) = b.val_tuple_elems.get(&lval).cloned() {
                    b.slot_tuple_elems.insert(name.clone(), te);
                }
                if let Some(tn) = b.val_tuple_elem_noms.get(&lval).cloned() {
                    b.slot_tuple_elem_noms.insert(name.clone(), tn);
                }
                if sty.is_rc() {
                    let old = b.fresh_val(LoweredType::RcPtr);
                    insts.push(LoweredInst::LoadSlot {
                        dst: old,
                        slot,
                        ty: LoweredType::RcPtr,
                    });
                    insts.push(LoweredInst::StoreSlot {
                        slot,
                        val: lval,
                        ty: sty,
                    });
                    insts.push(LoweredInst::RcDec { val: old });
                } else {
                    insts.push(LoweredInst::StoreSlot {
                        slot,
                        val: lval,
                        ty: sty,
                    });
                }
            }
            MirInst::UnaryOp {
                dst,
                op,
                operand,
                ty,
            } => {
                let lop = b.map_mir_val(*operand)?;
                let oty = b.val_types[&lop];
                let rty = mir_ty_to_lowered(*ty)?;
                let uop = match (oty, op.as_str()) {
                    (LoweredType::I64, "-" | "Neg") => LoweredUnaryOp::NegI64,
                    (LoweredType::F64, "-" | "Neg") => LoweredUnaryOp::NegF64,
                    (LoweredType::Bool, "!" | "Not") => LoweredUnaryOp::NotBool,
                    (LoweredType::I64, "~" | "BitNot") => LoweredUnaryOp::BitNotI64,
                    _ => return Err(format!("unsupported unary op `{}` on {:?}", op, oty)),
                };
                let lv = b.fresh_val(rty);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::Unary {
                    dst: lv,
                    op: uop,
                    operand: lop,
                    ty: rty,
                });
            }
            MirInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                proved_no_overflow,
                ..
            } => {
                let ll = b.map_mir_val(*lhs)?;
                let lr = b.map_mir_val(*rhs)?;
                let lty = b.val_types[&ll];
                let bop = LowerFnBuilder::map_binop(op, lty)?;
                let rty = bop.result_type();
                let lv = b.fresh_val(rty);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::Binary {
                    dst: lv,
                    op: bop,
                    lhs: ll,
                    rhs: lr,
                    ty: rty,
                    proved_no_overflow: *proved_no_overflow,
                });
            }
            MirInst::CastInt {
                dst,
                operand,
                bits,
                signed,
            } => {
                let lop = b.map_mir_val(*operand)?;
                let lv = b.fresh_val(LoweredType::I64);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::CastInt {
                    dst: lv,
                    operand: lop,
                    bits: *bits,
                    signed: *signed,
                });
            }
            MirInst::AllocRecord {
                dst,
                record,
                fields,
                ..
            } => {
                let rec = b.resolve_record_layout(record)?;
                let stack_promoted = stack_mir_vals.contains(dst);
                let alloc_ty = if stack_promoted {
                    b.stats.stack_promoted_allocs += 1;
                    LoweredType::StackPtr
                } else {
                    LoweredType::RcPtr
                };
                let lv = b.fresh_val(alloc_ty);
                b.val_map.insert(*dst, lv);
                b.val_record.insert(lv, record.clone());
                if stack_promoted {
                    b.stack_promoted_vals.insert(lv);
                } else {
                    owned_rc_vals.push(lv);
                }
                insts.push(LoweredInst::AllocObj {
                    dst: lv,
                    tag: rec.tag,
                    field_count: rec.fields.len(),
                    rc_mask: rec.rc_mask,
                    stack_promoted,
                });
                for (fname, fval) in fields {
                    let fidx = rec
                        .fields
                        .iter()
                        .position(|f| f.name == *fname)
                        .ok_or_else(|| format!("unknown field `{}.{}`", record, fname))?;
                    let lfval = b.map_mir_val(*fval)?;
                    insts.push(LoweredInst::InitObjField {
                        obj: lv,
                        field_idx: fidx,
                        val: lfval,
                        stack_promoted,
                    });
                }
            }
            MirInst::AllocEnum {
                dst,
                enum_name,
                variant,
                fields,
            } => {
                let qkey = format!("{}.{}", enum_name, variant);
                let tag = b
                    .layouts
                    .enum_tags
                    .get(&qkey)
                    .or_else(|| b.layouts.enum_tags.get(variant))
                    .copied()
                    .ok_or_else(|| format!("unknown enum variant tag `{}`", qkey))?;
                let mut rc_mask: u64 = 0;
                if let Some(ev) = b
                    .layouts
                    .enum_variants
                    .get(&qkey)
                    .or_else(|| b.layouts.enum_variants.get(variant))
                {
                    if ev.payload_tys.len() > 64 {
                        return Err("enum payload > 64 fields outside unified SSA subset".into());
                    }
                    for (i, pty) in ev.payload_tys.iter().enumerate() {
                        if type_expr_to_lowered(pty, b.layouts)?.is_rc() {
                            rc_mask |= 1u64 << i;
                        }
                    }
                }
                let lv = b.fresh_val(LoweredType::RcPtr);
                b.val_map.insert(*dst, lv);
                b.val_enum.insert(lv, enum_name.clone());
                owned_rc_vals.push(lv);
                insts.push(LoweredInst::AllocObj {
                    dst: lv,
                    tag,
                    field_count: fields.len(),
                    rc_mask: rc_mask as i64,
                    stack_promoted: false,
                });
                for (fidx, fval) in fields.iter().enumerate() {
                    let lfval = b.map_mir_val(*fval)?;
                    insts.push(LoweredInst::InitObjField {
                        obj: lv,
                        field_idx: fidx,
                        val: lfval,
                        stack_promoted: false,
                    });
                }
            }
            MirInst::EnumTagEq {
                dst,
                target,
                variant,
            } => {
                let ltarget = b.map_mir_val(*target)?;
                let stack_promoted = b.stack_promoted_vals.contains(&ltarget);
                let ename = b.val_enum.get(&ltarget).cloned();
                let tag = ename
                    .as_ref()
                    .and_then(|en| b.layouts.enum_tags.get(&format!("{}.{}", en, variant)))
                    .or_else(|| b.layouts.enum_tags.get(variant))
                    .copied()
                    .ok_or_else(|| format!("unknown enum variant tag `{}`", variant))?;
                let tag_v = b.fresh_val(LoweredType::I64);
                let ctag_v = b.fresh_val(LoweredType::I64);
                let lv = b.fresh_val(LoweredType::Bool);
                b.val_map.insert(*dst, lv);
                insts.push(LoweredInst::LoadObjTag {
                    dst: tag_v,
                    obj: ltarget,
                    stack_promoted,
                });
                insts.push(LoweredInst::ConstI64 {
                    dst: ctag_v,
                    val: tag,
                });
                insts.push(LoweredInst::Binary {
                    dst: lv,
                    op: LoweredBinOp::EqI64,
                    lhs: tag_v,
                    rhs: ctag_v,
                    ty: LoweredType::Bool,
                    proved_no_overflow: true,
                });
            }
            MirInst::EnumFieldLoad {
                dst,
                target,
                index,
                ty,
            } => {
                let ltarget = b.map_mir_val(*target)?;
                let stack_promoted = b.stack_promoted_vals.contains(&ltarget);
                let ename = b.val_enum.get(&ltarget).cloned();
                let active_variant = b.block_enum_variant.get(&bb.id).cloned();
                let payload_ty_expr: Option<TypeExpr> = active_variant
                    .as_ref()
                    .and_then(|v| {
                        ename
                            .as_ref()
                            .and_then(|en| b.layouts.enum_variants.get(&format!("{}.{}", en, v)))
                            .or_else(|| b.layouts.enum_variants.get(v))
                    })
                    .and_then(|ev| ev.payload_tys.get(*index).cloned());
                let fty = if let Some(ref pte) = payload_ty_expr {
                    type_expr_to_lowered(pte, b.layouts)?
                } else {
                    mir_ty_to_lowered(*ty)?
                };
                let lv = b.fresh_val(fty);
                b.val_map.insert(*dst, lv);
                if let Some(ref pte) = payload_ty_expr {
                    let phead = resolve_type_name(pte, b.layouts);
                    if b.layouts.records.contains_key(&phead) {
                        b.val_record.insert(lv, phead);
                    } else if b.layouts.enum_names.contains(&phead) {
                        b.val_enum.insert(lv, phead);
                    }
                }
                insts.push(LoweredInst::LoadObjField {
                    dst: lv,
                    obj: ltarget,
                    field_idx: *index,
                    ty: fty,
                    stack_promoted,
                });
                if fty.is_rc() {
                    insts.push(LoweredInst::RcInc { val: lv });
                    owned_rc_vals.push(lv);
                }
            }
            MirInst::FieldLoad {
                dst, target, field, ..
            } => {
                let ltarget = b.map_mir_val(*target)?;
                let stack_promoted = b.stack_promoted_vals.contains(&ltarget);
                let rname = b
                    .val_record
                    .get(&ltarget)
                    .cloned()
                    .ok_or_else(|| format!("cannot determine record layout for field `.{}`", field))?;
                let rec = b.resolve_record_layout(&rname)?;
                let (fidx, fl) = rec
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, f)| f.name == *field)
                    .ok_or_else(|| format!("unknown field `{}.{}`", rname, field))?;
                let fty = type_expr_to_lowered(&fl.ty, b.layouts)?;
                let lv = b.fresh_val(fty);
                b.val_map.insert(*dst, lv);
                let fhead = resolve_type_name(&fl.ty, b.layouts);
                if b.layouts.records.contains_key(&fhead) {
                    b.val_record.insert(lv, fhead);
                } else if b.layouts.enum_names.contains(&fhead) {
                    b.val_enum.insert(lv, fhead);
                }
                insts.push(LoweredInst::LoadObjField {
                    dst: lv,
                    obj: ltarget,
                    field_idx: fidx,
                    ty: fty,
                    stack_promoted,
                });
                if fty.is_rc() {
                    insts.push(LoweredInst::RcInc { val: lv });
                    owned_rc_vals.push(lv);
                }
            }
            MirInst::FieldStore {
                dst,
                target,
                field,
                val,
            } => {
                let ltarget = b.map_mir_val(*target)?;
                let lval = b.map_mir_val(*val)?;
                let stack_promoted = b.stack_promoted_vals.contains(&ltarget);
                let rname = b
                    .val_record
                    .get(&ltarget)
                    .cloned()
                    .ok_or_else(|| format!("cannot determine record layout for store `.{}`", field))?;
                let rec = b.resolve_record_layout(&rname)?;
                let fidx = rec
                    .fields
                    .iter()
                    .position(|f| f.name == *field)
                    .ok_or_else(|| format!("unknown field `{}.{}`", rname, field))?;
                let dty = if stack_promoted {
                    LoweredType::StackPtr
                } else {
                    LoweredType::RcPtr
                };
                let lv = b.fresh_val(dty);
                b.val_map.insert(*dst, lv);
                b.val_record.insert(lv, rname);
                if stack_promoted {
                    b.stack_promoted_vals.insert(lv);
                } else {
                    owned_rc_vals.push(lv);
                }
                insts.push(LoweredInst::StoreObjFieldCow {
                    dst: lv,
                    obj: ltarget,
                    field_idx: fidx,
                    val: lval,
                    field_count: rec.fields.len(),
                    tag: rec.tag,
                    rc_mask: rec.rc_mask,
                    stack_promoted,
                });
            }
            MirInst::AllocTuple { dst, elems } => {
                if elems.len() > 64 {
                    return Err("tuple > 64 elements outside unified SSA subset".into());
                }
                let mut lelems = Vec::with_capacity(elems.len());
                let mut elem_tys = Vec::with_capacity(elems.len());
                let mut elem_noms = Vec::with_capacity(elems.len());
                let mut rc_mask: u64 = 0;
                for (i, e) in elems.iter().enumerate() {
                    let le = b.map_mir_val(*e)?;
                    let ety = b.val_types[&le];
                    if ety.is_rc() {
                        rc_mask |= 1u64 << i;
                    }
                    let nom = if let Some(rn) = b.val_record.get(&le) {
                        Some((rn.clone(), false))
                    } else if let Some(en) = b.val_enum.get(&le) {
                        Some((en.clone(), true))
                    } else {
                        None
                    };
                    lelems.push(le);
                    elem_tys.push(ety);
                    elem_noms.push(nom);
                }
                let lv = b.fresh_val(LoweredType::RcPtr);
                b.val_map.insert(*dst, lv);
                b.val_tuple_elems.insert(lv, elem_tys);
                b.val_tuple_elem_noms.insert(lv, elem_noms);
                owned_rc_vals.push(lv);
                insts.push(LoweredInst::AllocObj {
                    dst: lv,
                    tag: TAG_TUPLE,
                    field_count: lelems.len(),
                    rc_mask: rc_mask as i64,
                    stack_promoted: false,
                });
                for (fidx, lfval) in lelems.into_iter().enumerate() {
                    insts.push(LoweredInst::InitObjField {
                        obj: lv,
                        field_idx: fidx,
                        val: lfval,
                        stack_promoted: false,
                    });
                }
            }
            MirInst::TupleLoad {
                dst,
                target,
                index,
                ty,
            } => {
                let ltarget = b.map_mir_val(*target)?;
                let stack_promoted = b.stack_promoted_vals.contains(&ltarget);
                let fty = b
                    .val_tuple_elems
                    .get(&ltarget)
                    .and_then(|v| v.get(*index).copied())
                    .unwrap_or(mir_ty_to_lowered(*ty)?);
                let lv = b.fresh_val(fty);
                b.val_map.insert(*dst, lv);
                if let Some(Some((nom, is_enum))) = b
                    .val_tuple_elem_noms
                    .get(&ltarget)
                    .and_then(|v| v.get(*index))
                    .cloned()
                {
                    if is_enum {
                        b.val_enum.insert(lv, nom);
                    } else {
                        b.val_record.insert(lv, nom);
                    }
                }
                insts.push(LoweredInst::LoadObjField {
                    dst: lv,
                    obj: ltarget,
                    field_idx: *index,
                    ty: fty,
                    stack_promoted,
                });
                if fty.is_rc() {
                    insts.push(LoweredInst::RcInc { val: lv });
                    owned_rc_vals.push(lv);
                }
            }
            MirInst::Call {
                dst, callee, args, ..
            } => {
                let Some((_, sig_ret)) = b.fn_sigs.get(callee) else {
                    return Err(format!("call to non-user/builtin callee `{}`", callee));
                };
                let rty = match sig_ret {
                    Some(rt) => type_expr_to_lowered(rt, b.layouts)?,
                    None => LoweredType::Unit,
                };
                let mut largs = Vec::with_capacity(args.len());
                for a in args {
                    largs.push(b.map_mir_val(*a)?);
                }
                let lv = b.fresh_val(rty);
                b.val_map.insert(*dst, lv);
                if let Some(TypeExpr::Tuple(elems, _)) = sig_ret {
                    let mut etys = Vec::with_capacity(elems.len());
                    let mut enoms = Vec::with_capacity(elems.len());
                    for e in elems {
                        etys.push(type_expr_to_lowered(e, b.layouts)?);
                        let eh = resolve_type_name(e, b.layouts);
                        if b.layouts.records.contains_key(&eh) {
                            enoms.push(Some((eh, false)));
                        } else if b.layouts.enum_names.contains(&eh) {
                            enoms.push(Some((eh, true)));
                        } else {
                            enoms.push(None);
                        }
                    }
                    b.val_tuple_elems.insert(lv, etys);
                    b.val_tuple_elem_noms.insert(lv, enoms);
                }
                if let Some(rt) = sig_ret {
                    let head = resolve_type_name(rt, b.layouts);
                    if b.layouts.records.contains_key(&head) {
                        b.val_record.insert(lv, head);
                    } else if b.layouts.enum_names.contains(&head) {
                        b.val_enum.insert(lv, head);
                    }
                }
                if rty.is_rc() {
                    owned_rc_vals.push(lv);
                }
                insts.push(LoweredInst::Call {
                    dst: lv,
                    callee: callee.clone(),
                    args: largs,
                    ret_ty: rty,
                });
            }
            MirInst::Unsupported { dst, reason }
                if reason == "non-exhaustive match fallthrough" =>
            {
                let mut target_ty = LoweredType::I64;
                if let MirTerminator::Jump { target, args } = &bb.term {
                    if let Some(pos) = args.iter().position(|a| a == dst) {
                        if let Some(tbb) = b.mf.blocks.get(target.0 as usize) {
                            if let Some(bp) = tbb.params.get(pos) {
                                if !matches!(bp.ty, MirType::Any) {
                                    if let Ok(lt) = mir_ty_to_lowered(bp.ty) {
                                        target_ty = lt;
                                    }
                                }
                            }
                        }
                    }
                }
                let lv = b.fresh_val(target_ty);
                b.val_map.insert(*dst, lv);
                match target_ty {
                    LoweredType::Bool => insts.push(LoweredInst::ConstBool { dst: lv, val: false }),
                    LoweredType::F64 => insts.push(LoweredInst::ConstF64 { dst: lv, val: 0.0 }),
                    LoweredType::Unit => insts.push(LoweredInst::ConstUnit { dst: lv }),
                    _ => insts.push(LoweredInst::ConstI64 { dst: lv, val: 0 }),
                }
            }
            MirInst::RcMove { .. } => {}
            _ => return Err(format!("unsupported MIR instruction {:?}", inst)),
        }
    }
    Ok(())
}

/// Inserts exact Perceus `RcInc` (when an owned `RcPtr` value is consumed more than once or used
/// after being consumed) and `RcDec` (immediately after the last non-consuming use of an owned
/// `RcPtr` temporary, and for all RC slots prior to `Return`).
fn finalize_block_perceus_rc(
    b: &mut LowerFnBuilder<'_>,
    insts: &mut Vec<LoweredInst>,
    term: &mut LoweredTerminator,
    owned_rc_vals: &[LoweredVal],
) {
    let owned_set: BTreeSet<LoweredVal> = owned_rc_vals.iter().copied().collect();
    if !owned_set.is_empty() {
        // Count total uses (insts + terminator) and find last use index per owned RcPtr.
        // Index `insts.len()` represents the terminator.
        let term_idx = insts.len();
        let mut last_use: BTreeMap<LoweredVal, usize> = BTreeMap::new();
        for (idx, inst) in insts.iter().enumerate() {
            for u in inst.used_vals() {
                if owned_set.contains(&u) {
                    last_use.insert(u, idx);
                }
            }
        }
        let term_vals: Vec<LoweredVal> = match term {
            LoweredTerminator::Jump { args, .. } => args.clone(),
            LoweredTerminator::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                let mut v = vec![*cond];
                v.extend(then_args.iter().copied());
                v.extend(else_args.iter().copied());
                v
            }
            LoweredTerminator::Return(Some(v)) => vec![*v],
            LoweredTerminator::Return(None) | LoweredTerminator::Unreachable => Vec::new(),
        };
        for u in &term_vals {
            if owned_set.contains(u) {
                last_use.insert(*u, term_idx);
            }
        }

        // Track remaining ownership of each owned RcPtr as we walk instructions.
        let mut alive: BTreeSet<LoweredVal> = BTreeSet::new();
        let mut new_insts: Vec<LoweredInst> = Vec::with_capacity(insts.len() + owned_set.len() * 2);

        // Block-param owned values are alive at block entry.
        for &v in owned_rc_vals {
            if !insts
                .iter()
                .any(|i| i.defined_val().is_some_and(|(dv, _)| dv == v))
            {
                alive.insert(v);
            }
        }

        let mut pending_drops_after_next_inc: Vec<LoweredVal> = Vec::new();
        for (idx, inst) in insts.iter().enumerate() {
            // Check consuming operands of this instruction.
            let consumed_ops: Vec<LoweredVal> = match inst {
                LoweredInst::StoreSlot { val, ty, .. } if ty.is_rc() => vec![*val],
                LoweredInst::InitObjField { val, .. }
                    if b.val_types.get(val).is_some_and(|t| t.is_rc()) =>
                {
                    vec![*val]
                }
                LoweredInst::StoreObjFieldCow {
                    obj,
                    val,
                    stack_promoted,
                    ..
                } => {
                    let mut c = Vec::new();
                    if !*stack_promoted && b.val_types.get(obj).is_some_and(|t| t.is_rc()) {
                        c.push(*obj);
                    }
                    if b.val_types.get(val).is_some_and(|t| t.is_rc()) {
                        c.push(*val);
                    }
                    c
                }
                _ => Vec::new(),
            };

            for cv in &consumed_ops {
                if owned_set.contains(cv) {
                    let used_later = last_use.get(cv).copied().unwrap_or(0) > idx;
                    if used_later || !alive.contains(cv) {
                        new_insts.push(LoweredInst::RcInc { val: *cv });
                    } else {
                        alive.remove(cv);
                    }
                }
            }

            new_insts.push(inst.clone());

            // Flush any parent drops deferred across a child `LoadObjField` + `RcInc(child)` pair!
            if !pending_drops_after_next_inc.is_empty() {
                for dv in std::mem::take(&mut pending_drops_after_next_inc) {
                    new_insts.push(LoweredInst::RcDec { val: dv });
                    alive.remove(&dv);
                }
            }

            if let Some((dv, dty)) = inst.defined_val() {
                if dty.is_rc() && owned_set.contains(&dv) {
                    alive.insert(dv);
                    // If never used anywhere, drop immediately!
                    if !last_use.contains_key(&dv) {
                        new_insts.push(LoweredInst::RcDec { val: dv });
                        alive.remove(&dv);
                    }
                }
            }

            // Release any still-alive owned RcPtr whose LAST use was this non-consuming instruction.
            // If this instruction is `LoadObjField` of an RC child followed immediately by `RcInc(dst)`,
            // defer the parent `RcDec` until right AFTER `RcInc(dst)` so the child is retained first!
            let defer_parent_drop = matches!(inst, LoweredInst::LoadObjField { dst, ty, .. }
                if ty.is_rc()
                    && matches!(insts.get(idx + 1), Some(LoweredInst::RcInc { val }) if val == dst));

            let mut to_drop: Vec<LoweredVal> = Vec::new();
            for u in inst.used_vals() {
                if alive.contains(&u) && last_use.get(&u).copied() == Some(idx) {
                    to_drop.push(u);
                }
            }
            to_drop.sort();
            to_drop.dedup();
            if defer_parent_drop {
                pending_drops_after_next_inc.extend(to_drop);
            } else {
                for dv in to_drop {
                    new_insts.push(LoweredInst::RcDec { val: dv });
                    alive.remove(&dv);
                }
            }
        }
        for dv in pending_drops_after_next_inc {
            new_insts.push(LoweredInst::RcDec { val: dv });
            alive.remove(&dv);
        }

        // Terminator consuming operands (Return / Jump args / Branch args).
        let term_consumed: Vec<LoweredVal> = match term {
            LoweredTerminator::Return(Some(v)) if owned_set.contains(v) => vec![*v],
            LoweredTerminator::Jump { args, .. } => args
                .iter()
                .copied()
                .filter(|v| owned_set.contains(v))
                .collect(),
            LoweredTerminator::Branch {
                then_args,
                else_args,
                ..
            } => {
                // Only count each value once across mutually exclusive branch edges.
                let mut s: BTreeSet<LoweredVal> = BTreeSet::new();
                for v in then_args.iter().chain(else_args.iter()) {
                    if owned_set.contains(v) {
                        s.insert(*v);
                    }
                }
                s.into_iter().collect()
            }
            _ => Vec::new(),
        };
        let mut seen_tc = BTreeSet::new();
        for cv in term_consumed {
            if !seen_tc.insert(cv) || !alive.contains(&cv) {
                new_insts.push(LoweredInst::RcInc { val: cv });
            } else {
                alive.remove(&cv);
            }
        }
        // Drop any remaining alive owned temps before terminator.
        for dv in alive {
            new_insts.push(LoweredInst::RcDec { val: dv });
        }
        *insts = new_insts;
    }

    // Prior to Return, release all RC local slots (ret_val is already an owned SSA value).
    if matches!(term, LoweredTerminator::Return(_)) {
        let rc_slots: Vec<usize> = b
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_rc)
            .map(|(i, _)| i)
            .collect();
        for sidx in rc_slots {
            let tmp = b.fresh_val(LoweredType::RcPtr);
            insts.push(LoweredInst::LoadSlot {
                dst: tmp,
                slot: sidx,
                ty: LoweredType::RcPtr,
            });
            insts.push(LoweredInst::RcDec { val: tmp });
        }
    }
}

/// Runs shared backend-agnostic optimization passes on a lowered SSA function:
/// 1. Adjacent `RcInc(v)` + `RcDec(v)` cancellation
/// 2. FIP drop-reuse pairing (`RcDec(old)` + `AllocObj` -> `AllocReuseObj`)
/// 3. Constant folding & pure-instruction DCE
pub fn run_shared_opt_passes(f: &mut LoweredFn) {
    pass_rc_pair_elision(f);
    pass_fip_drop_reuse(f);
    pass_const_fold_and_dce(f);
}

fn pass_rc_pair_elision(f: &mut LoweredFn) {
    for bb in &mut f.blocks {
        let mut out = Vec::with_capacity(bb.insts.len());
        let mut i = 0;
        while i < bb.insts.len() {
            if i + 1 < bb.insts.len() {
                if let (
                    LoweredInst::RcInc { val: v1 },
                    LoweredInst::RcDec { val: v2 },
                ) = (&bb.insts[i], &bb.insts[i + 1])
                {
                    if v1 == v2 {
                        f.stats.rc_elided_moves += 1;
                        i += 2;
                        continue;
                    }
                }
            }
            out.push(bb.insts[i].clone());
            i += 1;
        }
        bb.insts = out;
    }
}

/// Pairs an `RcDec(old)` with a subsequent heap `AllocObj` in the same basic block
/// (when `old` is not used between them and no calls/RC drops intervene) into
/// `AllocReuseObj { dst, reuse_from: old, tag, field_count, rc_mask }`, enabling zero-malloc
/// Functional-In-Place reuse across BOTH Cranelift JIT and LLVM AOT.
fn pass_fip_drop_reuse(f: &mut LoweredFn) {
    for bb in &mut f.blocks {
        let mut i = 0;
        while i < bb.insts.len() {
            let dec_val = match &bb.insts[i] {
                LoweredInst::RcDec { val } => *val,
                _ => {
                    i += 1;
                    continue;
                }
            };
            // Scan forward within a small window of pure/load/const ops for a heap AllocObj.
            let mut matched_alloc: Option<usize> = None;
            for j in (i + 1)..bb.insts.len() {
                if bb.insts[j].used_vals().contains(&dec_val) {
                    break;
                }
                match &bb.insts[j] {
                    LoweredInst::AllocObj {
                        stack_promoted: false,
                        ..
                    } => {
                        matched_alloc = Some(j);
                        break;
                    }
                    LoweredInst::ConstI64 { .. }
                    | LoweredInst::ConstBool { .. }
                    | LoweredInst::ConstF64 { .. }
                    | LoweredInst::ConstUnit { .. }
                    | LoweredInst::Unary { .. }
                    | LoweredInst::Binary { .. }
                    | LoweredInst::CastInt { .. }
                    | LoweredInst::LoadSlot { .. }
                    | LoweredInst::LoadObjField { .. }
                    | LoweredInst::LoadObjTag { .. } => {}
                    _ => break,
                }
            }
            if let Some(alloc_idx) = matched_alloc {
                if let LoweredInst::AllocObj {
                    dst,
                    tag,
                    field_count,
                    rc_mask,
                    stack_promoted: false,
                } = bb.insts[alloc_idx]
                {
                    bb.insts[alloc_idx] = LoweredInst::AllocReuseObj {
                        dst,
                        reuse_from: dec_val,
                        tag,
                        field_count,
                        rc_mask,
                    };
                    bb.insts.remove(i);
                    f.stats.fip_reuses += 1;
                    continue;
                }
            }
            i += 1;
        }
    }
}

fn pass_const_fold_and_dce(f: &mut LoweredFn) {
    // 1. Intraprocedural constant folding
    let mut const_i64: BTreeMap<LoweredVal, i64> = BTreeMap::new();
    let mut const_bool: BTreeMap<LoweredVal, bool> = BTreeMap::new();
    for bb in &mut f.blocks {
        for inst in &mut bb.insts {
            match inst {
                LoweredInst::ConstI64 { dst, val } => {
                    const_i64.insert(*dst, *val);
                }
                LoweredInst::ConstBool { dst, val } => {
                    const_bool.insert(*dst, *val);
                }
                LoweredInst::Unary {
                    dst,
                    op: LoweredUnaryOp::NegI64,
                    operand,
                    ..
                } => {
                    if let Some(&v) = const_i64.get(operand) {
                        let r = v.wrapping_neg();
                        const_i64.insert(*dst, r);
                        *inst = LoweredInst::ConstI64 { dst: *dst, val: r };
                        f.stats.folded_constants += 1;
                    }
                }
                LoweredInst::Unary {
                    dst,
                    op: LoweredUnaryOp::NotBool,
                    operand,
                    ..
                } => {
                    if let Some(&v) = const_bool.get(operand) {
                        let r = !v;
                        const_bool.insert(*dst, r);
                        *inst = LoweredInst::ConstBool { dst: *dst, val: r };
                        f.stats.folded_constants += 1;
                    }
                }
                LoweredInst::Binary {
                    dst, op, lhs, rhs, ..
                } => {
                    if let (Some(&l), Some(&r)) = (const_i64.get(lhs), const_i64.get(rhs)) {
                        match op {
                            LoweredBinOp::AddI64 => {
                                let v = l.wrapping_add(r);
                                const_i64.insert(*dst, v);
                                *inst = LoweredInst::ConstI64 { dst: *dst, val: v };
                                f.stats.folded_constants += 1;
                            }
                            LoweredBinOp::SubI64 => {
                                let v = l.wrapping_sub(r);
                                const_i64.insert(*dst, v);
                                *inst = LoweredInst::ConstI64 { dst: *dst, val: v };
                                f.stats.folded_constants += 1;
                            }
                            LoweredBinOp::MulI64 => {
                                let v = l.wrapping_mul(r);
                                const_i64.insert(*dst, v);
                                *inst = LoweredInst::ConstI64 { dst: *dst, val: v };
                                f.stats.folded_constants += 1;
                            }
                            LoweredBinOp::EqI64 => {
                                let v = l == r;
                                const_bool.insert(*dst, v);
                                *inst = LoweredInst::ConstBool { dst: *dst, val: v };
                                f.stats.folded_constants += 1;
                            }
                            LoweredBinOp::LtI64 => {
                                let v = l < r;
                                const_bool.insert(*dst, v);
                                *inst = LoweredInst::ConstBool { dst: *dst, val: v };
                                f.stats.folded_constants += 1;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Dead pure-instruction elimination (fixed point)
    loop {
        let mut used: BTreeSet<LoweredVal> = BTreeSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                for u in inst.used_vals() {
                    used.insert(u);
                }
            }
            match &bb.term {
                LoweredTerminator::Jump { args, .. } => {
                    used.extend(args.iter().copied());
                }
                LoweredTerminator::Branch {
                    cond,
                    then_args,
                    else_args,
                    ..
                } => {
                    used.insert(*cond);
                    used.extend(then_args.iter().copied());
                    used.extend(else_args.iter().copied());
                }
                LoweredTerminator::Return(Some(v)) => {
                    used.insert(*v);
                }
                LoweredTerminator::Return(None) | LoweredTerminator::Unreachable => {}
            }
        }
        let mut removed = 0usize;
        for bb in &mut f.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| {
                if !inst.is_pure() {
                    return true;
                }
                match inst.defined_val() {
                    Some((dv, _)) => used.contains(&dv),
                    None => true,
                }
            });
            removed += before - bb.insts.len();
        }
        f.stats.dce_removed += removed;
        if removed == 0 {
            break;
        }
    }
}
