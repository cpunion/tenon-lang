use super::*;

impl<'a> LlvmFnGen<'a> {
    pub(super) fn emit_async_fn(&mut self, f: &FnDecl) -> Result<String, String> {
        let fn_ret_tys: BTreeMap<String, Option<TypeExpr>> = self
            .fn_metas
            .iter()
            .map(|(k, m)| (k.clone(), m.ret_ty.clone()))
            .collect();
        let cfg = crate::async_cfg::build_async_cfg(
            f,
            self.alias_bases,
            self.record_names,
            self.enum_names,
            self.enum_tags,
            &fn_ret_tys,
        );
        let fn_returns_rc = f
            .ret_ty
            .as_ref()
            .is_some_and(|t| self.type_is_rc(t));
        self.fn_returns_rc = fn_returns_rc;
        self.fn_ret_ty = f.ret_ty.clone();
        self.var_types = cfg.var_types.clone();
        self.owned_rc_vars = cfg.rc_vars.clone();
        self.borrowed_rc_vars.clear();
        let sname = sanitize(&f.name);

        let mut ctor_params = Vec::new();
        let mut ctor_body = String::new();
        if !cfg.rc_mask_words.is_empty() {
            let gname = self.intern_rcmask_global(&cfg.rc_mask_words);
            ctor_body.push_str(&format!(
                "  %pp = ptrtoint ptr @taut_fn_{}__poll to i64\n  %bm = ptrtoint ptr @{} to i64\n  %fr = call i64 @taut_async_frame_alloc_overflow(i64 {}, i64 %pp, i64 %bm)\n",
                sname, gname, cfg.total_slots
            ));
        } else {
            ctor_body.push_str(&format!(
                "  %pp = ptrtoint ptr @taut_fn_{}__poll to i64\n  %fr = call i64 @taut_async_frame_alloc(i64 {}, i64 %pp)\n",
                sname, cfg.total_slots
            ));
            if cfg.rc_mask != 0 {
                ctor_body.push_str(&format!(
                    "  call void @__tn_rc_set_rc_mask(i64 %fr, i64 {})\n",
                    cfg.rc_mask as i64
                ));
            }
        }
        for (i, p) in f.params.iter().enumerate() {
            ctor_params.push(format!("i64 %arg_{}", i));
            if cfg.rc_vars.contains(&p.name) {
                ctor_body.push_str(&format!(
                    "  %inc_{} = call i64 @__tn_rc_inc(i64 %arg_{})\n",
                    i, i
                ));
            }
            ctor_body.push_str(&format!(
                "  call void @__tn_slot_set_prim(i64 %fr, i64 {}, i64 %arg_{})\n",
                cfg.frame_slots[&p.name], i
            ));
        }
        ctor_body.push_str("  ret i64 %fr\n");
        let linkage = if self.cross_unit_linkage { "hidden " } else { "internal " };
        let ctor_ir = format!(
            "define {}i64 @taut_fn_{}({}) {{\nentry:\n{}}}\n\n",
            linkage,
            sname,
            ctor_params.join(", "),
            ctor_body
        );

        for (vname, &slot) in &cfg.frame_slots {
            let vp = self.ensure_var_slot(vname);
            let lv = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = call i64 @__tn_slot_get(i64 %frame, i64 {})\n  store i64 {}, ptr {}\n",
                lv, slot, lv, vp
            ));
        }
        let cur_st = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = call i64 @__tn_slot_get(i64 %frame, i64 0)\n", cur_st));

        let mut poll_states: BTreeMap<usize, (i64, String)> = BTreeMap::new();
        let mut next_poll_state = 1i64;
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            if matches!(blk.term, crate::async_cfg::AsyncCfgTerm::Await { .. }) {
                poll_states.insert(bi, (next_poll_state, format!("st_poll_{}", bi)));
                next_poll_state += 1;
            }
        }
        let done_lbl = "st_done".to_string();

        self.code
            .push_str(&format!("  switch i64 {}, label %{} [\n", cur_st, done_lbl));
        self.code.push_str("    i64 0, label %st_bb_0\n");
        for (pstate, plbl) in poll_states.values() {
            self.code
                .push_str(&format!("    i64 {}, label %{}\n", pstate, plbl));
        }
        self.code.push_str("  ]\n");
        self.code.push_str(&format!("{}:\n  ret i64 1\n", done_lbl));

        for (bi, blk) in cfg.blocks.iter().enumerate() {
            self.code.push_str(&format!("st_bb_{}:\n", bi));
            self.terminated = false;
            let sync_blk = Block {
                stmts: blk.stmts.clone(),
                tail: None,
                span: f.span,
            };
            let _ = self.lower_block(&sync_blk, false, None)?;
            if self.terminated {
                continue;
            }
            match &blk.term {
                crate::async_cfg::AsyncCfgTerm::Goto(target) => {
                    self.code.push_str(&format!("  br label %st_bb_{}\n", target));
                }
                crate::async_cfg::AsyncCfgTerm::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let mut ctemps = Vec::new();
                    let cv = self.lower_expr_borrowed(cond, &mut ctemps)?;
                    if !self.terminated {
                        self.flush_temps(&ctemps);
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %st_bb_{}, label %st_bb_{}\n",
                            cmp, cv, cmp, then_bb, else_bb
                        ));
                    }
                }
                crate::async_cfg::AsyncCfgTerm::Await {
                    child_expr,
                    bind_var,
                    next_bb,
                } => {
                    let (pstate, plbl) = &poll_states[&bi];
                    for (vname, &slot) in &cfg.frame_slots {
                        let vp = self.var_ptrs[vname].clone();
                        let lv = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n",
                            lv, vp, slot, lv
                        ));
                    }
                    let cframe = self.lower_expr_owned(child_expr, None)?;
                    if self.terminated {
                        continue;
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_slot_set_prim(i64 %frame, i64 3, i64 {})\n  call void @__tn_slot_set_prim(i64 %frame, i64 0, i64 {})\n  br label %{}\n",
                        cframe, pstate, plbl
                    ));

                    self.code.push_str(&format!("{}:\n", plbl));
                    self.terminated = false;
                    let cf = self.fresh_tmp();
                    let rdy = self.fresh_tmp();
                    let cmp = self.fresh_tmp();
                    let pend_l = self.fresh_lbl("pend");
                    let res_l = self.fresh_lbl("res");
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 %frame, i64 3)\n  {} = call i64 @taut_async_poll_frame(i64 {})\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n",
                        cf, rdy, cf, cmp, rdy, cmp, res_l, pend_l
                    ));
                    self.code.push_str(&format!("{}:\n  ret i64 0\n", pend_l));
                    self.code.push_str(&format!("{}:\n", res_l));
                    let cres = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 2)\n  call void @__tn_rc_dec(i64 {})\n  call void @__tn_slot_set_prim(i64 %frame, i64 3, i64 0)\n",
                        cres, cf, cf
                    ));
                    if let Some(bname) = bind_var {
                        let slot = cfg.frame_slots[bname];
                        let vp = self.var_ptrs[bname].clone();
                        if cfg.rc_vars.contains(bname) {
                            let old_v = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n  store i64 {}, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                                old_v, vp, slot, cres, cres, vp, old_v
                            ));
                        } else {
                            self.code.push_str(&format!(
                                "  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n  store i64 {}, ptr {}\n",
                                slot, cres, cres, vp
                            ));
                        }
                    }
                    self.code.push_str(&format!("  br label %st_bb_{}\n", next_bb));
                }
                crate::async_cfg::AsyncCfgTerm::Return(val_opt) => {
                    let fval = match val_opt {
                        Some(e) => {
                            if fn_returns_rc {
                                self.lower_expr_owned(e, f.ret_ty.as_ref())?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(e, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                v
                            }
                        }
                        None => "0".to_string(),
                    };
                    if self.terminated {
                        continue;
                    }
                    for (vname, &slot) in &cfg.frame_slots {
                        let vp = self.var_ptrs[vname].clone();
                        let lv = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  call void @__tn_slot_set_prim(i64 %frame, i64 {}, i64 {})\n",
                            lv, vp, slot, lv
                        ));
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_slot_set_prim(i64 %frame, i64 2, i64 {})\n  call void @__tn_slot_set_prim(i64 %frame, i64 0, i64 -1)\n  ret i64 1\n",
                        fval
                    ));
                }
            }
        }

        let poll_ir = format!(
            "define {}i64 @taut_fn_{}__poll(i64 %frame) {{\nentry:\n{}{}}}\n",
            linkage, sname, self.entry_allocas, self.code
        );
        Ok(format!("{}{}", ctor_ir, poll_ir))
    }

    pub(super) fn load_ident_val(&mut self, s: &str) -> Result<String, String> {
        let slot = self
            .var_ptrs
            .get(s)
            .cloned()
            .ok_or_else(|| format!("undefined variable `{}` in LLVM codegen", s))?;
        if self.inout_vars.contains(s) {
            let ai = self.fresh_tmp();
            let ap = self.fresh_tmp();
            let v = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  {} = load i64, ptr {}, align 8, !tbaa !14\n",
                ai, slot, ap, ai, v, ap
            ));
            Ok(v)
        } else {
            let v = self.fresh_tmp();
            self.code
                .push_str(&format!("  {} = load i64, ptr {}\n", v, slot));
            Ok(v)
        }
    }

    pub(super) fn lower_block(
        &mut self,
        blk: &Block,
        want_owned_tail: bool,
        expected_tail_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        let saved = self.save_lexical();
        let scope_idx = self.rc_scopes.len();
        self.rc_scopes.push(Vec::new());
        self.stack_rc_scopes.push(Vec::new());

        let mut last = "0".to_string();
        for (stmt_idx, stmt) in blk.stmts.iter().enumerate() {
            if self.terminated {
                break;
            }
            if scope_idx == 0 {
                if let Some(hoist_vars) = self.pending_inout_unique_hoists.remove(&stmt_idx) {
                    for pname in hoist_vars {
                        if self.inout_vars.contains(&pname) {
                            if let Some(slot) = self.var_ptrs.get(&pname).cloned() {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                let cur = self.fresh_tmp();
                                let u = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  {} = load i64, ptr {}, align 8, !tbaa !14\n  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  store i64 {}, ptr {}, align 8, !tbaa !14\n  call void @__tn_assume_unique(i64 {})\n",
                                    ai, slot, ap, ai, cur, ap, u, cur, u, ap, u
                                ));
                                self.always_unique_vars.insert(pname);
                            }
                        }
                    }
                }
            }
            match stmt {
                Stmt::Let {
                    name, ty, value, is_mut, span, ..
                } => {
                    // Unboxed discarded `Option[Scalar]` call: `let _ = m.remove(k)` / `let _ = xs.pop()` -> ZERO heap alloc!
                    if name == "_" {
                        if let ExprKind::Call { callee, args } = &value.kind {
                            if let ExprKind::Ident(fname) = &callee.kind {
                                if self.opt_unboxed_fns.contains(fname) {
                                    let _ = self.emit_direct_call_common(
                                        fname,
                                        args,
                                        DirectCallMode::OptUnboxed,
                                    )?;
                                    continue;
                                }
                            }
                        }
                    }
                    let effective_ty = ty.clone().unwrap_or_else(|| self.infer_expr_type(value));
                    // Value-Layout Stack Promotion: non-escaping immutable small POD record bound
                    // from a `RecordLit`, an `__sret` call, or a flat `List[PodRecord]` index ->
                    // entry-block stack `TautObj` (`rc = -2`) with ZERO heap allocation & ZERO RC!
                    if !*is_mut && name != "_" {
                        if let Some(layout) = self.pod_record_elem_info(&effective_ty) {
                            let rhs_supports_stack = matches!(&value.kind, ExprKind::RecordLit { .. })
                                || matches!(
                                    &value.kind,
                                    ExprKind::Call { callee, .. }
                                    if matches!(&callee.kind, ExprKind::Ident(fname) if self.sret_pod_fns.get(fname).is_some_and(|l| l.tag == layout.tag && l.fields.len() == layout.fields.len()))
                                )
                                || matches!(
                                    &value.kind,
                                    ExprKind::Index { target, .. }
                                    if self.flat_pod_record_list_info(&self.infer_expr_type(target)).is_some_and(|l| l.tag == layout.tag && l.fields.len() == layout.fields.len())
                                );
                            if rhs_supports_stack
                                && (self.cur_stack_promotable.contains(name)
                                    || local_pod_is_stack_safe(
                                        name,
                                        &blk.stmts[stmt_idx + 1..],
                                        blk.tail.as_deref(),
                                        self.non_escaping_pod_params,
                                        &self.var_types,
                                        self.records,
                                        self.alias_bases,
                                    ))
                            {
                                let (obj, fields_ptr, stk_arr, nwords) =
                                    self.emit_alloc_stack_pod_record(&layout);
                                self.emit_eval_pod_into_fields_ptr(value, &fields_ptr, &layout)?;
                                if self.terminated {
                                    break;
                                }
                                let slot = self.fresh_var_slot(name);
                                let dbg = self.dbg_suffix(*span);
                                self.code.push_str(&format!(
                                    "  store i64 {}, ptr {}{}\n",
                                    obj, slot, dbg
                                ));
                                self.var_types.insert(name.clone(), effective_ty);
                                self.owned_rc_vars.remove(name);
                                self.borrowed_rc_vars.insert(name.clone());
                                self.stack_promoted_locals.insert(name.clone());
                                self.stack_record_allocas
                                    .insert(name.clone(), (stk_arr, nwords));
                                continue;
                            }
                        }
                    }
                    // Mutable Unique Record Stack Promotion (`rc = 1` on stack, RC fields dec'd at scope exit):
                    // Provably non-escaping local records (`Deque`, `MinHeap`, `Rng`, `Map`, etc.) bound from a
                    // `RecordLit` or `__sret` ctor live in an entry-block stack `alloca`, enabling LLVM SROA to
                    // promote their header fields (`buf`, `head`, `count`, `state`, ...) directly into CPU registers!
                    if name != "_" && self.fresh_heap_unique_vars.contains(name) {
                        let base_ty = resolve_alias_ty(&effective_ty, self.alias_bases);
                        if let TypeExpr::Named { name: rname, .. } = base_ty {
                            if let Some(layout) = self.records.get(&rname).cloned() {
                                if layout.c_layout.is_none()
                                    && !layout.has_drop
                                    && !layout.fields.is_empty()
                                    && layout.fields.len() <= 8
                                    && layout.rc_mask != (RC_MASK_ALL as i64)
                                {
                                    let rhs_supports_sret = matches!(&value.kind, ExprKind::RecordLit { .. })
                                        || matches!(
                                            &value.kind,
                                            ExprKind::Call { callee, .. }
                                            if matches!(&callee.kind, ExprKind::Ident(fname) if self.sret_pod_fns.get(fname).is_some_and(|l| l.tag == layout.tag && l.fields.len() == layout.fields.len()))
                                        );
                                    if rhs_supports_sret {
                                        let (obj, fields_ptr) =
                                            self.emit_alloc_stack_unique_record(&layout);
                                        self.emit_eval_pod_into_fields_ptr(
                                            value,
                                            &fields_ptr,
                                            &layout,
                                        )?;
                                        if self.terminated {
                                            break;
                                        }
                                        let slot = self.fresh_var_slot(name);
                                        let dbg = self.dbg_suffix(*span);
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}{}\n",
                                            obj, slot, dbg
                                        ));
                                        self.var_types.insert(name.clone(), effective_ty);
                                        self.owned_rc_vars.remove(name);
                                        self.borrowed_rc_vars.insert(name.clone());
                                        if layout.rc_mask != 0 {
                                            if let Some(sc) = self.stack_rc_scopes.last_mut() {
                                                sc.push((slot, layout));
                                            }
                                        }
                                        continue;
                                    }
                                } else if let Some(c_lay) = &layout.c_layout {
                                    // Stack-promote non-escaping C-layout (`@ffi.packed` / `@ffi.c`) locals
                                    // whose only uses are direct field reads/writes -> 100% LLVM SROA into registers!
                                    if c_lay.size <= 256
                                        && layout.rc_mask == 0
                                        && !layout.has_drop
                                        && Self::stmts_allow_stack_cstruct(
                                            &blk.stmts[stmt_idx + 1..],
                                            blk.tail.as_deref(),
                                            name,
                                        )
                                    {
                                        if let ExprKind::RecordLit { fields, .. } = &value.kind {
                                            let payload_words = (c_lay.size + 7).div_ceil(8).max(1);
                                            let nwords = 5 + payload_words;
                                            self.slot_id += 1;
                                            let stk_arr = format!("%stkc_{}", self.slot_id);
                                            self.entry_allocas.push_str(&format!(
                                                "  {} = alloca [{} x i64], align 8\n",
                                                stk_arr, nwords
                                            ));
                                            let p_rc = self.fresh_tmp();
                                            let p_tag = self.fresh_tmp();
                                            let p_len = self.fresh_tmp();
                                            let p_cap = self.fresh_tmp();
                                            let p_mask = self.fresh_tmp();
                                            let data_ptr = self.fresh_tmp();
                                            let obj = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n  store i64 -2, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 1\n  store i64 12, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 2\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 3\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 4\n  store i64 0, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n  {} = ptrtoint ptr {} to i64\n",
                                                p_rc, nwords, stk_arr, p_rc,
                                                p_tag, nwords, stk_arr, p_tag,
                                                p_len, nwords, stk_arr, c_lay.size, p_len,
                                                p_cap, nwords, stk_arr, payload_words, p_cap,
                                                p_mask, nwords, stk_arr, p_mask,
                                                data_ptr, nwords, stk_arr,
                                                obj, stk_arr
                                            ));
                                            for wi in 0..payload_words {
                                                let pw = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  store i64 0, ptr {}, align 8\n",
                                                    pw, nwords, stk_arr, 5 + wi, pw
                                                ));
                                            }
                                            for (fname, fexpr) in fields {
                                                if let Some(cfl) = c_lay.fields.iter().find(|f| f.name == *fname) {
                                                    let mut temps = Vec::new();
                                                    let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                                                    if self.terminated {
                                                        break;
                                                    }
                                                    self.emit_mem_store_ptr(&data_ptr, cfl.byte_offset as i64, &v, &cfl.ty, false)?;
                                                    self.flush_temps(&temps);
                                                }
                                            }
                                            if self.terminated {
                                                break;
                                            }
                                            let slot = self.fresh_var_slot(name);
                                            let dbg = self.dbg_suffix(*span);
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}{}\n",
                                                obj, slot, dbg
                                            ));
                                            self.var_types.insert(name.clone(), effective_ty);
                                            self.owned_rc_vars.remove(name);
                                            self.borrowed_rc_vars.insert(name.clone());
                                            self.stack_promoted_locals.insert(name.clone());
                                            self.stack_cstruct_allocas
                                                .insert(name.clone(), (stk_arr, nwords));
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Tier-2 Stack Promotion fallback for larger scalar-only RecordLits (> 8 fields)
                    if self.cur_stack_promotable.contains(name) {
                        if let ExprKind::RecordLit {
                            name: rname,
                            fields,
                            ..
                        } = &value.kind
                        {
                            if let Some(layout) = self.records.get(rname).cloned() {
                                if layout.rc_mask == 0 && layout.c_layout.is_none() && !layout.has_drop {
                                    let nwords = 5 + layout.fields.len().max(1);
                                    self.slot_id += 1;
                                    let stk_arr = format!("%stkrec_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        stk_arr, nwords
                                    ));
                                    let obj = self.fresh_tmp();
                                    let p_rc = self.fresh_tmp();
                                    let p_tag = self.fresh_tmp();
                                    let p_len = self.fresh_tmp();
                                    let p_cap = self.fresh_tmp();
                                    let p_mask = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n  store i64 -2, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 1\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 2\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 3\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 4\n  store i64 0, ptr {}, align 8\n",
                                        p_rc, nwords, stk_arr, p_rc,
                                        p_tag, nwords, stk_arr, layout.tag, p_tag,
                                        p_len, nwords, stk_arr, layout.fields.len(), p_len,
                                        p_cap, nwords, stk_arr, layout.fields.len().max(1), p_cap,
                                        p_mask, nwords, stk_arr, p_mask
                                    ));
                                    for (fname, fexpr) in fields {
                                        if let Some((idx, _)) = layout
                                            .fields
                                            .iter()
                                            .enumerate()
                                            .find(|(_, f)| f.name == *fname)
                                        {
                                            let mut temps = Vec::new();
                                            let fv = self.lower_expr_borrowed(fexpr, &mut temps)?;
                                            if self.terminated {
                                                break;
                                            }
                                            self.flush_temps(&temps);
                                            let fp = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                                                fp, nwords, stk_arr, 5 + idx, fv, fp
                                            ));
                                        }
                                    }
                                    if self.terminated {
                                        break;
                                    }
                                    self.code.push_str(&format!(
                                        "  {} = ptrtoint ptr {} to i64\n",
                                        obj, stk_arr
                                    ));
                                    let slot = self.fresh_var_slot(name);
                                    let dbg = self.dbg_suffix(*span);
                                    self.code.push_str(&format!(
                                        "  store i64 {}, ptr {}{}\n",
                                        obj, slot, dbg
                                    ));
                                    self.var_types.insert(name.clone(), effective_ty);
                                    self.owned_rc_vars.remove(name);
                                    self.borrowed_rc_vars.insert(name.clone());
                                    self.stack_promoted_locals.insert(name.clone());
                                    if !*is_mut {
                                        self.stack_record_allocas
                                            .insert(name.clone(), (stk_arr, nwords));
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    let produces_rc = self.type_is_rc(&effective_ty) || self.expr_produces_rc(value);
                    let mut v = if produces_rc {
                        self.lower_expr_owned(value, ty.as_ref().or(Some(&effective_ty)))?
                    } else {
                        let mut temps = Vec::new();
                        let val = self.lower_expr_borrowed(value, &mut temps)?;
                        if !self.terminated {
                            self.flush_temps(&temps);
                        }
                        val
                    };
                    if self.terminated {
                        break;
                    }
                    if let Some(sk) = scalar_kind_of_ty(&effective_ty, self.alias_bases) {
                        if sk.is_int() {
                            v = self.normalize_scalar(&v, sk);
                        }
                    }
                    let slot = self.fresh_var_slot(name);
                    let dbg = self.dbg_suffix(*span);
                    self.code
                        .push_str(&format!("  store i64 {}, ptr {}{}\n", v, slot, dbg));

                    let is_known_flat_pod = name != "_"
                        && self.fresh_heap_unique_vars.contains(name)
                        && self.flat_pod_record_list_info(&effective_ty).is_some()
                        && match &value.kind {
                            ExprKind::List(_) => true,
                            ExprKind::Call { callee, args } => {
                                matches!(&callee.kind, ExprKind::Ident(f) if f == "list_filled")
                                    && args.len() == 2
                            }
                            _ => false,
                        };
                    self.var_types.insert(name.clone(), effective_ty);
                    self.owned_rc_vars.remove(name);
                    self.borrowed_rc_vars.remove(name);
                    self.known_flat_pod_list_vars.remove(name);
                    if is_known_flat_pod {
                        self.known_flat_pod_list_vars.insert(name.clone());
                    }
                    if produces_rc {
                        self.owned_rc_vars.insert(name.clone());
                        self.rc_scopes[scope_idx].push((name.clone(), slot));
                    }
                }
                Stmt::Assign {
                    target, op, value, span,
                } => match &target.kind {
                    ExprKind::Ident(name) => {
                        let consuming_push = *op == AssignOp::Set
                            && matches!(
                                &value.kind,
                                ExprKind::Call { callee, args }
                                if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                                    && args.len() == 2
                                    && args.first().is_some_and(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == name))
                                    && expr_safe_for_consuming_in_place(&args[1].value, name)
                            );
                        let consuming_pop = *op == AssignOp::Set
                            && matches!(
                                &value.kind,
                                ExprKind::Call { callee, args }
                                if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                                    && args.len() == 1
                                    && args.first().is_some_and(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == name))
                            );
                        let consuming_cow = *op == AssignOp::Set
                            && matches!(
                                &value.kind,
                                ExprKind::Call { callee, args }
                                if matches!(&callee.kind, ExprKind::Ident(f) if is_consuming_cow_builtin(f))
                                    && !args.is_empty()
                                    && args.first().is_some_and(|a| matches!(&a.value.kind, ExprKind::Ident(s) if s == name))
                                    && args[1..].iter().all(|a| expr_safe_for_consuming_in_place(&a.value, name))
                            );
                        let consuming_in_place = consuming_push || consuming_pop || consuming_cow;
                        let target_ty = self.var_types.get(name).cloned();
                        let is_inout = self.inout_vars.contains(name);
                        let target_is_rc = self.owned_rc_vars.contains(name);
                        let inout_is_rc = is_inout
                            && target_ty.as_ref().is_some_and(|t| self.type_is_rc(t));
                        let rhs = if consuming_push {
                            let ExprKind::Call { args, .. } = &value.kind else {
                                unreachable!()
                            };
                            if let Some((vec_ty, elem_bytes, _)) = target_ty
                                .as_ref()
                                .and_then(|t| self.flat_simd_list_info(t))
                                .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                            {
                                let xs_val = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut temps)?;
                                self.slot_id += 1;
                                let vslot = format!("%fpush_{}", self.slot_id);
                                self.entry_allocas
                                    .push_str(&format!("  {} = alloca {}, align 8\n", vslot, vec_ty));
                                let res = self.fresh_tmp();
                                let tag = if elem_bytes == 16 { 17 } else { 18 };
                                self.code.push_str(&format!(
                                    "  store {} {}, ptr {}, align 8\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 {}, i64 {}, ptr {})\n",
                                    vec_ty, vv, vslot, res, xs_val, tag, elem_bytes, vslot
                                ));
                                self.flush_temps(&temps);
                                res
                            } else if target_ty
                                .as_ref()
                                .and_then(|t| self.flat_scalar2_list_info(t))
                                .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                                .is_some()
                            {
                                let xs_val = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                let v16 = self.fresh_tmp();
                                self.slot_id += 1;
                                let vslot = format!("%fs2push_{}", self.slot_id);
                                self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", vslot));
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 20, i64 2, ptr {})\n",
                                    v16, vv, v16, vslot, res, xs_val, vslot
                                ));
                                self.flush_temps(&temps);
                                res
                            } else if target_ty
                                .as_ref()
                                .and_then(|t| self.flat_scalar4_list_info(t))
                                .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                                .is_some()
                            {
                                let xs_val = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                let v32 = self.fresh_tmp();
                                self.slot_id += 1;
                                let vslot = format!("%fs4push_{}", self.slot_id);
                                self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", vslot));
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 19, i64 4, ptr {})\n",
                                    v32, vv, v32, vslot, res, xs_val, vslot
                                ));
                                self.flush_temps(&temps);
                                res
                            } else if let Some(pod_lay) = target_ty
                                .as_ref()
                                .and_then(|t| self.flat_pod_record_list_info(t))
                                .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                            {
                                let nfields = pod_lay.fields.len();
                                let elem_bytes = nfields * 8;
                                let xs_val = self.load_ident_val(name)?;
                                let is_always_uniq = self.always_unique_vars.contains(name);
                                if let ExprKind::RecordLit { fields, .. } = &args[1].value.kind {
                                    // Direct SSA-register fast path: evaluate POD fields into SSA registers,
                                    // store directly into the flat POD list on the hot path (ZERO stack
                                    // round-trip!), and spill to `%fpodpush` ONLY on the cold grow path.
                                    let mut fvals: Vec<String> = vec!["0".to_string(); nfields];
                                    for (fname, fexpr) in fields {
                                        if let Some((fidx, _)) = pod_lay
                                            .fields
                                            .iter()
                                            .enumerate()
                                            .find(|(_, f)| f.name == *fname)
                                        {
                                            let mut temps = Vec::new();
                                            let fv = self.lower_expr_borrowed(fexpr, &mut temps)?;
                                            if self.terminated {
                                                break;
                                            }
                                            self.flush_temps(&temps);
                                            fvals[fidx] = fv;
                                        }
                                    }
                                    if self.terminated {
                                        break;
                                    }
                                    self.slot_id += 1;
                                    let vslot = format!("%fpodpush_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        vslot, nfields
                                    ));
                                    let chk_rc_l = self.fresh_lbl("fpodp_rc");
                                    let chk_tag_l = self.fresh_lbl("fpodp_tag");
                                    let chk_cap_l = self.fresh_lbl("fpodp_cap");
                                    let fast_l = self.fresh_lbl("fpodp_fast");
                                    let slow_l = self.fresh_lbl("fpodp_slow");
                                    let done_l = self.fresh_lbl("fpodp_done");
                                    let nz = self.fresh_tmp();
                                    let obj = self.fresh_tmp();
                                    let tp = self.fresh_tmp();
                                    let tag = self.fresh_tmp();
                                    let tok = self.fresh_tmp();
                                    let lp = self.fresh_tmp();
                                    let len_v = self.fresh_tmp();
                                    let cp = self.fresh_tmp();
                                    let cap_v = self.fresh_tmp();
                                    let off_b = self.fresh_tmp();
                                    let end_b = self.fresh_tmp();
                                    let cap_b = self.fresh_tmp();
                                    let cok = self.fresh_tmp();
                                    let base = self.fresh_tmp();
                                    let elem_off = self.fresh_tmp();
                                    let nlen = self.fresh_tmp();
                                    let fptr = self.fresh_tmp();
                                    let slow_res = self.fresh_tmp();
                                    let res = self.fresh_tmp();
                                    let is_fresh_pod = is_always_uniq
                                        && self.known_flat_pod_list_vars.contains(name);
                                    let cached_lc = if is_fresh_pod && nfields > 0 {
                                        self.flat_pod_push_cache.get(name).cloned()
                                    } else {
                                        None
                                    };
                                    if is_fresh_pod {
                                        self.code.push_str(&format!(
                                            "  {} = inttoptr i64 {} to ptr\n  br label %{}\n",
                                            obj, xs_val, chk_cap_l
                                        ));
                                    } else if is_always_uniq {
                                        self.code.push_str(&format!(
                                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 8\n  {} = load i64, ptr {}, align 8, !tbaa !7\n  {} = icmp eq i64 {}, 21\n  br i1 {}, label %{}, label %{}\n",
                                            nz, xs_val, nz, chk_tag_l, slow_l,
                                            chk_tag_l, obj, xs_val, tp, obj, tag, tp, tok, tag, tok, chk_cap_l, slow_l
                                        ));
                                    } else {
                                        let rc_v = self.fresh_tmp();
                                        let u1 = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = inttoptr i64 {} to ptr\n  {} = load i64, ptr {}, align 8, !tbaa !6\n  {} = icmp eq i64 {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 8\n  {} = load i64, ptr {}, align 8, !tbaa !7\n  {} = icmp eq i64 {}, 21\n  br i1 {}, label %{}, label %{}\n",
                                            nz, xs_val, nz, chk_rc_l, slow_l,
                                            chk_rc_l, obj, xs_val, rc_v, obj, u1, rc_v, u1, chk_tag_l, slow_l,
                                            chk_tag_l, tp, obj, tag, tp, tok, tag, tok, chk_cap_l, slow_l
                                        ));
                                    }
                                    let _ = (&off_b, &cap_b);
                                    if let Some((ref len_slot, ref cap_slot)) = cached_lc {
                                        self.code.push_str(&format!(
                                            "{}:\n  {} = load i64, ptr {}, align 8\n  {} = load i64, ptr {}, align 8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = mul i64 {}, {}\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n",
                                            chk_cap_l,
                                            len_v, len_slot,
                                            cap_v, cap_slot,
                                            cok, len_v, cap_v,
                                            cok, fast_l, slow_l,
                                            fast_l,
                                            elem_off, len_v, nfields,
                                            base, obj
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = getelementptr inbounds i8, ptr {}, i64 24\n  {} = load i64, ptr {}, align 8, !tbaa !12\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n  {} = icmp ule i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n",
                                            chk_cap_l,
                                            lp, obj, len_v, lp,
                                            cp, obj, cap_v, cp,
                                            elem_off, len_v, nfields,
                                            end_b, elem_off, nfields,
                                            cok, end_b, cap_v,
                                            cok, fast_l, slow_l,
                                            fast_l, base, obj
                                        ));
                                    }
                                    for (fi, fv) in fvals.iter().enumerate() {
                                        let widx = if fi == 0 {
                                            elem_off.clone()
                                        } else {
                                            let t = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = add i64 {}, {}\n",
                                                t, elem_off, fi
                                            ));
                                            t
                                        };
                                        let dp = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !16\n",
                                            dp, base, widx, fv, dp
                                        ));
                                    }
                                    if let Some((ref len_slot, ref cap_slot)) = cached_lc {
                                        self.code.push_str(&format!(
                                            "  {} = add nsw i64 {}, 1\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  store i64 {}, ptr {}, align 8, !tbaa !8\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                            nlen, len_v, nlen, len_slot, done_l,
                                            slow_l, lp, obj, len_v, lp,
                                            fptr, nfields, vslot
                                        ));
                                        for (fi, fv) in fvals.iter().enumerate() {
                                            let sp = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                                                sp, fptr, fi, fv, sp
                                            ));
                                        }
                                        let sobj = self.fresh_tmp();
                                        let slp = self.fresh_tmp();
                                        let slen = self.fresh_tmp();
                                        let scp = self.fresh_tmp();
                                        let scap_w = self.fresh_tmp();
                                        let scap_e = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @taut_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds i8, ptr {}, i64 24\n  {} = load i64, ptr {}, align 8, !tbaa !12\n  {} = udiv i64 {}, {}\n  store i64 {}, ptr {}, align 8\n  br label %{}\n{}:\n  {} = phi i64 [ {}, %{} ], [ {}, %{} ]\n",
                                            slow_res, xs_val, elem_bytes, fptr,
                                            sobj, slow_res,
                                            slp, sobj, slen, slp, slen, len_slot,
                                            scp, sobj, scap_w, scp,
                                            scap_e, scap_w, nfields, scap_e, cap_slot,
                                            done_l,
                                            done_l, res, xs_val, fast_l, slow_res, slow_l
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "  {} = add nsw i64 {}, 1\n  store i64 {}, ptr {}, align 8, !tbaa !8\n  br label %{}\n{}:\n  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                            nlen, len_v, nlen, lp, done_l,
                                            slow_l, fptr, nfields, vslot
                                        ));
                                        for (fi, fv) in fvals.iter().enumerate() {
                                            let sp = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !10\n",
                                                sp, fptr, fi, fv, sp
                                            ));
                                        }
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @taut_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n  br label %{}\n{}:\n  {} = phi i64 [ {}, %{} ], [ {}, %{} ]\n",
                                            slow_res, xs_val, elem_bytes, fptr, done_l,
                                            done_l, res, xs_val, fast_l, slow_res, slow_l
                                        ));
                                    }
                                    res
                                } else {
                                    self.slot_id += 1;
                                    let vslot = format!("%fpodpush_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        vslot, nfields
                                    ));
                                    let fptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                        fptr, nfields, vslot
                                    ));
                                    self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let res = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n",
                                        res, xs_val, elem_bytes, fptr
                                    ));
                                    res
                                }
                            } else {
                            let elem_is_rc = target_ty
                                .as_ref()
                                .and_then(|t| self.list_elem_ty(t))
                                .is_some_and(|et| self.type_is_rc(&et))
                                || self.expr_produces_rc(&args[1].value);
                            let xs_val = self.load_ident_val(name)?;
                            let val_v = if elem_is_rc {
                                self.code.push_str(&format!(
                                    "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                    xs_val, RC_MASK_ALL as i64
                                ));
                                self.lower_expr_owned(&args[1].value, None)?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                self.flush_temps(&temps);
                                v
                            };
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_list_push(i64 {}, i64 {})\n",
                                res, xs_val, val_v
                            ));
                            res
                            }
                        } else if consuming_pop {
                            let xs_val = self.load_ident_val(name)?;
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_list_pop_shrink(i64 {})\n",
                                res, xs_val
                            ));
                            res
                        } else if consuming_cow {
                            let ExprKind::Call { callee, args } = &value.kind else {
                                unreachable!()
                            };
                            let ExprKind::Ident(fname) = &callee.kind else {
                                unreachable!()
                            };
                            if fname == "simd_u8x16_set_lane" && args.len() == 3 {
                                let vh = self.load_ident_val(name)?;
                                let mut temps = Vec::new();
                                let idx = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                let val = self.lower_expr_borrowed(&args[2].value, &mut temps)?;
                                let uniq = self.fresh_tmp();
                                let di = self.fresh_tmp();
                                let dp = self.fresh_tmp();
                                let ep = self.fresh_tmp();
                                let b8 = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 {}\n  {} = trunc i64 {} to i8\n  store i8 {}, ptr {}, align 1\n",
                                    uniq, vh, di, uniq, dp, di, ep, dp, idx, b8, val, b8, ep
                                ));
                                self.flush_temps(&temps);
                                uniq
                            } else {
                                let csym = *self
                                    .syscall_map
                                    .get(fname)
                                    .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                                let mut temps = Vec::new();
                                let mut avals = Vec::with_capacity(args.len());
                                avals.push(format!("i64 {}", self.load_ident_val(name)?));
                                for a in &args[1..] {
                                    avals.push(format!(
                                        "i64 {}",
                                        self.lower_expr_borrowed(&a.value, &mut temps)?
                                    ));
                                }
                                let target_sym = match csym {
                                    "taut_bytes_set" => "__tn_bytes_set",
                                    _ => csym,
                                };
                                let res = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @{}({})\n",
                                    res,
                                    target_sym,
                                    avals.join(", ")
                                ));
                                self.flush_temps(&temps);
                                res
                            }
                        } else if (target_is_rc || inout_is_rc) && *op == AssignOp::Set {
                            self.lower_expr_owned(value, target_ty.as_ref())?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(value, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        if self.terminated {
                            break;
                        }
                        let slot = self
                            .var_ptrs
                            .get(name)
                            .cloned()
                            .ok_or_else(|| format!("undefined variable `{}` in LLVM assign", name))?;
                        let sk = target_ty
                            .as_ref()
                            .and_then(|t| scalar_kind_of_ty(t, self.alias_bases))
                            .or_else(|| self.scalar_kind_of_expr(value));
                        if target_is_rc && !consuming_in_place && !is_inout {
                            let old = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  store i64 {}, ptr {}\n  call void @__tn_rc_dec(i64 {})\n",
                                old, slot, rhs, slot, old
                            ));
                        } else if is_inout {
                            let ai = self.fresh_tmp();
                            let ap = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n",
                                ai, slot, ap, ai
                            ));
                            if inout_is_rc && !consuming_in_place && *op == AssignOp::Set {
                                let old = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}, align 8, !tbaa !14\n  store i64 {}, ptr {}, align 8, !tbaa !14\n  call void @__tn_rc_dec(i64 {})\n",
                                    old, ap, rhs, ap, old
                                ));
                            } else {
                                let is_flt = target_ty
                                    .as_ref()
                                    .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                    || self.is_float_expr(value);
                                let new_v = if *op == AssignOp::Set {
                                    if let Some(k) = sk {
                                        if k.is_int() { self.normalize_scalar(&rhs, k) } else { rhs }
                                    } else {
                                        rhs
                                    }
                                } else {
                                    let cur = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = load i64, ptr {}, align 8, !tbaa !14\n",
                                        cur, ap
                                    ));
                                    self.emit_compound_op_nsw(
                                        &cur,
                                        &rhs,
                                        *op,
                                        is_flt,
                                        sk,
                                        self.proved_no_overflow.contains(&span.start),
                                    )
                                };
                                self.code.push_str(&format!(
                                    "  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                    new_v, ap
                                ));
                            }
                        } else {
                            let is_flt = target_ty
                                .as_ref()
                                .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                || self.is_float_expr(value);
                            let new_v = if *op == AssignOp::Set {
                                if let Some(k) = sk {
                                    if k.is_int() { self.normalize_scalar(&rhs, k) } else { rhs }
                                } else {
                                    rhs
                                }
                            } else {
                                let cur = self.fresh_tmp();
                                self.code.push_str(&format!("  {} = load i64, ptr {}\n", cur, slot));
                                self.emit_compound_op_nsw(
                                    &cur,
                                    &rhs,
                                    *op,
                                    is_flt,
                                    sk,
                                    self.proved_no_overflow.contains(&span.start),
                                )
                            };
                            self.code
                                .push_str(&format!("  store i64 {}, ptr {}\n", new_v, slot));
                        }
                    }
                    ExprKind::Field { target: obj, field } => {
                        if let ExprKind::Ident(vname) = &obj.kind {
                            let c_field_info = match resolve_alias_ty(&self.infer_expr_type(obj), self.alias_bases) {
                                TypeExpr::Named { name: rname, .. } => self
                                    .records
                                    .get(&rname)
                                    .and_then(|rl| rl.c_layout.as_ref())
                                    .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                                    .cloned(),
                                _ => None,
                            };
                            if let Some(cfl) = c_field_info {
                                let mut temps = Vec::new();
                                let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                if self.terminated {
                                    break;
                                }
                                let sk = scalar_kind_of_ty(&cfl.ty, self.alias_bases);
                                let is_flt = is_float_type_expr(&cfl.ty, self.alias_bases) || self.is_float_expr(value);
                                if let Some((stk_arr, nwords)) = self.stack_cstruct_allocas.get(vname).cloned() {
                                    let dp = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n",
                                        dp, nwords, stk_arr
                                    ));
                                    let new_fv = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cf = self.emit_mem_load_ptr(&dp, cfl.byte_offset as i64, &cfl.ty, false)?;
                                        self.emit_compound_op_nsw(
                                            &cf,
                                            &rhs,
                                            *op,
                                            is_flt,
                                            sk,
                                            self.proved_no_overflow.contains(&span.start),
                                        )
                                    };
                                    self.emit_mem_store_ptr(&dp, cfl.byte_offset as i64, &new_fv, &cfl.ty, false)?;
                                    self.flush_temps(&temps);
                                } else {
                                    let cur_h = self.load_ident_val(vname)?;
                                    let uniq = if self.always_unique_vars.contains(vname) {
                                        cur_h
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_h
                                        ));
                                        let slot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let addr_i = self.fresh_tmp();
                                            let addr_p = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                addr_i, slot, addr_p, addr_i, u, addr_p
                                            ));
                                        } else {
                                            self.code.push_str(&format!("  store i64 {}, ptr {}\n", u, slot));
                                        }
                                        u
                                    };
                                    let base = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                                        base, uniq
                                    ));
                                    let new_fv = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cf = self.emit_mem_load(&base, cfl.byte_offset as i64, &cfl.ty, false)?;
                                        self.emit_compound_op_nsw(
                                            &cf,
                                            &rhs,
                                            *op,
                                            is_flt,
                                            sk,
                                            self.proved_no_overflow.contains(&span.start),
                                        )
                                    };
                                    self.emit_mem_store(&base, cfl.byte_offset as i64, &new_fv, &cfl.ty, false)?;
                                    self.flush_temps(&temps);
                                }
                            } else {
                                let (fidx, fl) = self.resolve_field_layout(obj, field)?;
                                let field_is_rc = fl.as_ref().is_some_and(|f| f.is_rc);
                                let field_ty = fl.as_ref().map(|f| f.ty.clone());
                                let is_same_field = |e: &Expr| -> bool {
                                    matches!(
                                        &e.kind,
                                        ExprKind::Field { target: t, field: f }
                                        if f == field
                                            && matches!(&t.kind, ExprKind::Ident(vn) if vn == vname)
                                    )
                                };
                                let consuming_field_push = *op == AssignOp::Set
                                    && matches!(
                                        &value.kind,
                                        ExprKind::Call { callee, args }
                                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "push")
                                            && args.len() == 2
                                            && is_same_field(&args[0].value)
                                            && expr_safe_for_consuming_in_place(&args[1].value, vname)
                                    );
                                let consuming_field_pop = *op == AssignOp::Set
                                    && matches!(
                                        &value.kind,
                                        ExprKind::Call { callee, args }
                                        if matches!(&callee.kind, ExprKind::Ident(f) if f == "list_pop_shrink")
                                            && args.len() == 1
                                            && is_same_field(&args[0].value)
                                    );
                                let consuming_field_cow = *op == AssignOp::Set
                                    && matches!(
                                        &value.kind,
                                        ExprKind::Call { callee, args }
                                        if matches!(&callee.kind, ExprKind::Ident(f) if is_consuming_cow_builtin(f) && self.syscall_map.contains_key(f))
                                            && !args.is_empty()
                                            && is_same_field(&args[0].value)
                                            && args[1..].iter().all(|a| expr_safe_for_consuming_in_place(&a.value, vname))
                                    );

                                let ensure_unique_field_owner = |this: &mut Self| -> String {
                                    let slot = this.var_ptrs[vname].clone();
                                    let is_inout = this.inout_vars.contains(vname);
                                    let cur_h = if is_inout {
                                        let addr_i = this.fresh_tmp();
                                        let addr_p = this.fresh_tmp();
                                        let val = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  {} = load i64, ptr {}, align 8, !tbaa !14\n",
                                            addr_i, slot, addr_p, addr_i, val, addr_p
                                        ));
                                        val
                                    } else {
                                        let val = this.fresh_tmp();
                                        this.code
                                            .push_str(&format!("  {} = load i64, ptr {}\n", val, slot));
                                        val
                                    };
                                    let is_always_uniq = this.always_unique_vars.contains(vname)
                                        || this.cur_stack_promotable.contains(vname);
                                    if is_always_uniq {
                                        cur_h
                                    } else {
                                        let u = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_h
                                        ));
                                        if is_inout {
                                            let addr_i = this.fresh_tmp();
                                            let addr_p = this.fresh_tmp();
                                            this.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                addr_i, slot, addr_p, addr_i, u, addr_p
                                            ));
                                        } else {
                                            this.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, slot
                                            ));
                                        }
                                        u
                                    }
                                };

                                if consuming_field_push {
                                    let ExprKind::Call { args, .. } = &value.kind else {
                                        unreachable!()
                                    };
                                    if let Some((vec_ty, elem_bytes, _)) = field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_simd_list_info(t))
                                        .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                                    {
                                        let mut temps = Vec::new();
                                        let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut temps)?;
                                        self.flush_temps(&temps);
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        self.slot_id += 1;
                                        let vslot = format!("%ffpush_{}", self.slot_id);
                                        self.entry_allocas
                                            .push_str(&format!("  {} = alloca {}, align 8\n", vslot, vec_ty));
                                        let res = self.fresh_tmp();
                                        let tag = if elem_bytes == 16 { 17 } else { 18 };
                                        self.code.push_str(&format!(
                                            "  store {} {}, ptr {}, align 8\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 {}, i64 {}, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            vec_ty, vv, vslot, res, xs_val, tag, elem_bytes, vslot, uniq, fidx, res
                                        ));
                                    } else if field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_scalar2_list_info(t))
                                        .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                                        .is_some()
                                    {
                                        let mut temps = Vec::new();
                                        let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                        self.flush_temps(&temps);
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        let v16 = self.fresh_tmp();
                                        self.slot_id += 1;
                                        let vslot = format!("%ffs2push_{}", self.slot_id);
                                        self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", vslot));
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 20, i64 2, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            v16, vv, v16, vslot, res, xs_val, vslot, uniq, fidx, res
                                        ));
                                    } else if field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_scalar4_list_info(t))
                                        .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                                        .is_some()
                                    {
                                        let mut temps = Vec::new();
                                        let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                        self.flush_temps(&temps);
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        let v32 = self.fresh_tmp();
                                        self.slot_id += 1;
                                        let vslot = format!("%ffs4push_{}", self.slot_id);
                                        self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", vslot));
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 19, i64 4, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            v32, vv, v32, vslot, res, xs_val, vslot, uniq, fidx, res
                                        ));
                                    } else if let Some(pod_lay) = field_ty
                                        .as_ref()
                                        .and_then(|t| self.flat_pod_record_list_info(t))
                                        .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                                    {
                                        let nfields = pod_lay.fields.len();
                                        let elem_bytes = nfields * 8;
                                        self.slot_id += 1;
                                        let vslot = format!("%ffpodpush_{}", self.slot_id);
                                        self.entry_allocas.push_str(&format!(
                                            "  {} = alloca [{} x i64], align 8\n",
                                            vslot, nfields
                                        ));
                                        let fptr = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                            fptr, nfields, vslot
                                        ));
                                        self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                                        if self.terminated {
                                            break;
                                        }
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            res, xs_val, elem_bytes, fptr, uniq, fidx, res
                                        ));
                                    } else {
                                        let elem_is_rc = field_ty
                                            .as_ref()
                                            .and_then(|t| self.list_elem_ty(t))
                                            .is_some_and(|et| self.type_is_rc(&et))
                                            || self.expr_produces_rc(&args[1].value);
                                        let val_v = if elem_is_rc {
                                            self.lower_expr_owned(&args[1].value, None)?
                                        } else {
                                            let mut temps = Vec::new();
                                            let v = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                                            self.flush_temps(&temps);
                                            v
                                        };
                                        let uniq = ensure_unique_field_owner(self);
                                        let xs_val = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            xs_val, uniq, fidx
                                        ));
                                        if elem_is_rc {
                                            self.code.push_str(&format!(
                                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                                xs_val, RC_MASK_ALL as i64
                                            ));
                                        }
                                        let res = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_list_push(i64 {}, i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                            res, xs_val, val_v, uniq, fidx, res
                                        ));
                                    }
                                } else if consuming_field_pop {
                                    let uniq = ensure_unique_field_owner(self);
                                    let xs_val = self.fresh_tmp();
                                    let res = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  {} = call i64 @__tn_list_pop_shrink(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                        xs_val, uniq, fidx, res, xs_val, uniq, fidx, res
                                    ));
                                } else if consuming_field_cow {
                                    let ExprKind::Call { callee, args } = &value.kind else {
                                        unreachable!()
                                    };
                                    let ExprKind::Ident(fname) = &callee.kind else {
                                        unreachable!()
                                    };
                                    let csym = *self
                                        .syscall_map
                                        .get(fname)
                                        .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                                    let mut temps = Vec::new();
                                    let mut tail_vals = Vec::with_capacity(args.len().saturating_sub(1));
                                    for a in &args[1..] {
                                        tail_vals.push(self.lower_expr_borrowed(&a.value, &mut temps)?);
                                    }
                                    self.flush_temps(&temps);
                                    let uniq = ensure_unique_field_owner(self);
                                    let xs_val = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                        xs_val, uniq, fidx
                                    ));
                                    let mut avals = Vec::with_capacity(args.len());
                                    avals.push(format!("i64 {}", xs_val));
                                    for tv in tail_vals {
                                        avals.push(format!("i64 {}", tv));
                                    }
                                    let target_sym = match csym {
                                        "taut_bytes_set" => "__tn_bytes_set",
                                        _ => csym,
                                    };
                                    let res = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @{}({})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                        res, target_sym, avals.join(", "), uniq, fidx, res
                                    ));
                                } else {
                                    let rhs = if field_is_rc && *op == AssignOp::Set {
                                        self.lower_expr_owned(value, field_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = self.lower_expr_borrowed(value, &mut temps)?;
                                        if !self.terminated {
                                            self.flush_temps(&temps);
                                        }
                                        v
                                    };
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq = ensure_unique_field_owner(self);
                                    let sk = field_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                    let is_flt = field_ty
                                        .as_ref()
                                        .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                        || self.is_float_expr(value);
                                    let new_fv = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cf = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            cf, uniq, fidx
                                        ));
                                        self.emit_compound_op_nsw(
                                            &cf,
                                            &rhs,
                                            *op,
                                            is_flt,
                                            sk,
                                            self.proved_no_overflow.contains(&span.start),
                                        )
                                    };
                                    let setter = if *op != AssignOp::Set {
                                        "@__tn_slot_set_prim"
                                    } else if let Some(ref f) = fl {
                                        if f.is_rc {
                                            "@__tn_slot_set_rc"
                                        } else {
                                            "@__tn_slot_set_prim"
                                        }
                                    } else {
                                        "@taut_rc_set_field"
                                    };
                                    self.code.push_str(&format!(
                                        "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                        setter, uniq, fidx, new_fv
                                    ));
                                }
                            }
                        } else {
                            // Arbitrary-depth nested field assignment (`a.b.c = val`, `a.b.c += val`)
                            // with full Perceus COW uniqueness cascade down the ownership chain!
                            let mut rev_steps: Vec<(&Expr, &str)> = vec![(obj, field.as_str())];
                            let mut cur_e: &Expr = obj;
                            let root_var: Option<String> = loop {
                                match &cur_e.kind {
                                    ExprKind::Ident(vn) => break Some(vn.clone()),
                                    ExprKind::Field { target: parent, field: pf } => {
                                        rev_steps.push((parent, pf.as_str()));
                                        cur_e = parent;
                                    }
                                    _ => break None,
                                }
                            };
                            let Some(vname) = root_var else {
                                return Err("unsupported nested field assignment target in LLVM codegen".into());
                            };
                            rev_steps.reverse();
                            let mut resolved = Vec::with_capacity(rev_steps.len());
                            for (step_obj, step_field) in rev_steps {
                                resolved.push(self.resolve_field_layout(step_obj, step_field)?);
                            }
                            let (leaf_fidx, leaf_fl) = resolved.pop().unwrap();
                            let leaf_is_rc = leaf_fl.as_ref().is_some_and(|f| f.is_rc);
                            let leaf_ty = leaf_fl.as_ref().map(|f| f.ty.clone());
                            let rhs = if leaf_is_rc && *op == AssignOp::Set {
                                self.lower_expr_owned(value, leaf_ty.as_ref())?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(value, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                v
                            };
                            if self.terminated {
                                break;
                            }
                            // Ensure unique root owner and update root slot
                            let cur_root = self.load_ident_val(&vname)?;
                            let mut cur_h = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                cur_h, cur_root
                            ));
                            let rslot = self.var_ptrs[&vname].clone();
                            if self.inout_vars.contains(&vname) {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                    ai, rslot, ap, ai, cur_h, ap
                                ));
                            } else {
                                self.code
                                    .push_str(&format!("  store i64 {}, ptr {}\n", cur_h, rslot));
                            }
                            // Cascade COW uniqueness through each intermediate record field
                            for (mid_fidx, _) in resolved {
                                let child = self.fresh_tmp();
                                let uniq_child = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                    child, cur_h, mid_fidx,
                                    uniq_child, child,
                                    cur_h, mid_fidx, uniq_child
                                ));
                                cur_h = uniq_child;
                            }
                            let sk = leaf_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                            let is_flt = leaf_ty
                                .as_ref()
                                .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                || self.is_float_expr(value);
                            let new_fv = if *op == AssignOp::Set {
                                rhs
                            } else {
                                let cf = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                    cf, cur_h, leaf_fidx
                                ));
                                self.emit_compound_op_nsw(
                                    &cf,
                                    &rhs,
                                    *op,
                                    is_flt,
                                    sk,
                                    self.proved_no_overflow.contains(&span.start),
                                )
                            };
                            let setter = if *op != AssignOp::Set {
                                "@__tn_slot_set_prim"
                            } else if leaf_is_rc {
                                "@__tn_slot_set_rc"
                            } else {
                                "@__tn_slot_set_prim"
                            };
                            self.code.push_str(&format!(
                                "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                setter, cur_h, leaf_fidx, new_fv
                            ));
                        }
                    }
                    ExprKind::Index {
                        target: list_expr,
                        index,
                    } => {
                        let mut idx_temps = Vec::new();
                        let idx_v = self.lower_expr_borrowed(index, &mut idx_temps)?;
                        if self.terminated {
                            break;
                        }
                        self.flush_temps(&idx_temps);
                        match &list_expr.kind {
                            ExprKind::Ident(vname) => {
                                let arr_info = self
                                    .var_types
                                    .get(vname)
                                    .cloned()
                                    .and_then(|t| self.array_layout(&t));
                                if let Some((elem_ty, _len, stride, false)) = arr_info {
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_arr = self.load_ident_val(vname)?;
                                    let uniq_arr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                        uniq_arr, cur_arr
                                    ));
                                    let vslot = self.var_ptrs[vname].clone();
                                    if self.inout_vars.contains(vname) {
                                        let ai = self.fresh_tmp();
                                        let ap = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                            ai, vslot, ap, ai, uniq_arr, ap
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            uniq_arr, vslot
                                        ));
                                    }
                                    let base = self.fresh_tmp();
                                    let boff = self.fresh_tmp();
                                    let eptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                                        base, uniq_arr, boff, idx_v, stride, eptr, base, boff
                                    ));
                                    let sk = scalar_kind_of_ty(&elem_ty, self.alias_bases);
                                    let is_flt = is_float_type_expr(&elem_ty, self.alias_bases) || self.is_float_expr(value);
                                    let new_val = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let ce = self.emit_mem_load(&eptr, 0, &elem_ty, false)?;
                                        self.emit_compound_op(&ce, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_mem_store(&eptr, 0, &new_val, &elem_ty, false)?;
                                    self.flush_temps(&temps);
                                } else if let Some((vec_ty, elem_bytes, _)) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_simd_list_info(t))
                                {
                                    // Unboxed contiguous flat `List[SimdVec]` element store (zero heap boxing!)
                                    let mut temps = Vec::new();
                                    let vv = self.lower_simd_vec_reg(value, vec_ty, elem_bytes, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let base = self.fresh_tmp();
                                    let data = self.fresh_tmp();
                                    let ep = self.fresh_tmp();
                                    if self.proved_safe_indices.contains(&target.span.start) {
                                        self.code.push_str(&format!(
                                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  store {} {}, ptr {}, align 16, !tbaa !16\n",
                                            base, uniq_list, data, base, ep, vec_ty, data, idx_v, vec_ty, vv, ep
                                        ));
                                    } else {
                                        let ok_l = self.fresh_lbl("fset_ok");
                                        let end_l = self.fresh_lbl("fset_end");
                                        let lp = self.fresh_tmp();
                                        let len_v = self.fresh_tmp();
                                        let in_b = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp ult i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  store {} {}, ptr {}, align 16, !tbaa !16\n  br label %{}\n{}:\n",
                                            base, uniq_list, lp, base, len_v, lp, in_b, idx_v, len_v, in_b, ok_l, end_l,
                                            ok_l, data, base, ep, vec_ty, data, idx_v, vec_ty, vv, ep, end_l, end_l
                                        ));
                                    }
                                    self.flush_temps(&temps);
                                } else if let Some(is_signed) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_scalar2_list_info(t))
                                {
                                    let elem_ty = self
                                        .var_types
                                        .get(vname)
                                        .and_then(|t| self.list_elem_ty(t));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar2_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar2_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(is_signed) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_scalar4_list_info(t))
                                {
                                    let elem_ty = self
                                        .var_types
                                        .get(vname)
                                        .and_then(|t| self.list_elem_ty(t));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar4_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar4_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(pod_lay) = self
                                    .var_types
                                    .get(vname)
                                    .and_then(|t| self.flat_pod_record_list_info(t))
                                {
                                    let nfields = pod_lay.fields.len();
                                    self.slot_id += 1;
                                    let tmp_arr = format!("%fpodst_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        tmp_arr, nfields
                                    ));
                                    let fptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                        fptr, nfields, tmp_arr
                                    ));
                                    self.emit_eval_pod_into_fields_ptr(value, &fptr, &pod_lay)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                    self.emit_flat_pod_store_from_fields_ptr(
                                        &uniq_list, &idx_v, &fptr, nfields, is_safe,
                                    );
                                } else {
                                    let elem_ty = self
                                        .var_types
                                        .get(vname)
                                        .and_then(|t| self.list_elem_ty(t));
                                    let elem_is_rc = elem_ty
                                        .as_ref()
                                        .is_some_and(|et| self.type_is_rc(et))
                                        || self.expr_produces_rc(value);
                                    let rhs = if elem_is_rc && *op == AssignOp::Set {
                                        self.lower_expr_owned(value, elem_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = self.lower_expr_borrowed(value, &mut temps)?;
                                        if !self.terminated {
                                            self.flush_temps(&temps);
                                        }
                                        v
                                    };
                                    if self.terminated {
                                        break;
                                    }
                                    let cur_list = self.load_ident_val(vname)?;
                                    let is_always_uniq = self.always_unique_vars.contains(vname);
                                    let uniq_list = if is_always_uniq {
                                        cur_list
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_list
                                        ));
                                        let vslot = self.var_ptrs[vname].clone();
                                        if self.inout_vars.contains(vname) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    if elem_is_rc {
                                        self.code.push_str(&format!(
                                            "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                            uniq_list, RC_MASK_ALL as i64
                                        ));
                                    }
                                    let is_proved_safe =
                                        self.proved_safe_indices.contains(&target.span.start);
                                    let getter = if is_proved_safe {
                                        "@__tn_list_get_unchecked"
                                    } else if is_always_uniq {
                                        "@__tn_list_get_nonnull"
                                    } else {
                                        "@__tn_list_get"
                                    };
                                    let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                    let is_flt = elem_ty
                                        .as_ref()
                                        .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                        || self.is_float_expr(value);
                                    let new_val = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let ce = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 {}(i64 {}, i64 {})\n",
                                            ce, getter, uniq_list, idx_v
                                        ));
                                        self.emit_compound_op(&ce, &rhs, *op, is_flt, sk)
                                    };
                                    let setter = if *op != AssignOp::Set {
                                        if is_proved_safe {
                                            "@__tn_list_set_prim_unchecked"
                                        } else if is_always_uniq {
                                            "@__tn_list_set_prim_nonnull"
                                        } else {
                                            "@__tn_list_set_prim"
                                        }
                                    } else if elem_is_rc {
                                        "@__tn_list_set_rc"
                                    } else if elem_ty
                                        .as_ref()
                                        .is_some_and(|et| et.display_name() != "Any")
                                    {
                                        if is_proved_safe {
                                            "@__tn_list_set_prim_unchecked"
                                        } else if is_always_uniq {
                                            "@__tn_list_set_prim_nonnull"
                                        } else {
                                            "@__tn_list_set_prim"
                                        }
                                    } else {
                                        "@taut_rc_set_field"
                                    };
                                    self.code.push_str(&format!(
                                        "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                        setter, uniq_list, idx_v, new_val
                                    ));
                                }
                            }
                            ExprKind::Field { target: obj, field }
                                if matches!(&obj.kind, ExprKind::Ident(_)) =>
                            {
                                let ExprKind::Ident(vname) = &obj.kind else {
                                    unreachable!()
                                };
                                let (fidx, fl) = self.resolve_field_layout(obj, field)?;
                                let ensure_unique_owner_and_list = |this: &mut Self| -> Result<String, String> {
                                    let cur_obj = this.load_ident_val(vname)?;
                                    let owner_uniq = this.always_unique_vars.contains(vname)
                                        || this.cur_stack_promotable.contains(vname);
                                    let uniq_obj = if owner_uniq {
                                        cur_obj
                                    } else {
                                        let u = this.fresh_tmp();
                                        this.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_obj
                                        ));
                                        let vslot = this.var_ptrs[vname].clone();
                                        if this.inout_vars.contains(vname) {
                                            let ai = this.fresh_tmp();
                                            let ap = this.fresh_tmp();
                                            this.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, u, ap
                                            ));
                                        } else {
                                            this.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                u, vslot
                                            ));
                                        }
                                        u
                                    };
                                    let cur_list = this.fresh_tmp();
                                    this.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                        cur_list, uniq_obj, fidx
                                    ));
                                    if this.always_unique_fields.contains(&(vname.clone(), field.clone())) {
                                        Ok(cur_list)
                                    } else {
                                        let uniq_list = this.fresh_tmp();
                                        let chg = this.fresh_tmp();
                                        let wb_l = this.fresh_lbl("fldwb");
                                        let done_l = this.fresh_lbl("fldwbdone");
                                        this.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  {} = icmp ne i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n  br label %{}\n{}:\n",
                                            uniq_list, cur_list, chg, uniq_list, cur_list, chg, wb_l, done_l,
                                            wb_l, uniq_obj, fidx, uniq_list, done_l, done_l
                                        ));
                                        Ok(uniq_list)
                                    }
                                };
                                let is_safe = self.proved_safe_indices.contains(&target.span.start);
                                if let Some(is_signed) =
                                    fl.as_ref().and_then(|f| self.flat_scalar2_list_info(&f.ty))
                                {
                                    let elem_ty = fl.as_ref().and_then(|f| self.list_elem_ty(&f.ty));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar2_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar2_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(is_signed) =
                                    fl.as_ref().and_then(|f| self.flat_scalar4_list_info(&f.ty))
                                {
                                    let elem_ty = fl.as_ref().and_then(|f| self.list_elem_ty(&f.ty));
                                    let mut temps = Vec::new();
                                    let rhs = self.lower_expr_borrowed(value, &mut temps)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    let final_v = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let cur = self.emit_flat_scalar4_load(&uniq_list, &idx_v, is_signed, is_safe);
                                        let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                        let is_flt = elem_ty.as_ref().is_some_and(|t| is_float_type_expr(t, self.alias_bases));
                                        self.emit_compound_op(&cur, &rhs, *op, is_flt, sk)
                                    };
                                    self.emit_flat_scalar4_store(&uniq_list, &idx_v, &final_v, is_safe);
                                    self.flush_temps(&temps);
                                } else if let Some(pod_lay) =
                                    fl.as_ref().and_then(|f| self.flat_pod_record_list_info(&f.ty))
                                {
                                    let nfields = pod_lay.fields.len();
                                    self.slot_id += 1;
                                    let tmp_arr = format!("%fpodfst_{}", self.slot_id);
                                    self.entry_allocas.push_str(&format!(
                                        "  {} = alloca [{} x i64], align 8\n",
                                        tmp_arr, nfields
                                    ));
                                    let fptr = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                        fptr, nfields, tmp_arr
                                    ));
                                    self.emit_eval_pod_into_fields_ptr(value, &fptr, &pod_lay)?;
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    self.emit_flat_pod_store_from_fields_ptr(
                                        &uniq_list, &idx_v, &fptr, nfields, is_safe,
                                    );
                                } else {
                                    let elem_ty = fl.as_ref().and_then(|f| self.list_elem_ty(&f.ty));
                                    let elem_is_rc = elem_ty
                                        .as_ref()
                                        .is_some_and(|et| self.type_is_rc(et))
                                        || self.expr_produces_rc(value);
                                    let rhs = if elem_is_rc && *op == AssignOp::Set {
                                        self.lower_expr_owned(value, elem_ty.as_ref())?
                                    } else {
                                        let mut temps = Vec::new();
                                        let v = self.lower_expr_borrowed(value, &mut temps)?;
                                        if !self.terminated {
                                            self.flush_temps(&temps);
                                        }
                                        v
                                    };
                                    if self.terminated {
                                        break;
                                    }
                                    let uniq_list = ensure_unique_owner_and_list(self)?;
                                    if elem_is_rc {
                                        self.code.push_str(&format!(
                                            "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                            uniq_list, RC_MASK_ALL as i64
                                        ));
                                    }
                                    let sk = elem_ty.as_ref().and_then(|t| scalar_kind_of_ty(t, self.alias_bases));
                                    let is_flt = elem_ty
                                        .as_ref()
                                        .is_some_and(|t| is_float_type_expr(t, self.alias_bases))
                                        || self.is_float_expr(value);
                                    let getter = if is_safe {
                                        "@__tn_list_get_unchecked"
                                    } else {
                                        "@__tn_list_get"
                                    };
                                    let new_val = if *op == AssignOp::Set {
                                        rhs
                                    } else {
                                        let ce = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 {}(i64 {}, i64 {})\n",
                                            ce, getter, uniq_list, idx_v
                                        ));
                                        self.emit_compound_op(&ce, &rhs, *op, is_flt, sk)
                                    };
                                    let setter = if *op != AssignOp::Set {
                                        if is_safe { "@__tn_list_set_prim_unchecked" } else { "@__tn_list_set_prim" }
                                    } else if elem_is_rc {
                                        "@__tn_list_set_rc"
                                    } else if elem_ty
                                        .as_ref()
                                        .is_some_and(|et| et.display_name() != "Any")
                                    {
                                        if is_safe { "@__tn_list_set_prim_unchecked" } else { "@__tn_list_set_prim" }
                                    } else {
                                        "@taut_rc_set_field"
                                    };
                                    self.code.push_str(&format!(
                                        "  call void {}(i64 {}, i64 {}, i64 {})\n",
                                        setter, uniq_list, idx_v, new_val
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                },
                Stmt::Mutate { target, body, .. } => {
                    let v = target.as_str();
                    if self.var_ptrs.contains_key(v)
                        && !self.always_unique_vars.contains(v)
                        && !self.cur_stack_promotable.contains(v)
                        && !self.stack_promoted_locals.contains(v)
                        && self.var_types.get(v).is_some_and(|t| self.type_is_rc(t))
                        && block_keeps_unique(body, v)
                    {
                        let cur = self.load_ident_val(v)?;
                        let u = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                            u, cur
                        ));
                        let vslot = self.var_ptrs[v].clone();
                        if self.inout_vars.contains(v) {
                            let ai = self.fresh_tmp();
                            let ap = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                ai, vslot, ap, ai, u, ap
                            ));
                        } else {
                            self.code
                                .push_str(&format!("  store i64 {}, ptr {}\n", u, vslot));
                        }
                        let prev_uniq = self.always_unique_vars.clone();
                        self.always_unique_vars.insert(v.to_string());
                        let _ = self.lower_block(body, false, None)?;
                        self.always_unique_vars = prev_uniq;
                    } else {
                        let _ = self.lower_block(body, false, None)?;
                    }
                }
                Stmt::Phase { body, .. } => {
                    let _ = self.lower_block(body, false, None)?;
                }
                Stmt::Return { value, .. } => {
                    if let Some((sret_ptr, sret_lay)) = self.sret_out.clone() {
                        if let Some(e) = value {
                            self.emit_eval_pod_into_fields_ptr(e, &sret_ptr, &sret_lay)?;
                            if self.terminated {
                                break;
                            }
                        }
                        self.emit_cleanup_temp_scopes_from(0);
                        self.emit_cleanup_scopes_from(0, None);
                        if let Some(am) = &self.active_arena_mark {
                            self.code
                                .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
                        }
                        self.code.push_str("  ret void\n");
                        self.terminated = true;
                        break;
                    }
                    if self.opt_unboxed_ret {
                        let (is_some, payload) = match value {
                            Some(e) => {
                                let pair = self.emit_eval_opt_scalar(e)?;
                                if self.terminated {
                                    break;
                                }
                                pair
                            }
                            None => ("false".into(), "0".into()),
                        };
                        self.emit_cleanup_temp_scopes_from(0);
                        self.emit_cleanup_scopes_from(0, None);
                        if let Some(am) = &self.active_arena_mark {
                            self.code
                                .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
                        }
                        let r0 = self.fresh_tmp();
                        let r1 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = insertvalue {{ i1, i64 }} undef, i1 {}, 0\n  {} = insertvalue {{ i1, i64 }} {}, i64 {}, 1\n  ret {{ i1, i64 }} {}\n",
                            r0, is_some, r1, r0, payload, r1
                        ));
                        self.terminated = true;
                        break;
                    }
                    let mut move_skip_slot: Option<String> = None;
                    let ret_ty_opt = self.fn_ret_ty.clone();
                    let v = match value {
                        Some(e) => {
                            if self.fn_returns_rc {
                                if let ExprKind::Ident(rname) = &e.kind {
                                    if !self.inout_vars.contains(rname) {
                                        if let Some(slot) = self.var_ptrs.get(rname).cloned() {
                                            if self.find_owned_slot_in_scopes(&slot, 0) {
                                                move_skip_slot = Some(slot.clone());
                                                let lv = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = load i64, ptr {}\n",
                                                    lv, slot
                                                ));
                                                lv
                                            } else {
                                                self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                            }
                                        } else {
                                            self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                        }
                                    } else {
                                        self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                    }
                                } else {
                                    self.lower_expr_owned(e, ret_ty_opt.as_ref())?
                                }
                            } else {
                                let mut temps = Vec::new();
                                let val = self.lower_expr_borrowed(e, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                val
                            }
                        }
                        None => "0".into(),
                    };
                    if self.terminated {
                        break;
                    }
                    self.emit_cleanup_temp_scopes_from(0);
                    self.emit_cleanup_scopes_from(0, move_skip_slot.as_deref());
                    if let Some(am) = &self.active_arena_mark {
                        self.code
                            .push_str(&format!("  call void @taut_arena_exit(i64 {})\n", am));
                    }
                    if self.trace_active {
                        self.code.push_str("  call void @taut_trace_pop()\n");
                    }
                    self.code.push_str(&format!("  ret i64 {}\n", v));
                    self.terminated = true;
                    last = v;
                    break;
                }
                Stmt::Break { .. } => {
                    let (exit_lbl, rc_depth, temp_depth) = self
                        .loop_stack
                        .last()
                        .map(|l| (l.exit_lbl.clone(), l.rc_scope_depth, l.temp_scope_depth))
                        .ok_or_else(|| "`break` used outside of `while` loop".to_string())?;
                    self.emit_cleanup_temp_scopes_from(temp_depth);
                    self.emit_cleanup_scopes_from(rc_depth, None);
                    self.code.push_str(&format!("  br label %{}\n", exit_lbl));
                    self.terminated = true;
                    break;
                }
                Stmt::Continue { .. } => {
                    let (hdr_lbl, rc_depth, temp_depth) = self
                        .loop_stack
                        .last()
                        .map(|l| (l.hdr_lbl.clone(), l.rc_scope_depth, l.temp_scope_depth))
                        .ok_or_else(|| "`continue` used outside of `while` loop".to_string())?;
                    self.emit_cleanup_temp_scopes_from(temp_depth);
                    self.emit_cleanup_scopes_from(rc_depth, None);
                    self.code.push_str(&format!("  br label %{}\n", hdr_lbl));
                    self.terminated = true;
                    break;
                }
                Stmt::Assert { cond, span } => {
                    let mut temps = Vec::new();
                    let c = self.lower_expr_borrowed(cond, &mut temps)?;
                    if self.terminated {
                        break;
                    }
                    self.flush_temps(&temps);
                    let ok = self.fresh_tmp();
                    let fl = self.fresh_lbl("afail");
                    let cl = self.fresh_lbl("acont");
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_assert_fail(i64 {})\n  br label %{}\n{}:\n",
                        ok, c, ok, cl, fl, fl, span.line, cl, cl
                    ));
                }
                Stmt::While { cond, body, .. } => {
                    // Guarded loop-invariant `rc_ensure_unique` hoisting:
                    // When `cond` is side-effect-free and `body` mutates `xs[i] = ...` or
                    // `rec.field[i] = ...` without ever aliasing or reassigning those containers,
                    // hoist a SINGLE `@__tn_rc_ensure_unique` into a guarded preheader (entered
                    // only if `cond` holds on iteration 0 -> zero COW on 0-iteration loops!) and
                    // mark them unique inside the loop body.
                    let mut hoist_vars: Vec<String> = Vec::new();
                    let mut hoist_fields: Vec<(String, String, usize)> = Vec::new();
                    if expr_is_pure_loop_cond(cond) {
                        let mut cand_vars = BTreeSet::new();
                        let mut cand_fields = BTreeSet::new();
                        collect_loop_index_mutated_targets(body, &mut cand_vars, &mut cand_fields);
                        for v in cand_vars {
                            if !self.always_unique_vars.contains(&v)
                                && self.var_ptrs.contains_key(&v)
                                && self.var_types.get(&v).is_some_and(|t| self.list_elem_ty(t).is_some())
                                && expr_keeps_unique(cond, &v)
                                && block_keeps_unique(body, &v)
                            {
                                hoist_vars.push(v);
                            }
                        }
                        for (owner, field) in cand_fields {
                            if self.always_unique_fields.contains(&(owner.clone(), field.clone()))
                                || !self.var_ptrs.contains_key(&owner)
                            {
                                continue;
                            }
                            let owner_expr = Expr {
                                kind: ExprKind::Ident(owner.clone()),
                                span: cond.span,
                            };
                            let Ok((fidx, Some(fl))) = self.resolve_field_layout(&owner_expr, &field) else {
                                continue;
                            };
                            if self.list_elem_ty(&fl.ty).is_none() {
                                continue;
                            }
                            if expr_keeps_unique(cond, &owner)
                                && block_keeps_unique(body, &owner)
                                && field_keeps_unique_in_expr(cond, &owner, &field)
                                && field_keeps_unique_in_block(body, &owner, &field)
                            {
                                hoist_fields.push((owner, field, fidx));
                            }
                        }
                    }

                    let hdr = self.fresh_lbl("whdr");
                    let lp = self.fresh_lbl("wbody");
                    let ex = self.fresh_lbl("wexit");
                    let prev_unique_vars = self.always_unique_vars.clone();
                    let prev_unique_fields = self.always_unique_fields.clone();
                    let prev_flat_pod_cache = self.flat_pod_push_cache.clone();

                    // Loop-level `(len, cap_elems)` register cache for fresh unique Flat POD lists
                    // whose only use inside `while` is `xs = push(xs, PodLit { ... })` (no reads in
                    // `cond`, no reads/escapes/returns/breaks in `body`). Promotes `obj->len` and
                    // `obj->cap` out of heap memory into SSA registers across all iterations!
                    let mut cached_flat_pods: Vec<(String, String, String)> = Vec::new();
                    for v in self.known_flat_pod_list_vars.clone() {
                        if !self.always_unique_vars.contains(&v)
                            || self.inout_vars.contains(&v)
                            || !self.var_ptrs.contains_key(&v)
                            || self.flat_pod_push_cache.contains_key(&v)
                        {
                            continue;
                        }
                        let Some(pod_lay) = self
                            .var_types
                            .get(&v)
                            .and_then(|t| self.flat_pod_record_list_info(t))
                        else {
                            continue;
                        };
                        let nfields = pod_lay.fields.len();
                        if nfields == 0
                            || count_ident_occurrences_expr(cond, &v) != 0
                            || !block_only_pushes_pod_record_lit(body, &v)
                        {
                            continue;
                        }
                        self.slot_id += 1;
                        let len_slot = format!("%fpod_len_{}", self.slot_id);
                        let cap_slot = format!("%fpod_cap_{}", self.slot_id);
                        self.entry_allocas.push_str(&format!(
                            "  {} = alloca i64, align 8\n  {} = alloca i64, align 8\n",
                            len_slot, cap_slot
                        ));
                        let init_xs = self.load_ident_val(&v)?;
                        let init_obj = self.fresh_tmp();
                        let init_lp = self.fresh_tmp();
                        let init_len = self.fresh_tmp();
                        let init_cp = self.fresh_tmp();
                        let init_cap_w = self.fresh_tmp();
                        let init_cap_e = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  store i64 {}, ptr {}, align 8\n  {} = getelementptr inbounds i8, ptr {}, i64 24\n  {} = load i64, ptr {}, align 8, !tbaa !12\n  {} = udiv i64 {}, {}\n  store i64 {}, ptr {}, align 8\n",
                            init_obj, init_xs,
                            init_lp, init_obj, init_len, init_lp, init_len, len_slot,
                            init_cp, init_obj, init_cap_w, init_cp,
                            init_cap_e, init_cap_w, nfields, init_cap_e, cap_slot
                        ));
                        self.flat_pod_push_cache
                            .insert(v.clone(), (len_slot.clone(), cap_slot.clone()));
                        cached_flat_pods.push((v, len_slot, cap_slot));
                    }

                    if !hoist_vars.is_empty() || !hoist_fields.is_empty() {
                        let prehdr = self.fresh_lbl("wpre");
                        let mut e_temps = Vec::new();
                        let ec = self.lower_expr_borrowed(cond, &mut e_temps)?;
                        if self.terminated {
                            self.flat_pod_push_cache = prev_flat_pod_cache;
                            break;
                        }
                        self.flush_temps(&e_temps);
                        let ecmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            ecmp, ec, ecmp, prehdr, ex, prehdr
                        ));
                        let mut hoisted_owners = BTreeSet::new();
                        for v in &hoist_vars {
                            let cur = self.load_ident_val(v)?;
                            let u = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                u, cur
                            ));
                            let vslot = self.var_ptrs[v].clone();
                            if self.inout_vars.contains(v) {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                    ai, vslot, ap, ai, u, ap
                                ));
                            } else {
                                self.code.push_str(&format!("  store i64 {}, ptr {}\n", u, vslot));
                            }
                            self.always_unique_vars.insert(v.clone());
                        }
                        for (owner, field, fidx) in &hoist_fields {
                            let uniq_owner = if self.always_unique_vars.contains(owner)
                                || self.cur_stack_promotable.contains(owner)
                                || hoisted_owners.contains(owner)
                            {
                                self.load_ident_val(owner)?
                            } else {
                                let cur = self.load_ident_val(owner)?;
                                let u = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                    u, cur
                                ));
                                let vslot = self.var_ptrs[owner].clone();
                                if self.inout_vars.contains(owner) {
                                    let ai = self.fresh_tmp();
                                    let ap = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                        ai, vslot, ap, ai, u, ap
                                    ));
                                } else {
                                    self.code.push_str(&format!("  store i64 {}, ptr {}\n", u, vslot));
                                }
                                hoisted_owners.insert(owner.clone());
                                self.always_unique_vars.insert(owner.clone());
                                u
                            };
                            let cur_l = self.fresh_tmp();
                            let uniq_l = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                cur_l, uniq_owner, fidx, uniq_l, cur_l, uniq_owner, fidx, uniq_l
                            ));
                            self.always_unique_fields.insert((owner.clone(), field.clone()));
                        }
                        self.code.push_str(&format!("  br label %{}\n{}:\n", lp, hdr));
                        let mut ctemps = Vec::new();
                        let c = self.lower_expr_borrowed(cond, &mut ctemps)?;
                        if self.terminated {
                            self.always_unique_vars = prev_unique_vars;
                            self.always_unique_fields = prev_unique_fields;
                            self.flat_pod_push_cache = prev_flat_pod_cache;
                            break;
                        }
                        self.flush_temps(&ctemps);
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            cmp, c, cmp, lp, ex, lp
                        ));
                    } else {
                        self.code.push_str(&format!("  br label %{}\n{}:\n", hdr, hdr));
                        let mut ctemps = Vec::new();
                        let c = self.lower_expr_borrowed(cond, &mut ctemps)?;
                        if self.terminated {
                            self.flat_pod_push_cache = prev_flat_pod_cache;
                            break;
                        }
                        self.flush_temps(&ctemps);
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            cmp, c, cmp, lp, ex, lp
                        ));
                    }

                    self.loop_stack.push(LlvmLoopCtx {
                        hdr_lbl: hdr.clone(),
                        exit_lbl: ex.clone(),
                        rc_scope_depth: self.rc_scopes.len(),
                        temp_scope_depth: self.temp_rc_scopes.len(),
                    });
                    let _ = self.lower_block(body, false, None)?;
                    self.loop_stack.pop();
                    self.always_unique_vars = prev_unique_vars;
                    self.always_unique_fields = prev_unique_fields;
                    self.flat_pod_push_cache = prev_flat_pod_cache;
                    if !self.terminated {
                        if self.cur_fn_preemptible {
                            let pf = self.fresh_tmp();
                            let need = self.fresh_tmp();
                            let pslow = self.fresh_lbl("preempt_slow");
                            self.code.push_str(&format!(
                                "  {} = load atomic i32, ptr @taut_preempt_flag monotonic, align 4\n  {} = icmp ne i32 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_sched_preempt_point()\n  br label %{}\n",
                                pf, need, pf, need, pslow, hdr, pslow, hdr
                            ));
                        } else {
                            self.code.push_str(&format!("  br label %{}\n", hdr));
                        }
                    }
                    self.terminated = false;
                    self.code.push_str(&format!("{}:\n", ex));
                    for (v, len_slot, _cap_slot) in &cached_flat_pods {
                        let ex_xs = self.load_ident_val(v)?;
                        let ex_obj = self.fresh_tmp();
                        let ex_lp = self.fresh_tmp();
                        let ex_len = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8\n  store i64 {}, ptr {}, align 8, !tbaa !8\n",
                            ex_obj, ex_xs, ex_lp, ex_obj, ex_len, len_slot, ex_len, ex_lp
                        ));
                    }
                }
                Stmt::Expr { expr, .. } => {
                    last = self.lower_expr_discarded(expr)?;
                }
                Stmt::LetTuple { .. } | Stmt::For { .. } | Stmt::Defer { .. } | Stmt::Ghost { .. } => {}
            }
        }

        let mut move_skip_slot: Option<String> = None;
        if !self.terminated {
            if let Some(tail) = &blk.tail {
                if want_owned_tail {
                    if let ExprKind::Ident(tname) = &tail.kind {
                        if !self.inout_vars.contains(tname) {
                            if let Some(slot) = self.var_ptrs.get(tname).cloned() {
                                if self.find_owned_slot_in_scopes(&slot, scope_idx) {
                                    move_skip_slot = Some(slot.clone());
                                    let lv = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = load i64, ptr {}\n",
                                        lv, slot
                                    ));
                                    last = lv;
                                } else {
                                    last = self.lower_expr_owned(tail, expected_tail_ty)?;
                                }
                            } else {
                                last = self.lower_expr_owned(tail, expected_tail_ty)?;
                            }
                        } else {
                            last = self.lower_expr_owned(tail, expected_tail_ty)?;
                        }
                    } else {
                        last = self.lower_expr_owned(tail, expected_tail_ty)?;
                    }
                } else {
                    last = self.lower_expr_discarded(tail)?;
                }
            }
            if !self.terminated {
                self.emit_cleanup_scopes_from(scope_idx, move_skip_slot.as_deref());
            }
        }

        self.rc_scopes.pop();
        self.stack_rc_scopes.pop();
        self.restore_lexical(saved);
        Ok(last)
    }

}
