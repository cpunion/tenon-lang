use super::*;

impl<'a> LlvmFnGen<'a> {
    pub(super) fn lower_expr_owned(
        &mut self,
        expr: &Expr,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        match &expr.kind {
            ExprKind::Ident(s) => {
                if s == "self" {
                    if let Some(sv) = self.self_var.clone() {
                        let slot = self.var_ptrs[&sv].clone();
                        let v = self.fresh_tmp();
                        self.code
                            .push_str(&format!("  {} = load i64, ptr {}\n", v, slot));
                        return Ok(v);
                    }
                }
                if s == "None" {
                    return Ok(self.emit_unit_enum_const(TAG_NONE));
                }
                if let Some(&tag) = self.enum_tags.get(s) {
                    if !self.var_ptrs.contains_key(s) {
                        return Ok(self.emit_unit_enum_const(tag));
                    }
                }
                let v = self.load_ident_val(s)?;
                let any_into_rc = self
                    .var_types
                    .get(s)
                    .is_some_and(|t| matches!(t, TypeExpr::Named { name, .. } if name == "Any"))
                    && expected_ty.is_some_and(|et| self.type_is_rc(et));
                if self.is_rc_ident(s) || any_into_rc {
                    if self.owned_rc_vars.contains(s)
                        && !self.inout_vars.contains(s)
                        && expr.span.start > 0
                        && self.cur_last_use_move_spans.contains(&expr.span.start)
                    {
                        if let Some(slot) = self.var_ptrs.get(s) {
                            self.code.push_str(&format!("  store i64 0, ptr {}\n", slot));
                        }
                        return Ok(v);
                    }
                    let inc = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = call i64 @__tn_rc_inc(i64 {})\n", inc, v));
                    Ok(inc)
                } else {
                    Ok(v)
                }
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    let key = format!("{}.{}", ename, field);
                    if let Some(&tag) = self.enum_tags.get(&key) {
                        return Ok(self.emit_unit_enum_const(tag));
                    }
                }
                let c_field_info = match resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases) {
                    TypeExpr::Named { name: rname, .. } => self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                        .cloned(),
                    _ => None,
                };
                if let Some(cfl) = c_field_info {
                    if let ExprKind::Ident(vname) = &target.kind {
                        if let Some((stk_arr, nwords)) = self.stack_cstruct_allocas.get(vname).cloned() {
                            let dp = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n",
                                dp, nwords, stk_arr
                            ));
                            return self.emit_mem_load_ptr(&dp, cfl.byte_offset as i64, &cfl.ty, false);
                        }
                    }
                    let mut temps = Vec::new();
                    let obj = self.lower_expr_borrowed(target, &mut temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        base, obj
                    ));
                    let val = self.emit_mem_load(&base, cfl.byte_offset as i64, &cfl.ty, false)?;
                    self.flush_temps(&temps);
                    return Ok(val);
                }
                let (idx, fl) = self.resolve_field_layout(target, field)?;
                if let ExprKind::Ident(vname) = &target.kind {
                    if let Some((stk_arr, nwords)) = self.stack_record_allocas.get(vname).cloned() {
                        let fp = self.fresh_tmp();
                        let mut res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n",
                            fp, nwords, stk_arr, 5 + idx, res, fp
                        ));
                        if fl.as_ref().is_some_and(|f| f.is_rc) {
                            let inc = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                                inc, res
                            ));
                            res = inc;
                        }
                        return Ok(res);
                    }
                }
                let mut temps = Vec::new();
                let obj = self.lower_expr_borrowed(target, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, obj, idx
                ));
                if fl.as_ref().is_some_and(|f| f.is_rc) {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Index { target, index } => {
                let target_ty = self.infer_expr_type(target);
                if let Some((elem_ty, _len, stride, false)) = self.array_layout(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let base = self.fresh_tmp();
                    let boff = self.fresh_tmp();
                    let eptr = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                        base, t, boff, i, stride, eptr, base, boff
                    ));
                    let res = self.emit_mem_load(&eptr, 0, &elem_ty, false)?;
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                if let Some((vec_ty, elem_bytes, _)) = self.flat_simd_list_info(&target_ty) {
                    let mut temps = Vec::new();
                    let vv = self.lower_simd_vec_reg(expr, vec_ty, elem_bytes, &mut temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let obj = self.fresh_tmp();
                    let di = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  store {} {}, ptr {}, align 8\n",
                        obj, elem_bytes, di, obj, dp, di, vec_ty, vv, dp
                    ));
                    self.flush_temps(&temps);
                    return Ok(obj);
                }
                if let Some(is_signed) = self.flat_scalar2_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let res = self.emit_flat_scalar2_load(&t, &i, is_signed, is_safe);
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                if let Some(is_signed) = self.flat_scalar4_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let res = self.emit_flat_scalar4_load(&t, &i, is_signed, is_safe);
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                if let Some(pod_lay) = self.flat_pod_record_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let res = self.emit_flat_pod_load_heap(&t, &i, &pod_lay, is_safe);
                    self.flush_temps(&itemps);
                    self.flush_temps(&ttemps);
                    return Ok(res);
                }
                let elem_is_rc = self
                    .list_elem_ty(&target_ty)
                    .is_some_and(|et| self.type_is_rc(&et));
                let mut ttemps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let i = self.lower_expr_borrowed(index, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_list_get(i64 {}, i64 {})\n",
                    res, t, i
                ));
                if elem_is_rc {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&itemps);
                self.flush_temps(&ttemps);
                Ok(res)
            }
            ExprKind::TupleIndex { target, index } => {
                let elem_is_rc = match resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases) {
                    TypeExpr::Tuple(es, _) => es.get(*index).is_some_and(|et| self.type_is_rc(et)),
                    _ => expected_ty.is_some_and(|t| self.type_is_rc(t)),
                };
                let mut temps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, t, index
                ));
                if elem_is_rc {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(f) if f == "__closure_get") && args.len() == 2 =>
            {
                let mut ttemps = Vec::new();
                let env = self.lower_expr_borrowed(&args[0].value, &mut ttemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let idx = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                let mut res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, env, idx
                ));
                if expected_ty.is_some_and(|t| self.type_is_rc(t)) {
                    let inc = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_rc_inc(i64 {})\n",
                        inc, res
                    ));
                    res = inc;
                }
                self.flush_temps(&itemps);
                self.flush_temps(&ttemps);
                Ok(res)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let fallback = expected_ty.is_none().then(|| self.infer_expr_type(expr));
                self.lower_if(
                    cond,
                    then_block,
                    else_branch.as_deref(),
                    true,
                    expected_ty.or(fallback.as_ref()),
                )
            }
            ExprKind::Match { scrutinee, arms } => {
                let fallback = expected_ty.is_none().then(|| self.infer_expr_type(expr));
                self.lower_match(scrutinee, arms, true, expected_ty.or(fallback.as_ref()))
            }
            ExprKind::Block(blk) | ExprKind::Unsafe(blk) => self.lower_block(blk, true, expected_ty),
            _ => self.lower_expr_fresh(expr, expected_ty),
        }
    }

    pub(super) fn lower_expr_discarded(&mut self, expr: &Expr) -> Result<String, String> {
        match &expr.kind {
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => self.lower_if(cond, then_block, else_branch.as_deref(), false, None),
            ExprKind::Match { scrutinee, arms } => self.lower_match(scrutinee, arms, false, None),
            ExprKind::Block(blk) | ExprKind::Unsafe(blk) => self.lower_block(blk, false, None),
            ExprKind::Call { callee, args }
                if matches!(&callee.kind, ExprKind::Ident(fname) if self.opt_unboxed_fns.contains(fname)) =>
            {
                if let ExprKind::Ident(fname) = &callee.kind {
                    let _ = self.emit_direct_call_common(fname, args, DirectCallMode::OptUnboxed)?;
                }
                Ok("0".into())
            }
            _ => {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(expr, &mut temps)?;
                if !self.terminated {
                    self.flush_temps(&temps);
                }
                Ok(v)
            }
        }
    }

    pub(super) fn lower_expr_borrowed(
        &mut self,
        expr: &Expr,
        temps: &mut Vec<String>,
    ) -> Result<String, String> {
        match &expr.kind {
            ExprKind::Int(n) => Ok(n.to_string()),
            ExprKind::Float(x) => Ok((x.to_bits() as i64).to_string()),
            ExprKind::Bool(b) => Ok(if *b { "1" } else { "0" }.into()),
            ExprKind::Str(s) => {
                let gname = self.intern_string_global(s);
                let obj = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = ptrtoint ptr @{} to i64\n", obj, gname));
                Ok(obj)
            }
            ExprKind::Ident(s) => {
                if s == "self" {
                    if let Some(sv) = self.self_var.clone() {
                        let slot = self.var_ptrs[&sv].clone();
                        let v = self.fresh_tmp();
                        self.code
                            .push_str(&format!("  {} = load i64, ptr {}\n", v, slot));
                        return Ok(v);
                    }
                }
                if s == "None" {
                    return Ok(self.emit_unit_enum_const(TAG_NONE));
                }
                if let Some(&tag) = self.enum_tags.get(s) {
                    if !self.var_ptrs.contains_key(s) {
                        let v = self.emit_unit_enum_const(tag);
                        if self.drop_tags.contains(&tag) {
                            temps.push(v.clone());
                        }
                        return Ok(v);
                    }
                }
                self.load_ident_val(s)
            }
            ExprKind::Field { target, field } => {
                if let ExprKind::Ident(ename) = &target.kind {
                    let key = format!("{}.{}", ename, field);
                    if let Some(&tag) = self.enum_tags.get(&key) {
                        let v = self.emit_unit_enum_const(tag);
                        if self.drop_tags.contains(&tag) {
                            temps.push(v.clone());
                        }
                        return Ok(v);
                    }
                }
                let c_field_info = match resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases) {
                    TypeExpr::Named { name: rname, .. } => self
                        .records
                        .get(&rname)
                        .and_then(|rl| rl.c_layout.as_ref())
                        .and_then(|cl| cl.fields.iter().find(|f| f.name == *field))
                        .cloned(),
                    _ => None,
                };
                if let Some(cfl) = c_field_info {
                    if let ExprKind::Ident(vname) = &target.kind {
                        if let Some((stk_arr, nwords)) = self.stack_cstruct_allocas.get(vname).cloned() {
                            let dp = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 5\n",
                                dp, nwords, stk_arr
                            ));
                            let val = self.emit_mem_load_ptr(&dp, cfl.byte_offset as i64, &cfl.ty, false)?;
                            if self.is_c_value_type(&cfl.ty) {
                                temps.push(val.clone());
                            }
                            return Ok(val);
                        }
                    }
                    let obj = self.lower_expr_borrowed(target, temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        base, obj
                    ));
                    let val = self.emit_mem_load(&base, cfl.byte_offset as i64, &cfl.ty, false)?;
                    if self.is_c_value_type(&cfl.ty) {
                        temps.push(val.clone());
                    }
                    return Ok(val);
                }
                // Direct scalar field load from flat inline `List[PodRecord]` (`xs[i].field`) -> ZERO record allocation!
                if let ExprKind::Index { target: list_e, index: idx_e } = &target.kind {
                    if let Some(pod_lay) = self.flat_pod_record_list_info(&self.infer_expr_type(list_e)) {
                        if let Some((fidx, _)) = pod_lay
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, f)| f.name == *field)
                        {
                            let mut ttemps = Vec::new();
                            let t = self.lower_expr_borrowed(list_e, &mut ttemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ttemps);
                            let mut itemps = Vec::new();
                            let i = self.lower_expr_borrowed(idx_e, &mut itemps)?;
                            let ttemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            temps.extend(ttemps);
                            temps.extend(itemps);
                            let is_safe = self.proved_safe_indices.contains(&target.span.start);
                            return Ok(self.emit_flat_pod_field_load(
                                &t,
                                &i,
                                pod_lay.fields.len(),
                                fidx,
                                is_safe,
                            ));
                        }
                    }
                }
                let (idx, _) = self.resolve_field_layout(target, field)?;
                if let ExprKind::Ident(vname) = &target.kind {
                    if let Some((stk_arr, nwords)) = self.stack_record_allocas.get(vname).cloned() {
                        let fp = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n",
                            fp, nwords, stk_arr, 5 + idx, res, fp
                        ));
                        return Ok(res);
                    }
                }
                let obj = self.lower_expr_borrowed(target, temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, obj, idx
                ));
                Ok(res)
            }
            ExprKind::Index { target, index } => {
                let target_ty = self.infer_expr_type(target);
                if let Some((elem_ty, _len, stride, false)) = self.array_layout(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let base = self.fresh_tmp();
                    let boff = self.fresh_tmp();
                    let eptr = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                        base, t, boff, i, stride, eptr, base, boff
                    ));
                    let val = self.emit_mem_load(&eptr, 0, &elem_ty, false)?;
                    if self.is_c_value_type(&elem_ty) {
                        temps.push(val.clone());
                    }
                    return Ok(val);
                }
                if let Some((vec_ty, elem_bytes, _)) = self.flat_simd_list_info(&target_ty) {
                    let vv = self.lower_simd_vec_reg(expr, vec_ty, elem_bytes, temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let obj = self.fresh_tmp();
                    let di = self.fresh_tmp();
                    let dp = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n  {} = inttoptr i64 {} to ptr\n  store {} {}, ptr {}, align 8\n",
                        obj, elem_bytes, di, obj, dp, di, vec_ty, vv, dp
                    ));
                    temps.push(obj.clone());
                    return Ok(obj);
                }
                if let Some(is_signed) = self.flat_scalar2_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    return Ok(self.emit_flat_scalar2_load(&t, &i, is_signed, is_safe));
                }
                if let Some(is_signed) = self.flat_scalar4_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    return Ok(self.emit_flat_scalar4_load(&t, &i, is_signed, is_safe));
                }
                if let Some(pod_lay) = self.flat_pod_record_list_info(&target_ty) {
                    let mut ttemps = Vec::new();
                    let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    self.temp_rc_scopes.push(ttemps);
                    let mut itemps = Vec::new();
                    let i = self.lower_expr_borrowed(index, &mut itemps)?;
                    let ttemps = self.temp_rc_scopes.pop().unwrap();
                    if self.terminated {
                        return Ok("0".into());
                    }
                    temps.extend(ttemps);
                    temps.extend(itemps);
                    let is_safe = self.proved_safe_indices.contains(&expr.span.start);
                    let obj = self.emit_flat_pod_load_heap(&t, &i, &pod_lay, is_safe);
                    temps.push(obj.clone());
                    return Ok(obj);
                }
                let is_proved_safe = self.proved_safe_indices.contains(&expr.span.start);
                let is_nonnull = matches!(&target.kind, ExprKind::Ident(n) if self.always_unique_vars.contains(n));
                let mut ttemps = Vec::new();
                let t = self.lower_expr_borrowed(target, &mut ttemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ttemps);
                let mut itemps = Vec::new();
                let i = self.lower_expr_borrowed(index, &mut itemps)?;
                let ttemps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                temps.extend(ttemps);
                temps.extend(itemps);
                let res = self.fresh_tmp();
                let getter = if is_proved_safe {
                    "@__tn_list_get_unchecked"
                } else if is_nonnull {
                    "@__tn_list_get_nonnull"
                } else {
                    "@__tn_list_get"
                };
                self.code.push_str(&format!(
                    "  {} = call i64 {}(i64 {}, i64 {})\n",
                    res, getter, t, i
                ));
                Ok(res)
            }
            ExprKind::TupleIndex { target, index } => {
                let t = self.lower_expr_borrowed(target, temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                    res, t, index
                ));
                Ok(res)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let want_owned = self.expr_produces_rc(expr);
                let v = self.lower_if(cond, then_block, else_branch.as_deref(), want_owned, None)?;
                if want_owned && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
            ExprKind::Match { scrutinee, arms } => {
                let want_owned = self.expr_produces_rc(expr);
                let inferred = want_owned.then(|| self.infer_expr_type(expr));
                let v = self.lower_match(scrutinee, arms, want_owned, inferred.as_ref())?;
                if want_owned && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
            ExprKind::Block(blk) | ExprKind::Unsafe(blk) => {
                let want_owned = self.expr_produces_rc(expr);
                let v = self.lower_block(blk, want_owned, None)?;
                if want_owned && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
            ExprKind::Call { callee, args }
                if args.len() == 1
                    && matches!(
                        &callee.kind,
                        ExprKind::Ident(f) if f == "text_cstr_ptr" || f == "bytes_ptr" || f == "list_data_ptr"
                    ) =>
            {
                let ExprKind::Ident(fname) = &callee.kind else {
                    unreachable!()
                };
                // Keep the backing Text/Bytes/List temporary alive in caller's `temps`
                // until the enclosing call completes (prevents UAF on dynamic buffers)!
                let arg_v = self.lower_expr_borrowed(&args[0].value, temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let csym = if fname == "text_cstr_ptr" {
                    "taut_text_cstr_ptr"
                } else if fname == "list_data_ptr" {
                    "taut_list_data_ptr"
                } else {
                    "taut_bytes_ptr"
                };
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @{}(i64 {})\n",
                    res, csym, arg_v
                ));
                Ok(res)
            }
            _ => {
                let v = self.lower_expr_fresh(expr, None)?;
                if self.expr_produces_rc(expr) && !self.terminated {
                    temps.push(v.clone());
                }
                Ok(v)
            }
        }
    }

    pub(super) fn lower_if(
        &mut self,
        cond: &Expr,
        then_block: &Block,
        else_branch: Option<&Expr>,
        want_owned: bool,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        let mut ctemps = Vec::new();
        let c = self.lower_expr_borrowed(cond, &mut ctemps)?;
        if self.terminated {
            return Ok(c);
        }
        self.flush_temps(&ctemps);

        let cmp = self.fresh_tmp();
        self.slot_id += 1;
        let res_slot = format!("%ifres_{}", self.slot_id);
        self.entry_allocas.push_str(&format!(
            "  {} = alloca i64\n  store i64 0, ptr {}\n",
            res_slot, res_slot
        ));
        let tl = self.fresh_lbl("then");
        let el = self.fresh_lbl("else");
        let ml = self.fresh_lbl("endif");
        self.code.push_str(&format!(
            "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
            cmp, c, cmp, tl, el, tl
        ));
        let tv = self.lower_block(then_block, want_owned, expected_ty)?;
        let then_term = self.terminated;
        if !then_term {
            self.code.push_str(&format!(
                "  store i64 {}, ptr {}\n  br label %{}\n",
                tv, res_slot, ml
            ));
        }
        self.terminated = false;
        self.code.push_str(&format!("{}:\n", el));
        let ev = match else_branch {
            Some(eb) => {
                if want_owned {
                    self.lower_expr_owned(eb, expected_ty)?
                } else {
                    let mut etemps = Vec::new();
                    let v = self.lower_expr_borrowed(eb, &mut etemps)?;
                    if !self.terminated {
                        self.flush_temps(&etemps);
                    }
                    v
                }
            }
            None => "0".into(),
        };
        let else_term = self.terminated;
        if !else_term {
            self.code.push_str(&format!(
                "  store i64 {}, ptr {}\n  br label %{}\n",
                ev, res_slot, ml
            ));
        }
        self.code.push_str(&format!("{}:\n", ml));
        if then_term && else_term {
            self.code.push_str("  unreachable\n");
            self.terminated = true;
            return Ok("0".into());
        }
        self.terminated = false;
        let out = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
        Ok(out)
    }

    pub(super) fn emit_pattern_check(
        &mut self,
        val: &str,
        ty: &TypeExpr,
        pat: &Pattern,
        fail_lbl: &str,
        bindings: &mut Vec<(String, String, TypeExpr)>,
    ) -> Result<(), String> {
        let base = resolve_alias_ty(ty, self.alias_bases);
        match pat {
            Pattern::Wildcard(_) => Ok(()),
            Pattern::Ident(name, _) => {
                if name != "_" {
                    bindings.push((name.clone(), val.to_string(), ty.clone()));
                }
                Ok(())
            }
            Pattern::Int(n, _) => {
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    eq, val, n, eq, ok_l, fail_lbl, ok_l
                ));
                Ok(())
            }
            Pattern::Bool(b, _) => {
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    eq,
                    val,
                    if *b { 1 } else { 0 },
                    eq,
                    ok_l,
                    fail_lbl,
                    ok_l
                ));
                Ok(())
            }
            Pattern::Str(s, _) => {
                let gname = self.intern_string_global(s);
                let ptxt = self.fresh_tmp();
                let teq = self.fresh_tmp();
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("pok");
                self.code.push_str(&format!(
                    "  {} = ptrtoint ptr @{} to i64\n  {} = call i64 @__tn_text_eq(i64 {}, i64 {})\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    ptxt, gname, teq, val, ptxt, eq, teq, eq, ok_l, fail_lbl, ok_l
                ));
                Ok(())
            }
            Pattern::Tuple(subpats, _) => {
                let elems = match &base {
                    TypeExpr::Tuple(es, _) => es.clone(),
                    _ => Vec::new(),
                };
                for (idx, sp) in subpats.iter().enumerate() {
                    if matches!(sp, Pattern::Wildcard(_)) {
                        continue;
                    }
                    let ev = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                        ev, val, idx
                    ));
                    let ety = elems.get(idx).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.emit_pattern_check(&ev, &ety, sp, fail_lbl, bindings)?;
                }
                Ok(())
            }
            Pattern::Variant { name, binding, .. } => {
                let t = *self
                    .enum_tags
                    .get(name)
                    .ok_or_else(|| format!("unknown variant `{}` in LLVM match", name))?;
                let tg = self.fresh_tmp();
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("vok");
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_rc_tag(i64 {})\n  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    tg, val, eq, tg, t, eq, ok_l, fail_lbl, ok_l
                ));
                if let Some(bn) = binding {
                    if bn != "_" {
                        let pay = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n",
                            pay, val
                        ));
                        let bty = self.infer_match_binding_type(ty, name);
                        bindings.push((bn.clone(), pay, bty));
                    }
                }
                Ok(())
            }
            Pattern::VariantMulti { name, patterns, .. } => {
                let t = *self
                    .enum_tags
                    .get(name)
                    .ok_or_else(|| format!("unknown variant `{}` in LLVM match", name))?;
                let tg = self.fresh_tmp();
                let eq = self.fresh_tmp();
                let ok_l = self.fresh_lbl("vok");
                self.code.push_str(&format!(
                    "  {} = call i64 @__tn_rc_tag(i64 {})\n  {} = icmp eq i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    tg, val, eq, tg, t, eq, ok_l, fail_lbl, ok_l
                ));
                let ptys = self.resolve_variant_payload_tys(&base, name);
                for (idx, sp) in patterns.iter().enumerate() {
                    if matches!(sp, Pattern::Wildcard(_)) {
                        continue;
                    }
                    let fv = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                        fv, val, idx
                    ));
                    let pty = ptys.get(idx).cloned().unwrap_or_else(|| named_ty("Any"));
                    self.emit_pattern_check(&fv, &pty, sp, fail_lbl, bindings)?;
                }
                Ok(())
            }
        }
    }

    pub(super) fn lower_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        want_owned: bool,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        let scrutinee_ty = self.infer_expr_type(scrutinee);

        // Unboxed `Option[Scalar]` fast path: `match f(args...) { Some(x) => ..., None => ... }`
        // calls `@f__opt_unboxed -> { i1, i64 }` directly with ZERO heap allocation!
        if let ExprKind::Call { callee, args } = &scrutinee.kind {
            if let ExprKind::Ident(fname) = &callee.kind {
                if self.opt_unboxed_fns.contains(fname) && can_lower_unboxed_opt_match(arms) {
                    let opt = self.emit_direct_call_common(
                        fname,
                        args,
                        DirectCallMode::OptUnboxed,
                    )?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let is_some = self.fresh_tmp();
                    let payload = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = extractvalue {{ i1, i64 }} {}, 0\n  {} = extractvalue {{ i1, i64 }} {}, 1\n",
                        is_some, opt, payload, opt
                    ));
                    let payload_ty = self.infer_match_binding_type(&scrutinee_ty, "Some");

                    self.slot_id += 1;
                    let res_slot = format!("%mres_{}", self.slot_id);
                    self.entry_allocas.push_str(&format!(
                        "  {} = alloca i64\n  store i64 0, ptr {}\n",
                        res_slot, res_slot
                    ));
                    let end_l = self.fresh_lbl("mend");
                    let mut any_reachable = false;

                    for arm in arms {
                        let pat = &arm.patterns[0];
                        let is_wild = arm.guard.is_none() && matches!(pat, Pattern::Wildcard(_));
                        if is_wild {
                            let v = if want_owned {
                                self.lower_expr_owned(&arm.body, expected_ty)?
                            } else {
                                let mut atemps = Vec::new();
                                let av = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                                if !self.terminated {
                                    self.flush_temps(&atemps);
                                }
                                av
                            };
                            if !self.terminated {
                                self.code.push_str(&format!(
                                    "  store i64 {}, ptr {}\n  br label %{}\n",
                                    v, res_slot, end_l
                                ));
                                any_reachable = true;
                            }
                            self.terminated = false;
                            self.code.push_str(&format!("{}:\n", end_l));
                            if !any_reachable {
                                self.code.push_str("  unreachable\n");
                                self.terminated = true;
                                return Ok("0".into());
                            }
                            let out = self.fresh_tmp();
                            self.code
                                .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
                            return Ok(out);
                        }

                        let nxt_l = self.fresh_lbl("mnxt");
                        let saved_arm = self.save_lexical();
                        match pat {
                            Pattern::Wildcard(_) => {}
                            Pattern::Variant { name, binding, .. } if name == "Some" => {
                                let ok_l = self.fresh_lbl("mopt_ok");
                                self.code.push_str(&format!(
                                    "  br i1 {}, label %{}, label %{}\n{}:\n",
                                    is_some, ok_l, nxt_l, ok_l
                                ));
                                if let Some(bname) = binding {
                                    if bname != "_" {
                                        let bslot = self.fresh_var_slot(bname);
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            payload, bslot
                                        ));
                                        self.owned_rc_vars.remove(bname);
                                        self.borrowed_rc_vars.remove(bname);
                                        self.var_types.insert(bname.clone(), payload_ty.clone());
                                    }
                                }
                            }
                            Pattern::Variant { name, .. } if name == "None" => {
                                let ok_l = self.fresh_lbl("mopt_none");
                                self.code.push_str(&format!(
                                    "  br i1 {}, label %{}, label %{}\n{}:\n",
                                    is_some, nxt_l, ok_l, ok_l
                                ));
                            }
                            _ => unreachable!("validated by can_lower_unboxed_opt_match"),
                        }
                        if let Some(guard_expr) = &arm.guard {
                            let mut gtemps = Vec::new();
                            let gv = self.lower_expr_borrowed(guard_expr, &mut gtemps)?;
                            if self.terminated {
                                self.restore_lexical(saved_arm);
                                self.terminated = false;
                                self.code.push_str(&format!("{}:\n", nxt_l));
                                continue;
                            }
                            self.flush_temps(&gtemps);
                            let gc = self.fresh_tmp();
                            let body_l = self.fresh_lbl("mgbody");
                            self.code.push_str(&format!(
                                "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                                gc, gv, gc, body_l, nxt_l, body_l
                            ));
                        }
                        let av = if want_owned {
                            self.lower_expr_owned(&arm.body, expected_ty)?
                        } else {
                            let mut atemps = Vec::new();
                            let v = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                            if !self.terminated {
                                self.flush_temps(&atemps);
                            }
                            v
                        };
                        self.restore_lexical(saved_arm);
                        if !self.terminated {
                            self.code.push_str(&format!(
                                "  store i64 {}, ptr {}\n  br label %{}\n",
                                av, res_slot, end_l
                            ));
                            any_reachable = true;
                        }
                        self.terminated = false;
                        self.code.push_str(&format!("{}:\n", nxt_l));
                    }

                    self.code
                        .push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
                    let out = self.fresh_tmp();
                    self.code
                        .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
                    return Ok(out);
                }
            }
        }

        let mut mtemps = Vec::new();
        let sv = self.lower_expr_borrowed(scrutinee, &mut mtemps)?;
        if self.terminated {
            return Ok("0".into());
        }
        let temp_idx = self.temp_rc_scopes.len();
        self.temp_rc_scopes.push(mtemps);

        self.slot_id += 1;
        let res_slot = format!("%mres_{}", self.slot_id);
        self.entry_allocas.push_str(&format!(
            "  {} = alloca i64\n  store i64 0, ptr {}\n",
            res_slot, res_slot
        ));
        let end_l = self.fresh_lbl("mend");
        let mut any_reachable = false;

        for arm in arms {
            let is_wild = arm.guard.is_none()
                && arm.patterns.len() == 1
                && matches!(arm.patterns[0], Pattern::Wildcard(_));
            if is_wild {
                let v = if want_owned {
                    self.lower_expr_owned(&arm.body, expected_ty)?
                } else {
                    let mut atemps = Vec::new();
                    let av = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                    if !self.terminated {
                        self.flush_temps(&atemps);
                    }
                    av
                };
                if !self.terminated {
                    self.code.push_str(&format!(
                        "  store i64 {}, ptr {}\n  br label %{}\n",
                        v, res_slot, end_l
                    ));
                    any_reachable = true;
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let mt = self.temp_rc_scopes.pop().unwrap();
                if !any_reachable {
                    self.code.push_str("  unreachable\n");
                    self.terminated = true;
                    return Ok("0".into());
                }
                self.flush_temps(&mt);
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
                return Ok(out);
            }

            let nxt_l = self.fresh_lbl("mnxt");
            let mut bindings: Vec<(String, String, TypeExpr)> = Vec::new();

            if arm.patterns.len() == 1 {
                self.emit_pattern_check(&sv, &scrutinee_ty, &arm.patterns[0], &nxt_l, &mut bindings)?;
            } else {
                let mat_l = self.fresh_lbl("marm");
                for (pi, p) in arm.patterns.iter().enumerate() {
                    let fail_target = if pi + 1 < arm.patterns.len() {
                        self.fresh_lbl("mor")
                    } else {
                        nxt_l.clone()
                    };
                    let mut pbinds = Vec::new();
                    self.emit_pattern_check(&sv, &scrutinee_ty, p, &fail_target, &mut pbinds)?;
                    self.code.push_str(&format!("  br label %{}\n", mat_l));
                    if pi + 1 < arm.patterns.len() {
                        self.code.push_str(&format!("{}:\n", fail_target));
                    }
                }
                self.code.push_str(&format!("{}:\n", mat_l));
            }

            let saved_arm = self.save_lexical();
            for (bn, bval, bty) in bindings {
                let bslot = self.fresh_var_slot(&bn);
                self.code
                    .push_str(&format!("  store i64 {}, ptr {}\n", bval, bslot));
                self.owned_rc_vars.remove(&bn);
                if self.type_is_rc(&bty) {
                    self.borrowed_rc_vars.insert(bn.clone());
                } else {
                    self.borrowed_rc_vars.remove(&bn);
                }
                self.var_types.insert(bn, bty);
            }
            if let Some(guard_expr) = &arm.guard {
                let mut gtemps = Vec::new();
                let gv = self.lower_expr_borrowed(guard_expr, &mut gtemps)?;
                if self.terminated {
                    self.restore_lexical(saved_arm);
                    self.terminated = false;
                    self.code.push_str(&format!("{}:\n", nxt_l));
                    continue;
                }
                self.flush_temps(&gtemps);
                let gc = self.fresh_tmp();
                let body_l = self.fresh_lbl("mgbody");
                self.code.push_str(&format!(
                    "  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    gc, gv, gc, body_l, nxt_l, body_l
                ));
            }
            let av = if want_owned {
                self.lower_expr_owned(&arm.body, expected_ty)?
            } else {
                let mut atemps = Vec::new();
                let v = self.lower_expr_borrowed(&arm.body, &mut atemps)?;
                if !self.terminated {
                    self.flush_temps(&atemps);
                }
                v
            };
            self.restore_lexical(saved_arm);
            if !self.terminated {
                self.code.push_str(&format!(
                    "  store i64 {}, ptr {}\n  br label %{}\n",
                    av, res_slot, end_l
                ));
                any_reachable = true;
            }
            self.terminated = false;
            self.code.push_str(&format!("{}:\n", nxt_l));
        }

        self.code
            .push_str(&format!("  br label %{}\n{}:\n", end_l, end_l));
        let mt = self.temp_rc_scopes.remove(temp_idx);
        self.flush_temps(&mt);
        let out = self.fresh_tmp();
        self.code
            .push_str(&format!("  {} = load i64, ptr {}\n", out, res_slot));
        Ok(out)
    }

    pub(super) fn lower_expr_fresh(
        &mut self,
        expr: &Expr,
        expected_ty: Option<&TypeExpr>,
    ) -> Result<String, String> {
        match &expr.kind {
            ExprKind::Int(n) => Ok(n.to_string()),
            ExprKind::Float(x) => Ok((x.to_bits() as i64).to_string()),
            ExprKind::Bool(b) => Ok(if *b { "1" } else { "0" }.into()),
            ExprKind::Str(s) => {
                let gname = self.intern_string_global(s);
                let obj = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = ptrtoint ptr @{} to i64\n", obj, gname));
                Ok(obj)
            }
            ExprKind::RecordLit { name, fields, .. } => {
                let layout = self
                    .records
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("unknown record `{}`", name))?;
                if let Some(c_lay) = &layout.c_layout {
                    let obj = self.fresh_tmp();
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        obj, c_lay.size, base, obj
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (fname, fexpr) in fields {
                        if let Some(cfl) = c_lay.fields.iter().find(|f| f.name == *fname) {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.emit_mem_store(&base, cfl.byte_offset as i64, &v, &cfl.ty, false)?;
                            self.flush_temps(&temps);
                        }
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                let obj = self.fresh_tmp();
                if !layout.rc_mask_words.is_empty() {
                    let gname = self.intern_rcmask_global(&layout.rc_mask_words);
                    let bm_ptr = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = ptrtoint ptr @{} to i64\n  {} = call i64 @taut_rc_alloc_overflow(i64 {}, i64 {}, i64 {})\n",
                        bm_ptr,
                        gname,
                        obj,
                        layout.tag,
                        layout.fields.len(),
                        bm_ptr
                    ));
                } else {
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                        obj,
                        layout.tag,
                        layout.fields.len()
                    ));
                    if layout.rc_mask != 0 {
                        self.code.push_str(&format!(
                            "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                            obj, layout.rc_mask
                        ));
                    }
                }
                self.temp_rc_scopes.push(vec![obj.clone()]);
                for (fname, fexpr) in fields {
                    if let Some((idx, fl)) = layout
                        .fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == *fname)
                    {
                        let fv = if fl.is_rc {
                            self.lower_expr_owned(fexpr, Some(&fl.ty))?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(fexpr, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.code.push_str(&format!(
                            "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                            obj, idx, fv
                        ));
                    }
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::ArrayRepeat { value, len } => {
                let arr_ty = expected_ty
                    .cloned()
                    .filter(|t| matches!(resolve_alias_ty(t, self.alias_bases), TypeExpr::Array { .. }))
                    .unwrap_or_else(|| TypeExpr::Array {
                        elem: Box::new(self.infer_expr_type(value)),
                        len: *len,
                        span: expr.span,
                    });
                let (elem_ty, alen, stride, elem_is_rc) = self.array_layout(&arr_ty).unwrap();
                if !elem_is_rc {
                    let mut temps = Vec::new();
                    let val = self.lower_expr_borrowed(value, &mut temps)?;
                    if self.terminated {
                        return Ok("0".into());
                    }
                    let total_bytes = alen * stride;
                    let obj = self.fresh_tmp();
                    let base = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                        obj, total_bytes, base, obj
                    ));
                    if alen <= 16 {
                        for idx in 0..alen {
                            self.emit_mem_store(&base, (idx * stride) as i64, &val, &elem_ty, false)?;
                        }
                    } else {
                        self.slot_id += 1;
                        let islot = format!("%arrep_{}", self.slot_id);
                        self.entry_allocas.push_str(&format!("  {} = alloca i64\n", islot));
                        let hdr = self.fresh_lbl("arr_hdr");
                        let bdy = self.fresh_lbl("arr_bdy");
                        let end = self.fresh_lbl("arr_end");
                        self.code.push_str(&format!(
                            "  store i64 0, ptr {}\n  br label %{}\n{}:\n",
                            islot, hdr, hdr
                        ));
                        let cur = self.fresh_tmp();
                        let cmp = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}\n  {} = icmp slt i64 {}, {}\n  br i1 {}, label %{}, label %{}\n{}:\n",
                            cur, islot, cmp, cur, alen, cmp, bdy, end, bdy
                        ));
                        let boff = self.fresh_tmp();
                        let eptr = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                            boff, cur, stride, eptr, base, boff
                        ));
                        self.emit_mem_store(&eptr, 0, &val, &elem_ty, false)?;
                        let nxt = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = add i64 {}, 1\n  store i64 {}, ptr {}\n  br label %{}\n{}:\n",
                            nxt, cur, nxt, islot, hdr, end
                        ));
                    }
                    self.flush_temps(&temps);
                    return Ok(obj);
                }
                let mut temps = Vec::new();
                let init_v = self.lower_expr_borrowed(value, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                let res = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_list_filled(i64 {}, i64 {}, i64 1)\n",
                    res, alen, init_v
                ));
                self.flush_temps(&temps);
                Ok(res)
            }
            ExprKind::Cast { expr: inner, ty } | ExprKind::TryCast { expr: inner, ty } => {
                if let ExprKind::Float(x) = &inner.kind {
                    if is_f32_type_expr(ty, self.alias_bases) {
                        return Ok(((*x as f32).to_bits() as i64).to_string());
                    }
                }
                let src_ty = self.infer_expr_type(inner);
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(inner, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.flush_temps(&temps);
                Ok(self.emit_cast(&v, &src_ty, ty))
            }
            ExprKind::List(elems) => {
                if let Some(exp) = expected_ty {
                    if let Some((elem_ty, alen, stride, false)) = self.array_layout(exp) {
                        let total_bytes = alen * stride;
                        let obj = self.fresh_tmp();
                        let base = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_cstruct_alloc(i64 {})\n  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                            obj, total_bytes, base, obj
                        ));
                        self.temp_rc_scopes.push(vec![obj.clone()]);
                        for (idx, e) in elems.iter().enumerate() {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(e, &mut temps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.emit_mem_store(&base, (idx * stride) as i64, &v, &elem_ty, false)?;
                            self.flush_temps(&temps);
                        }
                        self.temp_rc_scopes.pop();
                        return Ok(obj);
                    }
                }
                if let Some((vec_ty, elem_bytes, _)) = expected_ty
                    .and_then(|t| self.flat_simd_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.simd_elem_info(&self.infer_expr_type(e))))
                {
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_list_filled(i64 {}, i64 {}, ptr null)\n",
                        obj,
                        elems.len(),
                        elem_bytes
                    ));
                    let base = self.fresh_tmp();
                    let data = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n",
                        base, obj, data, base
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (idx, e) in elems.iter().enumerate() {
                        let mut temps = Vec::new();
                        let vv = self.lower_simd_vec_reg(e, vec_ty, elem_bytes, &mut temps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        let ep = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = getelementptr inbounds {}, ptr {}, i64 {}\n  store {} {}, ptr {}, align 16, !tbaa !16\n",
                            ep, vec_ty, data, idx, vec_ty, vv, ep
                        ));
                        self.flush_temps(&temps);
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                if expected_ty
                    .and_then(|t| self.flat_scalar2_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.scalar2_elem_info(&self.infer_expr_type(e))))
                    .is_some()
                {
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_list_filled(i64 {}, i64 2, ptr null)\n",
                        obj,
                        elems.len()
                    ));
                    let base = self.fresh_tmp();
                    let data = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                        base, obj, data, base
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (idx, e) in elems.iter().enumerate() {
                        let mut temps = Vec::new();
                        let vv = self.lower_expr_borrowed(e, &mut temps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        let v16 = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i16\n  {} = getelementptr inbounds i16, ptr {}, i64 {}\n  store i16 {}, ptr {}, align 2, !tbaa !16\n",
                            v16, vv, ep, data, idx, v16, ep
                        ));
                        self.flush_temps(&temps);
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                if expected_ty
                    .and_then(|t| self.flat_scalar4_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.scalar4_elem_info(&self.infer_expr_type(e))))
                    .is_some()
                {
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_list_filled(i64 {}, i64 4, ptr null)\n",
                        obj,
                        elems.len()
                    ));
                    let base = self.fresh_tmp();
                    let data = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 40\n",
                        base, obj, data, base
                    ));
                    self.temp_rc_scopes.push(vec![obj.clone()]);
                    for (idx, e) in elems.iter().enumerate() {
                        let mut temps = Vec::new();
                        let vv = self.lower_expr_borrowed(e, &mut temps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        let v32 = self.fresh_tmp();
                        let ep = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = trunc i64 {} to i32\n  {} = getelementptr inbounds i32, ptr {}, i64 {}\n  store i32 {}, ptr {}, align 4, !tbaa !16\n",
                            v32, vv, ep, data, idx, v32, ep
                        ));
                        self.flush_temps(&temps);
                    }
                    self.temp_rc_scopes.pop();
                    return Ok(obj);
                }
                if let Some(pod_lay) = expected_ty
                    .and_then(|t| self.flat_pod_record_list_info(t))
                    .or_else(|| elems.first().and_then(|e| self.pod_record_elem_info(&self.infer_expr_type(e))))
                {
                    let nfields = pod_lay.fields.len();
                    let elem_bytes = nfields * 8;
                    let obj = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_flat_pod_list_filled(i64 {}, i64 {}, ptr null)\n",
                        obj,
                        elems.len(),
                        elem_bytes
                    ));
                    if !elems.is_empty() {
                        let base = self.fresh_tmp();
                        let data = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 64\n",
                            base, obj, data, base
                        ));
                        self.temp_rc_scopes.push(vec![obj.clone()]);
                        for (idx, e) in elems.iter().enumerate() {
                            self.slot_id += 1;
                            let tmp_arr = format!("%fpodlit_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i64], align 8\n",
                                tmp_arr, nfields
                            ));
                            let fptr = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                fptr, nfields, tmp_arr
                            ));
                            self.emit_eval_pod_into_fields_ptr(e, &fptr, &pod_lay)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            for fi in 0..nfields {
                                let sp = self.fresh_tmp();
                                let fv = self.fresh_tmp();
                                let dp = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  {} = load i64, ptr {}, align 8, !tbaa !10\n  {} = getelementptr inbounds i64, ptr {}, i64 {}\n  store i64 {}, ptr {}, align 8, !tbaa !16\n",
                                    sp, fptr, fi, fv, sp, dp, data, idx * nfields + fi, fv, dp
                                ));
                            }
                        }
                        self.temp_rc_scopes.pop();
                    }
                    return Ok(obj);
                }
                let exp_elem_ty = expected_ty.and_then(|t| self.list_elem_ty(t));
                let elem_is_rc = exp_elem_ty
                    .as_ref()
                    .is_some_and(|et| self.type_is_rc(et))
                    || elems.iter().any(|e| self.expr_produces_rc(e));
                let obj = self.fresh_tmp();
                self.code.push_str(&format!(
                    "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                    obj,
                    TAG_LIST,
                    elems.len()
                ));
                if elem_is_rc {
                    self.code.push_str(&format!(
                        "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                        obj, RC_MASK_ALL as i64
                    ));
                }
                self.temp_rc_scopes.push(vec![obj.clone()]);
                for (idx, e) in elems.iter().enumerate() {
                    let ev = if elem_is_rc {
                        self.lower_expr_owned(e, exp_elem_ty.as_ref())?
                    } else {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(e, &mut temps)?;
                        if !self.terminated {
                            self.flush_temps(&temps);
                        }
                        v
                    };
                    if self.terminated {
                        self.temp_rc_scopes.pop();
                        return Ok("0".into());
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_list_set_prim_unchecked(i64 {}, i64 {}, i64 {})\n",
                        obj, idx, ev
                    ));
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::Tuple(elems) => {
                let exp_elems = expected_ty.and_then(|t| match resolve_alias_ty(t, self.alias_bases) {
                    TypeExpr::Tuple(es, _) => Some(es),
                    _ => None,
                });
                let obj = self.fresh_tmp();
                let mut rc_mask = 0u64;
                let mut rc_indices: Vec<usize> = Vec::new();
                for (idx, e) in elems.iter().enumerate() {
                    let ety = exp_elems.as_ref().and_then(|es| es.get(idx));
                    let is_rc = ety.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(e);
                    if is_rc {
                        rc_indices.push(idx);
                        if idx < 64 {
                            rc_mask |= 1u64 << idx;
                        }
                    }
                }
                if rc_indices.iter().any(|&i| i >= 64) {
                    let num_words = elems.len().div_ceil(64).max(1);
                    let mut words = vec![0u64; num_words];
                    for idx in rc_indices {
                        words[idx >> 6] |= 1u64 << (idx & 63);
                    }
                    let gname = self.intern_rcmask_global(&words);
                    let bm_ptr = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = ptrtoint ptr @{} to i64\n  {} = call i64 @taut_rc_alloc_overflow(i64 {}, i64 {}, i64 {})\n",
                        bm_ptr,
                        gname,
                        obj,
                        TAG_TUPLE,
                        elems.len(),
                        bm_ptr
                    ));
                } else {
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                        obj,
                        TAG_TUPLE,
                        elems.len()
                    ));
                    if rc_mask != 0 {
                        self.code.push_str(&format!(
                            "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                            obj, rc_mask as i64
                        ));
                    }
                }
                self.temp_rc_scopes.push(vec![obj.clone()]);
                for (idx, e) in elems.iter().enumerate() {
                    let ety = exp_elems.as_ref().and_then(|es| es.get(idx));
                    let is_rc = ety.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(e);
                    let ev = if is_rc {
                        self.lower_expr_owned(e, ety)?
                    } else {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(e, &mut temps)?;
                        if !self.terminated {
                            self.flush_temps(&temps);
                        }
                        v
                    };
                    if self.terminated {
                        self.temp_rc_scopes.pop();
                        return Ok("0".into());
                    }
                    self.code.push_str(&format!(
                        "  call void @__tn_list_set_prim_unchecked(i64 {}, i64 {}, i64 {})\n",
                        obj, idx, ev
                    ));
                }
                self.temp_rc_scopes.pop();
                Ok(obj)
            }
            ExprKind::Unary { op, expr } => {
                let sk = self.scalar_kind_of_expr(expr);
                let is_flt = self.is_float_expr(expr);
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(expr, &mut temps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.flush_temps(&temps);
                let r = self.fresh_tmp();
                match op {
                    UnOp::Neg => {
                        if matches!(sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                            self.code.push_str(&format!("  {} = xor i64 {}, 32768\n", r, v));
                        } else if sk == Some(ScalarKind::F32) {
                            let t32 = self.fresh_tmp();
                            let fv = self.fresh_tmp();
                            let nf = self.fresh_tmp();
                            let b32 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = fneg float {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                                t32, v, fv, t32, nf, fv, b32, nf, r, b32
                            ));
                        } else if is_flt {
                            let fv = self.fresh_tmp();
                            let nf = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = bitcast i64 {} to double\n  {} = fneg double {}\n  {} = bitcast double {} to i64\n",
                                fv, v, nf, fv, r, nf
                            ));
                        } else {
                            self.code.push_str(&format!("  {} = sub i64 0, {}\n", r, v));
                            if let Some(k) = sk {
                                return Ok(self.normalize_scalar(&r, k));
                            }
                        }
                    }
                    UnOp::BitNot => {
                        self.code.push_str(&format!("  {} = xor i64 {}, -1\n", r, v));
                        if let Some(k) = sk {
                            return Ok(self.normalize_scalar(&r, k));
                        }
                    }
                    UnOp::Not => {
                        let c = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp eq i64 {}, 0\n  {} = zext i1 {} to i64\n",
                            c, v, r, c
                        ));
                    }
                }
                Ok(r)
            }
            ExprKind::Binary {
                op: BinOp::And,
                left,
                right,
            } => {
                self.slot_id += 1;
                let slot = format!("%and_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i64\n  store i64 0, ptr {}\n",
                    slot, slot
                ));
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let lb = self.fresh_tmp();
                let rhs_l = self.fresh_lbl("and_rhs");
                let end_l = self.fresh_lbl("and_end");
                self.code.push_str(&format!(
                    "  store i64 0, ptr {}\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    slot, lb, l, lb, rhs_l, end_l, rhs_l
                ));
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rb = self.fresh_tmp();
                    let rz = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n  store i64 {}, ptr {}\n  br label %{}\n",
                        rb, r, rz, rb, rz, slot, end_l
                    ));
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, slot));
                Ok(out)
            }
            ExprKind::Binary {
                op: BinOp::Or,
                left,
                right,
            } => {
                self.slot_id += 1;
                let slot = format!("%or_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i64\n  store i64 0, ptr {}\n",
                    slot, slot
                ));
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let lb = self.fresh_tmp();
                let rhs_l = self.fresh_lbl("or_rhs");
                let end_l = self.fresh_lbl("or_end");
                self.code.push_str(&format!(
                    "  store i64 1, ptr {}\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    slot, lb, l, lb, end_l, rhs_l, rhs_l
                ));
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rb = self.fresh_tmp();
                    let rz = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n  store i64 {}, ptr {}\n  br label %{}\n",
                        rb, r, rz, rb, rz, slot, end_l
                    ));
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, slot));
                Ok(out)
            }
            ExprKind::Binary {
                op: BinOp::Implies,
                left,
                right,
            } => {
                self.slot_id += 1;
                let slot = format!("%imp_{}", self.slot_id);
                self.entry_allocas.push_str(&format!(
                    "  {} = alloca i64\n  store i64 0, ptr {}\n",
                    slot, slot
                ));
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok(l);
                }
                self.flush_temps(&ltemps);
                let lb = self.fresh_tmp();
                let rhs_l = self.fresh_lbl("imp_rhs");
                let end_l = self.fresh_lbl("imp_end");
                // `left => right`: store 1 (true); if `left != 0`, branch to `rhs_l`, else short-circuit to `end_l`!
                self.code.push_str(&format!(
                    "  store i64 1, ptr {}\n  {} = icmp ne i64 {}, 0\n  br i1 {}, label %{}, label %{}\n{}:\n",
                    slot, lb, l, lb, rhs_l, end_l, rhs_l
                ));
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                if !self.terminated {
                    self.flush_temps(&rtemps);
                    let rb = self.fresh_tmp();
                    let rz = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n  store i64 {}, ptr {}\n  br label %{}\n",
                        rb, r, rz, rb, rz, slot, end_l
                    ));
                }
                self.terminated = false;
                self.code.push_str(&format!("{}:\n", end_l));
                let out = self.fresh_tmp();
                self.code
                    .push_str(&format!("  {} = load i64, ptr {}\n", out, slot));
                Ok(out)
            }
            ExprKind::Binary { op, left, right } => {
                let tcmp = self.is_text_expr(left) || self.is_text_expr(right);
                let lk = self.scalar_kind_of_expr(left);
                let rk = self.scalar_kind_of_expr(right);
                let eff_sk = match (lk, rk) {
                    (Some(ScalarKind::I64), Some(k)) if k != ScalarKind::I64 && matches!(left.kind, ExprKind::Int(_)) => Some(k),
                    (Some(ScalarKind::F32), _) | (_, Some(ScalarKind::F32)) => Some(ScalarKind::F32),
                    (Some(ScalarKind::F16), _) | (_, Some(ScalarKind::F16)) => Some(ScalarKind::F16),
                    (Some(ScalarKind::BF16), _) | (_, Some(ScalarKind::BF16)) => Some(ScalarKind::BF16),
                    (Some(k), _) => Some(k),
                    (None, k) => k,
                };
                let float_op = self.is_float_expr(left) || self.is_float_expr(right);
                let mut ltemps = Vec::new();
                let l = self.lower_expr_borrowed(left, &mut ltemps)?;
                if self.terminated {
                    return Ok("0".into());
                }
                self.temp_rc_scopes.push(ltemps);
                let mut rtemps = Vec::new();
                let r = self.lower_expr_borrowed(right, &mut rtemps)?;
                let mut temps = self.temp_rc_scopes.pop().unwrap();
                if self.terminated {
                    return Ok("0".into());
                }
                temps.extend(rtemps);
                if *op == BinOp::Concat {
                    let res = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_str_concat(i64 {}, i64 {})\n",
                        res, l, r
                    ));
                    self.flush_temps(&temps);
                    return Ok(res);
                }
                if tcmp && matches!(op, BinOp::Eq | BinOp::Ne) {
                    let eq = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @__tn_text_eq(i64 {}, i64 {})\n",
                        eq, l, r
                    ));
                    self.flush_temps(&temps);
                    if *op == BinOp::Eq {
                        return Ok(eq);
                    }
                    let c = self.fresh_tmp();
                    let res = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = icmp eq i64 {}, 0\n  {} = zext i1 {} to i64\n",
                        c, eq, res, c
                    ));
                    return Ok(res);
                }
                self.flush_temps(&temps);
                if matches!(eff_sk, Some(ScalarKind::F16 | ScalarKind::BF16)) {
                    let is_f16 = eff_sk == Some(ScalarKind::F16);
                    let lf = if is_f16 { self.emit_f16_to_float(&l) } else { self.emit_bf16_to_float(&l) };
                    let rf = if is_f16 { self.emit_f16_to_float(&r) } else { self.emit_bf16_to_float(&r) };
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            let fop = match op {
                                BinOp::Add => "fadd",
                                BinOp::Sub => "fsub",
                                BinOp::Mul => "fmul",
                                BinOp::Div => "fdiv",
                                _ => unreachable!(),
                            };
                            let fres = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = {} float {}, {}\n", fres, fop, lf, rf));
                            let out = if is_f16 {
                                self.emit_float_to_f16(&fres)
                            } else {
                                self.emit_float_to_bf16(&fres)
                            };
                            return Ok(out);
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            let pred = match op {
                                BinOp::Eq => "oeq",
                                BinOp::Ne => "une",
                                BinOp::Lt => "olt",
                                BinOp::Le => "ole",
                                BinOp::Gt => "ogt",
                                BinOp::Ge => "oge",
                                _ => unreachable!(),
                            };
                            let c = self.fresh_tmp();
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = fcmp {} float {}, {}\n  {} = zext i1 {} to i64\n",
                                c, pred, lf, rf, res, c
                            ));
                            return Ok(res);
                        }
                        other => return Err(format!("unsupported float16/bfloat16 op {:?} in LLVM codegen", other)),
                    }
                }
                if eff_sk == Some(ScalarKind::F32) {
                    let l32 = self.fresh_tmp();
                    let r32 = self.fresh_tmp();
                    let lf = self.fresh_tmp();
                    let rf = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = trunc i64 {} to i32\n  {} = trunc i64 {} to i32\n  {} = bitcast i32 {} to float\n  {} = bitcast i32 {} to float\n",
                        l32, l, r32, r, lf, l32, rf, r32
                    ));
                    let res = self.fresh_tmp();
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            let fop = match op {
                                BinOp::Add => "fadd",
                                BinOp::Sub => "fsub",
                                BinOp::Mul => "fmul",
                                BinOp::Div => "fdiv",
                                _ => unreachable!(),
                            };
                            let fres = self.fresh_tmp();
                            let b32 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = {} float {}, {}\n  {} = bitcast float {} to i32\n  {} = zext i32 {} to i64\n",
                                fres, fop, lf, rf, b32, fres, res, b32
                            ));
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            let pred = match op {
                                BinOp::Eq => "oeq",
                                BinOp::Ne => "une",
                                BinOp::Lt => "olt",
                                BinOp::Le => "ole",
                                BinOp::Gt => "ogt",
                                BinOp::Ge => "oge",
                                _ => unreachable!(),
                            };
                            let c = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = fcmp {} float {}, {}\n  {} = zext i1 {} to i64\n",
                                c, pred, lf, rf, res, c
                            ));
                        }
                        other => return Err(format!("unsupported float32 op {:?} in LLVM codegen", other)),
                    }
                    return Ok(res);
                }
                if float_op {
                    let lf = self.fresh_tmp();
                    let rf = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = bitcast i64 {} to double\n  {} = bitcast i64 {} to double\n",
                        lf, l, rf, r
                    ));
                    let res = self.fresh_tmp();
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            let fop = match op {
                                BinOp::Add => "fadd",
                                BinOp::Sub => "fsub",
                                BinOp::Mul => "fmul",
                                BinOp::Div => "fdiv",
                                _ => unreachable!(),
                            };
                            let fres = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = {} double {}, {}\n  {} = bitcast double {} to i64\n",
                                fres, fop, lf, rf, res, fres
                            ));
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            let pred = match op {
                                BinOp::Eq => "oeq",
                                BinOp::Ne => "une",
                                BinOp::Lt => "olt",
                                BinOp::Le => "ole",
                                BinOp::Gt => "ogt",
                                BinOp::Ge => "oge",
                                _ => unreachable!(),
                            };
                            let c = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = fcmp {} double {}, {}\n  {} = zext i1 {} to i64\n",
                                c, pred, lf, rf, res, c
                            ));
                        }
                        other => return Err(format!("unsupported float op {:?} in LLVM codegen", other)),
                    }
                    return Ok(res);
                }
                let is_unsigned = eff_sk.is_some_and(|k| k.is_unsigned());
                let is_signed_narrow = matches!(eff_sk, Some(ScalarKind::I8 | ScalarKind::I16 | ScalarKind::I32));
                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                let is_i64_signed = matches!(eff_sk, None | Some(ScalarKind::I64));
                let is_proved_no_ov = self.proved_no_overflow.contains(&expr.span.start);
                let emit_checked_i64 = self.checked_overflow && !is_proved_no_ov && is_i64_signed;
                let res = self.fresh_tmp();
                match op {
                    BinOp::Add => {
                        if emit_checked_i64 {
                            let ov_tup = self.fresh_tmp();
                            let ov_bit = self.fresh_tmp();
                            let ok_lbl = self.fresh_lbl("ov_ok");
                            let trap_lbl = self.fresh_lbl("ov_trap");
                            self.code.push_str(&format!(
                                "  {} = call {{ i64, i1 }} @llvm.sadd.with.overflow.i64(i64 {}, i64 {})\n  {} = extractvalue {{ i64, i1 }} {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_overflow_trap(i64 {})\n  unreachable\n{}:\n  {} = extractvalue {{ i64, i1 }} {}, 0\n",
                                ov_tup, l, r, ov_bit, ov_tup, ov_bit, trap_lbl, ok_lbl, trap_lbl, expr.span.line, ok_lbl, res, ov_tup
                            ));
                        } else if is_proved_no_ov && is_i64_signed {
                            self.code.push_str(&format!("  {} = add nsw i64 {}, {}\n", res, l, r));
                        } else {
                            self.code.push_str(&format!("  {} = add i64 {}, {}\n", res, l, r));
                        }
                    }
                    BinOp::Sub => {
                        if emit_checked_i64 {
                            let ov_tup = self.fresh_tmp();
                            let ov_bit = self.fresh_tmp();
                            let ok_lbl = self.fresh_lbl("ov_ok");
                            let trap_lbl = self.fresh_lbl("ov_trap");
                            self.code.push_str(&format!(
                                "  {} = call {{ i64, i1 }} @llvm.ssub.with.overflow.i64(i64 {}, i64 {})\n  {} = extractvalue {{ i64, i1 }} {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_overflow_trap(i64 {})\n  unreachable\n{}:\n  {} = extractvalue {{ i64, i1 }} {}, 0\n",
                                ov_tup, l, r, ov_bit, ov_tup, ov_bit, trap_lbl, ok_lbl, trap_lbl, expr.span.line, ok_lbl, res, ov_tup
                            ));
                        } else if is_proved_no_ov && is_i64_signed {
                            self.code.push_str(&format!("  {} = sub nsw i64 {}, {}\n", res, l, r));
                        } else {
                            self.code.push_str(&format!("  {} = sub i64 {}, {}\n", res, l, r));
                        }
                    }
                    BinOp::Mul => {
                        if emit_checked_i64 {
                            let ov_tup = self.fresh_tmp();
                            let ov_bit = self.fresh_tmp();
                            let ok_lbl = self.fresh_lbl("ov_ok");
                            let trap_lbl = self.fresh_lbl("ov_trap");
                            self.code.push_str(&format!(
                                "  {} = call {{ i64, i1 }} @llvm.smul.with.overflow.i64(i64 {}, i64 {})\n  {} = extractvalue {{ i64, i1 }} {}, 1\n  br i1 {}, label %{}, label %{}\n{}:\n  call void @taut_rt_overflow_trap(i64 {})\n  unreachable\n{}:\n  {} = extractvalue {{ i64, i1 }} {}, 0\n",
                                ov_tup, l, r, ov_bit, ov_tup, ov_bit, trap_lbl, ok_lbl, trap_lbl, expr.span.line, ok_lbl, res, ov_tup
                            ));
                        } else if is_proved_no_ov && is_i64_signed {
                            self.code.push_str(&format!("  {} = mul nsw i64 {}, {}\n", res, l, r));
                        } else {
                            self.code.push_str(&format!("  {} = mul i64 {}, {}\n", res, l, r));
                        }
                    }
                    BinOp::Div => {
                        let iop = if is_unsigned { "udiv" } else { "sdiv" };
                        self.code.push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, l, r));
                    }
                    BinOp::Mod => {
                        let iop = if is_unsigned { "urem" } else { "srem" };
                        self.code.push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, l, r));
                    }
                    BinOp::BitAnd => self.code.push_str(&format!("  {} = and i64 {}, {}\n", res, l, r)),
                    BinOp::BitOr => self.code.push_str(&format!("  {} = or i64 {}, {}\n", res, l, r)),
                    BinOp::BitXor => self.code.push_str(&format!("  {} = xor i64 {}, {}\n", res, l, r)),
                    BinOp::Shl => self.code.push_str(&format!("  {} = shl i64 {}, {}\n", res, l, r)),
                    BinOp::Shr => {
                        let iop = if is_signed_narrow { "ashr" } else { "lshr" };
                        self.code.push_str(&format!("  {} = {} i64 {}, {}\n", res, iop, l, r));
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let pred = match op {
                            BinOp::Eq => "eq",
                            BinOp::Ne => "ne",
                            BinOp::Lt => if is_unsigned { "ult" } else { "slt" },
                            BinOp::Le => if is_unsigned { "ule" } else { "sle" },
                            BinOp::Gt => if is_unsigned { "ugt" } else { "sgt" },
                            BinOp::Ge => if is_unsigned { "uge" } else { "sge" },
                            _ => unreachable!(),
                        };
                        let c = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp {} i64 {}, {}\n  {} = zext i1 {} to i64\n",
                            c, pred, l, r, res, c
                        ));
                    }
                    other => return Err(format!("unsupported op {:?} in LLVM codegen", other)),
                }
                if !is_cmp {
                    if let Some(k) = eff_sk {
                        return Ok(self.normalize_scalar(&res, k));
                    }
                }
                Ok(res)
            }
            ExprKind::Call { callee, args } => match &callee.kind {
                ExprKind::Field { target, field } if field == "parse" => {
                    if let ExprKind::Ident(rname) = &target.kind {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut avals = Vec::new();
                        for a in args {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_fn_{}__parse({})\n",
                            res,
                            sanitize(rname),
                            avals.join(", ")
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    Err("unsupported `.parse()` target in LLVM".into())
                }
                ExprKind::Field { target, field } => {
                    if let ExprKind::Ident(ename) = &target.kind {
                        let key = format!("{}.{}", ename, field);
                        if let Some(&tag) = self.enum_tags.get(&key) {
                            let ptys = self
                                .enum_variants
                                .get(&key)
                                .map(|vl| vl.payload_tys.clone())
                                .unwrap_or_default();
                            return self.lower_enum_ctor(tag, &ptys, args);
                        }
                    }
                    // Dynamic interface method dispatch: `d.method(args)` where `d: dyn Interface`!
                    let recv_ty = resolve_alias_ty(&self.infer_expr_type(target), self.alias_bases);
                    if let TypeExpr::Dyn { interface, .. } = recv_ty {
                        let dm = self
                            .dyn_interfaces
                            .get(&interface)
                            .and_then(|l| l.methods.iter().find(|m| m.name == *field))
                            .cloned()
                            .ok_or_else(|| {
                                format!("unknown method `{}` on `dyn {}` in LLVM codegen", field, interface)
                            })?;
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut dtemps = Vec::new();
                        let mut d_val = self.lower_expr_borrowed(target, &mut dtemps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(dtemps);
                        let mut call_args = Vec::new();
                        let mut inout_dyn_slot: Option<(String, String, Option<String>)> = None;

                        if dm.is_inout_self {
                            let d_uniq = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                d_uniq, d_val
                            ));
                            if let ExprKind::Ident(vname) = &target.kind {
                                if let Some(ptr) = self.var_ptrs.get(vname).cloned() {
                                    if self.inout_vars.contains(vname) {
                                        let slot_addr = self.fresh_tmp();
                                        let p = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                            slot_addr, ptr, p, slot_addr, d_uniq, p
                                        ));
                                    } else {
                                        self.code
                                            .push_str(&format!("  store i64 {}, ptr {}\n", d_uniq, ptr));
                                    }
                                }
                            }
                            d_val = d_uniq.clone();
                            let data_val = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n",
                                data_val, d_val
                            ));
                            self.slot_id += 1;
                            let slot = format!("%dyn_inout_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca i64, align 8\n  store i64 0, ptr {}, align 8, !tbaa !14\n",
                                slot, slot
                            ));
                            let slot_i64 = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store i64 {}, ptr {}, align 8, !tbaa !14\n  {} = ptrtoint ptr {} to i64\n",
                                data_val, slot, slot_i64, slot
                            ));
                            call_args.push(format!("i64 {}", slot_i64));
                            inout_dyn_slot = Some((d_uniq, slot, None));
                        } else {
                            let data_val = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n",
                                data_val, d_val
                            ));
                            call_args.push(format!("i64 {}", data_val));
                        }

                        let mut writebacks: Vec<(String, String)> = Vec::new();
                        let mut field_writebacks: Vec<(String, usize, String)> = Vec::new();
                        for (idx, a) in args.iter().enumerate() {
                            let is_inout = dm.params_inout.get(idx).copied().unwrap_or(false);
                            if is_inout {
                                match &a.value.kind {
                                    ExprKind::Ident(vn) => {
                                        let cur = self.load_ident_val(vn)?;
                                        self.slot_id += 1;
                                        let tmp_slot = format!("%dyn_io_{}_{}", self.slot_id, idx);
                                        self.entry_allocas.push_str(&format!(
                                            "  {} = alloca i64, align 8\n  store i64 0, ptr {}, align 8, !tbaa !14\n",
                                            tmp_slot, tmp_slot
                                        ));
                                        let addr_i = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}, align 8, !tbaa !14\n  {} = ptrtoint ptr {} to i64\n",
                                            cur, tmp_slot, addr_i, tmp_slot
                                        ));
                                        call_args.push(format!("i64 {}", addr_i));
                                        writebacks.push((vn.clone(), tmp_slot));
                                    }
                                    ExprKind::Field { target: obj, field }
                                        if matches!(&obj.kind, ExprKind::Ident(_)) =>
                                    {
                                        let ExprKind::Ident(vn) = &obj.kind else {
                                            unreachable!()
                                        };
                                        let (fidx, _) = self.resolve_field_layout(obj, field)?;
                                        let cur_obj = self.load_ident_val(vn)?;
                                        let uniq_obj = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            uniq_obj, cur_obj
                                        ));
                                        let vslot = self.var_ptrs[vn].clone();
                                        if self.inout_vars.contains(vn) {
                                            let ai = self.fresh_tmp();
                                            let ap = self.fresh_tmp();
                                            self.code.push_str(&format!(
                                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                                ai, vslot, ap, ai, uniq_obj, ap
                                            ));
                                        } else {
                                            self.code.push_str(&format!(
                                                "  store i64 {}, ptr {}\n",
                                                uniq_obj, vslot
                                            ));
                                        }
                                        let cur_fv = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                            cur_fv, uniq_obj, fidx
                                        ));
                                        self.slot_id += 1;
                                        let tmp_slot = format!("%dyn_iof_{}_{}", self.slot_id, idx);
                                        self.entry_allocas.push_str(&format!(
                                            "  {} = alloca i64, align 8\n  store i64 0, ptr {}, align 8, !tbaa !14\n",
                                            tmp_slot, tmp_slot
                                        ));
                                        let addr_i = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}, align 8, !tbaa !14\n  {} = ptrtoint ptr {} to i64\n",
                                            cur_fv, tmp_slot, addr_i, tmp_slot
                                        ));
                                        call_args.push(format!("i64 {}", addr_i));
                                        field_writebacks.push((uniq_obj, fidx, tmp_slot));
                                    }
                                    _ => {
                                        self.temp_rc_scopes.pop();
                                        return Err("dyn method inout arg must be variable or record field".into());
                                    }
                                }
                            } else {
                                let mut atemps = Vec::new();
                                let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                                if self.terminated {
                                    self.temp_rc_scopes.pop();
                                    return Ok("0".into());
                                }
                                self.temp_rc_scopes[tscope].extend(atemps);
                                call_args.push(format!("i64 {}", av));
                            }
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();

                        let vt_i64 = self.fresh_tmp();
                        let vt_ptr = self.fresh_tmp();
                        let slot_ptr = self.fresh_tmp();
                        let fn_ptr = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 1)\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds ptr, ptr {}, i64 {}\n  {} = load ptr, ptr {}\n  {} = call i64 {}({})\n",
                            vt_i64, d_val,
                            vt_ptr, vt_i64,
                            slot_ptr, vt_ptr, dm.slot_idx,
                            fn_ptr, slot_ptr,
                            res, fn_ptr, call_args.join(", ")
                        ));
                        if let Some((d_uniq, slot, _)) = inout_dyn_slot {
                            let updated = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}, align 8, !tbaa !14\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n",
                                updated, slot, d_uniq, updated
                            ));
                        }
                        self.flush_temps(&temps);
                        for (vn, tmp_slot) in writebacks {
                            let updated = self.fresh_tmp();
                            let vslot = self.var_ptrs[&vn].clone();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}, align 8, !tbaa !14\n",
                                updated, tmp_slot
                            ));
                            if self.inout_vars.contains(&vn) {
                                let ai = self.fresh_tmp();
                                let ap = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                    ai, vslot, ap, ai, updated, ap
                                ));
                            } else {
                                self.code
                                    .push_str(&format!("  store i64 {}, ptr {}\n", updated, vslot));
                            }
                        }
                        for (uniq_obj, fidx, tmp_slot) in field_writebacks {
                            let updated = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}, align 8, !tbaa !14\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                updated, tmp_slot, uniq_obj, fidx, updated
                            ));
                        }
                        return Ok(res);
                    }
                    Err(format!(
                        "unsupported method call `{}` on `{}` in LLVM codegen",
                        field,
                        recv_ty.display_name()
                    ))
                }
                ExprKind::Ident(fname) => {
                    if fname == "__make_closure" && args.len() >= 2 {
                        let csym = match &args[0].value.kind {
                            ExprKind::Str(s) => s.clone(),
                            _ => return Err("__make_closure expects closure fn symbol".into()),
                        };
                        let rc_mask = match &args[1].value.kind {
                            ExprKind::Int(m) => *m,
                            _ => 0,
                        };
                        let captures = &args[2..];
                        let obj = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                            obj,
                            TAG_CLOSURE,
                            1 + captures.len()
                        ));
                        if rc_mask != 0 {
                            self.code.push_str(&format!(
                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                obj, rc_mask
                            ));
                        }
                        let fptr = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = ptrtoint ptr @taut_fn_{} to i64\n  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n",
                            fptr,
                            sanitize(&csym),
                            obj,
                            fptr
                        ));
                        self.temp_rc_scopes.push(vec![obj.clone()]);
                        for (k, cap) in captures.iter().enumerate() {
                            let bit = 1i64.checked_shl((k + 1) as u32).unwrap_or(0);
                            let is_rc = (rc_mask & bit) != 0;
                            let cv = if is_rc {
                                self.lower_expr_owned(&cap.value, None)?
                            } else {
                                let mut temps = Vec::new();
                                let v = self.lower_expr_borrowed(&cap.value, &mut temps)?;
                                if !self.terminated {
                                    self.flush_temps(&temps);
                                }
                                v
                            };
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.code.push_str(&format!(
                                "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                                obj,
                                k + 1,
                                cv
                            ));
                        }
                        self.temp_rc_scopes.pop();
                        return Ok(obj);
                    }
                    if fname == "__closure_get" && args.len() == 2 {
                        let mut etemps = Vec::new();
                        let env = self.lower_expr_borrowed(&args[0].value, &mut etemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(etemps);
                        let mut itemps = Vec::new();
                        let idx = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                        let etemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                            res, env, idx
                        ));
                        self.flush_temps(&itemps);
                        self.flush_temps(&etemps);
                        return Ok(res);
                    }
                    if fname == "__call_closure" && !args.is_empty() {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut ctemps = Vec::new();
                        let cl_val = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(ctemps);
                        let mut call_args = Vec::with_capacity(args.len());
                        call_args.push(format!("i64 {}", cl_val));
                        for a in &args[1..] {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            call_args.push(format!("i64 {}", av));
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let fn_i64 = self.fresh_tmp();
                        let fn_ptr = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_slot_get(i64 {}, i64 0)\n  {} = inttoptr i64 {} to ptr\n  {} = call i64 {}({})\n",
                            fn_i64,
                            cl_val,
                            fn_ptr,
                            fn_i64,
                            res,
                            fn_ptr,
                            call_args.join(", ")
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "__box_dyn" && args.len() == 3 {
                        let vsym = match &args[1].value.kind {
                            ExprKind::Str(s) => s.clone(),
                            _ => return Err("__box_dyn expects vtable symbol string".into()),
                        };
                        let data_is_rc = matches!(&args[2].value.kind, ExprKind::Int(n) if *n != 0);
                        let data_val = if data_is_rc {
                            self.lower_expr_owned(&args[0].value, None)?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let obj = self.fresh_tmp();
                        let vt_i64 = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rc_alloc(i64 {}, i64 2)\n",
                            obj, TAG_DYN
                        ));
                        if data_is_rc {
                            self.code.push_str(&format!(
                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 1)\n",
                                obj
                            ));
                        }
                        self.code.push_str(&format!(
                            "  call void @__tn_slot_set_prim(i64 {}, i64 0, i64 {})\n  {} = ptrtoint ptr @{} to i64\n  call void @__tn_slot_set_prim(i64 {}, i64 1, i64 {})\n",
                            obj, data_val,
                            vt_i64, sanitize(&vsym),
                            obj, vt_i64
                        ));
                        return Ok(obj);
                    }
                    if matches!(
                        fname.as_str(),
                        "__print_int"
                            | "__print_float"
                            | "__print_bool"
                            | "__print_text"
                            | "__print_int_part"
                            | "__print_float_part"
                            | "__print_bool_part"
                            | "__print_text_part"
                    ) && args.len() == 1
                    {
                        let rt_sym = match fname.as_str() {
                            "__print_int" => "@taut_rt_print_int",
                            "__print_float" => "@taut_rt_print_float",
                            "__print_bool" => "@taut_rt_print_bool",
                            "__print_text" => "@taut_rt_print_text",
                            "__print_int_part" => "@taut_rt_print_int_part",
                            "__print_float_part" => "@taut_rt_print_float_part",
                            "__print_bool_part" => "@taut_rt_print_bool_part",
                            "__print_text_part" => "@taut_rt_print_text_part",
                            _ => unreachable!(),
                        };
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 {}(i64 {})\n",
                            res, rt_sym, v
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "len" && args.len() == 1 {
                        let arg_ty = self.infer_expr_type(&args[0].value);
                        if let Some((_, alen, _, _)) = self.array_layout(&arg_ty) {
                            let mut temps = Vec::new();
                            let _ = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.flush_temps(&temps);
                            return Ok(alen.to_string());
                        }
                        if matches!(resolve_alias_ty(&arg_ty, self.alias_bases), TypeExpr::Named { ref name, .. } if name == "BytesSlice") {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @taut_slice_len(i64 {})\n",
                                res, v
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_rc_len(i64 {})\n",
                            res, v
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    // Native LLVM SIMD vector IR (takes priority over scalar syscall fallback!)
                    if let Some(simd_res) = self.try_emit_simd_builtin(fname, args, expected_ty)? {
                        return Ok(simd_res);
                    }
                    // Native LLVM hardware bit intrinsics
                    if matches!(
                        fname.as_str(),
                        "clz" | "ctz" | "popcnt" | "bswap16" | "bswap32" | "bswap64"
                    ) && args.len() == 1
                    {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&temps);
                        let res = self.fresh_tmp();
                        match fname.as_str() {
                            "clz" => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.ctlz.i64(i64 {}, i1 false)\n",
                                res, v
                            )),
                            "ctz" => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.cttz.i64(i64 {}, i1 false)\n",
                                res, v
                            )),
                            "popcnt" => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.ctpop.i64(i64 {})\n",
                                res, v
                            )),
                            "bswap16" => {
                                let t = self.fresh_tmp();
                                let b = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i16\n  {} = call i16 @llvm.bswap.i16(i16 {})\n  {} = zext i16 {} to i64\n",
                                    t, v, b, t, res, b
                                ));
                            }
                            "bswap32" => {
                                let t = self.fresh_tmp();
                                let b = self.fresh_tmp();
                                self.code.push_str(&format!(
                                    "  {} = trunc i64 {} to i32\n  {} = call i32 @llvm.bswap.i32(i32 {})\n  {} = zext i32 {} to i64\n",
                                    t, v, b, t, res, b
                                ));
                            }
                            _ => self.code.push_str(&format!(
                                "  {} = call i64 @llvm.bswap.i64(i64 {})\n",
                                res, v
                            )),
                        }
                        return Ok(res);
                    }
                    if (fname == "rotl64" || fname == "rotr64") && args.len() == 2 {
                        let mut xtemps = Vec::new();
                        let x = self.lower_expr_borrowed(&args[0].value, &mut xtemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(xtemps);
                        let mut ntemps = Vec::new();
                        let n = self.lower_expr_borrowed(&args[1].value, &mut ntemps)?;
                        let xtemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&ntemps);
                        self.flush_temps(&xtemps);
                        let res = self.fresh_tmp();
                        let intr = if fname == "rotl64" { "@llvm.fshl.i64" } else { "@llvm.fshr.i64" };
                        self.code.push_str(&format!(
                            "  {} = call i64 {}(i64 {}, i64 {}, i64 {})\n",
                            res, intr, x, x, n
                        ));
                        return Ok(res);
                    }
                    if matches!(
                        fname.as_str(),
                        "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                    ) && args.len() == 2
                    {
                        let sk = self
                            .scalar_kind_of_expr(&args[0].value)
                            .or_else(|| self.scalar_kind_of_expr(&args[1].value))
                            .unwrap_or(ScalarKind::I64);
                        let mut atemps = Vec::new();
                        let a = self.lower_expr_borrowed(&args[0].value, &mut atemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(atemps);
                        let mut btemps = Vec::new();
                        let b = self.lower_expr_borrowed(&args[1].value, &mut btemps)?;
                        let atemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&btemps);
                        self.flush_temps(&atemps);
                        if matches!(fname.as_str(), "wrapping_add" | "wrapping_sub" | "wrapping_mul") {
                            let iop = match fname.as_str() {
                                "wrapping_add" => "add",
                                "wrapping_sub" => "sub",
                                _ => "mul",
                            };
                            let r = self.fresh_tmp();
                            self.code.push_str(&format!("  {} = {} i64 {}, {}\n", r, iop, a, b));
                            return Ok(self.normalize_scalar(&r, sk));
                        }
                        let (ity, bits) = match sk {
                            ScalarKind::I8 | ScalarKind::U8 => ("i8", 8),
                            ScalarKind::I16 | ScalarKind::U16 => ("i16", 16),
                            ScalarKind::I32 | ScalarKind::U32 => ("i32", 32),
                            _ => ("i64", 64),
                        };
                        let prefix = match (fname.as_str(), sk.is_unsigned()) {
                            ("saturating_add", false) => "sadd",
                            ("saturating_add", true) => "uadd",
                            (_, false) => "ssub",
                            (_, true) => "usub",
                        };
                        let res = self.fresh_tmp();
                        if bits == 64 {
                            self.code.push_str(&format!(
                                "  {} = call i64 @llvm.{}.sat.i64(i64 {}, i64 {})\n",
                                res, prefix, a, b
                            ));
                        } else {
                            let ta = self.fresh_tmp();
                            let tb = self.fresh_tmp();
                            let sv = self.fresh_tmp();
                            let ext = if sk.is_unsigned() { "zext" } else { "sext" };
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to {}\n  {} = trunc i64 {} to {}\n  {} = call {} @llvm.{}.sat.{}({} {}, {} {})\n  {} = {} {} {} to i64\n",
                                ta, a, ity, tb, b, ity, sv, ity, prefix, ity, ity, ta, ity, tb, res, ext, ity, sv
                            ));
                        }
                        return Ok(res);
                    }
                    if is_consuming_cow_builtin(fname) && !args.is_empty() {
                        let csym = *self
                            .syscall_map
                            .get(fname)
                            .ok_or_else(|| format!("unknown cow builtin `{}`", fname))?;
                        let mut avals = Vec::with_capacity(args.len());
                        let a0 = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        avals.push(format!("i64 {}", a0));
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(vec![a0]);
                        for a in &args[1..] {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                        let mut all_temps = self.temp_rc_scopes.pop().unwrap();
                        all_temps.remove(0); // `a0` is consumed by the COW builtin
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
                        self.flush_temps(&all_temps);
                        return Ok(res);
                    }
                    if fname == "task_spawn" && args.len() == 1 {
                        let cl = self.lower_expr_owned(&args[0].value, None)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_sched_spawn_owned(i64 {})\n",
                            res, cl
                        ));
                        return Ok(res);
                    }
                    if fname == "null_ptr" && args.is_empty() {
                        return Ok("0".to_string());
                    }
                    if fname == "ptr_is_null" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&temps);
                        let c = self.fresh_tmp();
                        let r = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp eq i64 {}, 0\n  {} = zext i1 {} to i64\n",
                            c, p, r, c
                        ));
                        return Ok(r);
                    }
                    if (fname == "ptr_of" || fname == "mut_ptr_of") && args.len() == 1 {
                        let arg = &args[0].value;
                        let aty = self.infer_expr_type(arg);
                        let abase = resolve_alias_ty(&aty, self.alias_bases);
                        let is_buf = self.is_c_value_type(&abase)
                            || matches!(&abase, TypeExpr::Named { name, .. } if name == "Bytes" || name == "Text");
                        if is_buf {
                            if fname == "mut_ptr_of" {
                                if let ExprKind::Ident(vname) = &arg.kind {
                                    let cur = self.load_ident_val(vname)?;
                                    let uniq = self.fresh_tmp();
                                    let dp = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                        uniq, cur
                                    ));
                                    let vslot = self.var_ptrs[vname].clone();
                                    if self.inout_vars.contains(vname) {
                                        let ai = self.fresh_tmp();
                                        let ap = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}\n",
                                            ai, vslot, ap, ai, uniq, ap
                                        ));
                                    } else {
                                        self.code.push_str(&format!(
                                            "  store i64 {}, ptr {}\n",
                                            uniq, vslot
                                        ));
                                    }
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                                        dp, uniq
                                    ));
                                    return Ok(dp);
                                }
                            }
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(arg, &mut temps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let dp = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_cstruct_data_ptr(i64 {})\n",
                                dp, v
                            ));
                            self.flush_temps(&temps);
                            return Ok(dp);
                        }
                        if let ExprKind::Ident(vname) = &arg.kind {
                            if let Some(slot) = self.var_ptrs.get(vname).cloned() {
                                if self.inout_vars.contains(vname) {
                                    let p = self.fresh_tmp();
                                    self.code.push_str(&format!("  {} = load i64, ptr {}\n", p, slot));
                                    return Ok(p);
                                }
                                let p = self.fresh_tmp();
                                self.code.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", p, slot));
                                return Ok(p);
                            }
                        }
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(arg, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.slot_id += 1;
                        let s = format!("%ptrof_{}", self.slot_id);
                        self.entry_allocas.push_str(&format!("  {} = alloca i64\n", s));
                        let p = self.fresh_tmp();
                        self.code.push_str(&format!("  {} = ptrtoint ptr {} to i64\n", p, s));
                        self.emit_mem_store(&p, 0, &v, &abase, false)?;
                        self.flush_temps(&temps);
                        return Ok(p);
                    }
                    if fname == "__ptr_add" && args.len() == 3 {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut t0 = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut t0)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(t0);
                        let mut t1 = Vec::new();
                        let n = self.lower_expr_borrowed(&args[1].value, &mut t1)?;
                        if self.terminated {
                            self.temp_rc_scopes.pop();
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes[tscope].extend(t1);
                        let mut t2 = Vec::new();
                        let sz = self.lower_expr_borrowed(&args[2].value, &mut t2)?;
                        let mut temps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        temps.extend(t2);
                        self.flush_temps(&temps);
                        let off = self.fresh_tmp();
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = mul i64 {}, {}\n  {} = add i64 {}, {}\n",
                            off, n, sz, res, p, off
                        ));
                        return Ok(res);
                    }
                    if (fname == "ptr_read" || fname == "volatile_read") && args.len() == 1 {
                        let pty = self.infer_expr_type(&args[0].value);
                        let elem_ty = self
                            .ptr_pointee_ty(&pty)
                            .unwrap_or_else(|| named_ty("Int64"));
                        let mut temps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let v = self.emit_mem_load(&p, 0, &elem_ty, fname == "volatile_read")?;
                        self.flush_temps(&temps);
                        return Ok(v);
                    }
                    if (fname == "ptr_write" || fname == "volatile_write") && args.len() == 2 {
                        let pty = self.infer_expr_type(&args[0].value);
                        let elem_ty = self
                            .ptr_pointee_ty(&pty)
                            .unwrap_or_else(|| self.infer_expr_type(&args[1].value));
                        let mut ptemps = Vec::new();
                        let p = self.lower_expr_borrowed(&args[0].value, &mut ptemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(ptemps);
                        let mut vtemps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                        let ptemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.emit_mem_store(&p, 0, &v, &elem_ty, fname == "volatile_write")?;
                        self.flush_temps(&vtemps);
                        self.flush_temps(&ptemps);
                        return Ok("0".into());
                    }
                    if fname == "c_fn_ptr" && args.len() == 1 {
                        if let ExprKind::Ident(target) = &args[0].value.kind {
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = ptrtoint ptr @__taut_ccb_{} to i64\n",
                                res,
                                sanitize(target)
                            ));
                            return Ok(res);
                        }
                        return Err("`c_fn_ptr` requires a top-level function identifier".into());
                    }
                    if let Some(ef) = self.extern_fns.get(fname).cloned() {
                        return self.emit_extern_c_call(&ef, args);
                    }
                    if fname == "push" && args.len() == 2 {
                        let xs_ty = self.infer_expr_type(&args[0].value);
                        if let Some((vec_ty, elem_bytes, _)) = self
                            .flat_simd_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_simd_list_info(t)))
                            .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            let mut temps = Vec::new();
                            let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut temps)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let vslot = format!("%fpush_{}", self.slot_id);
                            self.entry_allocas
                                .push_str(&format!("  {} = alloca {}, align 8\n", vslot, vec_ty));
                            let res = self.fresh_tmp();
                            let tag = if elem_bytes == 16 { 17 } else { 18 };
                            self.code.push_str(&format!(
                                "  store {} {}, ptr {}, align 8\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 {}, i64 {}, ptr {})\n",
                                vec_ty, vv, vslot, res, xs, tag, elem_bytes, vslot
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        if self
                            .flat_scalar2_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_scalar2_list_info(t)))
                            .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            let mut temps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v16 = self.fresh_tmp();
                            self.slot_id += 1;
                            let vslot = format!("%fs2push_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", vslot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 20, i64 2, ptr {})\n",
                                v16, vv, v16, vslot, res, xs, vslot
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        if self
                            .flat_scalar4_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_scalar4_list_info(t)))
                            .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            let mut temps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v32 = self.fresh_tmp();
                            self.slot_id += 1;
                            let vslot = format!("%fs4push_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", vslot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @__tn_flat_list_push(i64 {}, i64 19, i64 4, ptr {})\n",
                                v32, vv, v32, vslot, res, xs, vslot
                            ));
                            self.flush_temps(&temps);
                            return Ok(res);
                        }
                        if let Some(pod_lay) = self
                            .flat_pod_record_list_info(&xs_ty)
                            .or_else(|| expected_ty.and_then(|t| self.flat_pod_record_list_info(t)))
                            .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let nfields = pod_lay.fields.len();
                            let elem_bytes = nfields * 8;
                            let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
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
                            self.temp_rc_scopes.push(vec![xs.clone()]);
                            self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                            self.temp_rc_scopes.pop();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @__tn_flat_pod_list_push(i64 {}, i64 {}, ptr {})\n",
                                res, xs, elem_bytes, fptr
                            ));
                            return Ok(res);
                        }
                        let elem_is_rc = self
                            .list_elem_ty(&xs_ty)
                            .is_some_and(|et| self.type_is_rc(&et))
                            || self.expr_produces_rc(&args[1].value);
                        let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(vec![xs.clone()]);
                        let val = if elem_is_rc {
                            self.lower_expr_owned(&args[1].value, None)?
                        } else {
                            let mut temps = Vec::new();
                            let v = self.lower_expr_borrowed(&args[1].value, &mut temps)?;
                            if !self.terminated {
                                self.flush_temps(&temps);
                            }
                            v
                        };
                        self.temp_rc_scopes.pop();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        if elem_is_rc {
                            self.code.push_str(&format!(
                                "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                                xs, RC_MASK_ALL as i64
                            ));
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_list_push(i64 {}, i64 {})\n",
                            res, xs, val
                        ));
                        return Ok(res);
                    }
                    if fname == "list_filled" && args.len() == 2 {
                        if let Some((vec_ty, elem_bytes, _)) = expected_ty
                            .and_then(|t| self.flat_simd_list_info(t))
                            .or_else(|| self.simd_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ctemps);
                            let mut vtemps = Vec::new();
                            let vv = self.lower_simd_vec_reg(&args[1].value, vec_ty, elem_bytes, &mut vtemps)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let islot = format!("%ffill_{}", self.slot_id);
                            self.entry_allocas
                                .push_str(&format!("  {} = alloca {}, align 8\n", islot, vec_ty));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  store {} {}, ptr {}, align 8\n  {} = call i64 @taut_flat_list_filled(i64 {}, i64 {}, ptr {})\n",
                                vec_ty, vv, islot, res, count_v, elem_bytes, islot
                            ));
                            let lf_pos = self.fresh_tmp();
                            let lf_exp = self.fresh_tmp();
                            let lf_nz = self.fresh_tmp();
                            let lf_obj = self.fresh_tmp();
                            let lf_lp = self.fresh_tmp();
                            let lf_len = self.fresh_tmp();
                            let lf_eq = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = icmp sgt i64 {}, 0\n  {} = select i1 {}, i64 {}, i64 0\n  {} = icmp ne i64 {}, 0\n  call void @llvm.assume(i1 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp eq i64 {}, {}\n  call void @llvm.assume(i1 {})\n",
                                lf_pos, count_v,
                                lf_exp, lf_pos, count_v,
                                lf_nz, res,
                                lf_nz,
                                lf_obj, res,
                                lf_lp, lf_obj,
                                lf_len, lf_lp,
                                lf_eq, lf_len, lf_exp,
                                lf_eq
                            ));
                            self.flush_temps(&vtemps);
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        if expected_ty
                            .and_then(|t| self.flat_scalar2_list_info(t))
                            .or_else(|| self.scalar2_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ctemps);
                            let mut vtemps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v16 = self.fresh_tmp();
                            self.slot_id += 1;
                            let islot = format!("%fs2fill_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i16, align 2\n", islot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i16\n  store i16 {}, ptr {}, align 2\n  {} = call i64 @taut_flat_list_filled(i64 {}, i64 2, ptr {})\n",
                                v16, vv, v16, islot, res, count_v, islot
                            ));
                            self.flush_temps(&vtemps);
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        if expected_ty
                            .and_then(|t| self.flat_scalar4_list_info(t))
                            .or_else(|| self.scalar4_elem_info(&self.infer_expr_type(&args[1].value)))
                            .is_some()
                        {
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes.push(ctemps);
                            let mut vtemps = Vec::new();
                            let vv = self.lower_expr_borrowed(&args[1].value, &mut vtemps)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let v32 = self.fresh_tmp();
                            self.slot_id += 1;
                            let islot = format!("%fs4fill_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!("  {} = alloca i32, align 4\n", islot));
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = trunc i64 {} to i32\n  store i32 {}, ptr {}, align 4\n  {} = call i64 @taut_flat_list_filled(i64 {}, i64 4, ptr {})\n",
                                v32, vv, v32, islot, res, count_v, islot
                            ));
                            self.flush_temps(&vtemps);
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        if let Some(pod_lay) = expected_ty
                            .and_then(|t| self.flat_pod_record_list_info(t))
                            .or_else(|| self.pod_record_elem_info(&self.infer_expr_type(&args[1].value)))
                        {
                            let nfields = pod_lay.fields.len();
                            let elem_bytes = nfields * 8;
                            let mut ctemps = Vec::new();
                            let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                            if self.terminated {
                                return Ok("0".into());
                            }
                            self.slot_id += 1;
                            let islot = format!("%fpodfill_{}", self.slot_id);
                            self.entry_allocas.push_str(&format!(
                                "  {} = alloca [{} x i64], align 8\n",
                                islot, nfields
                            ));
                            let fptr = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = getelementptr inbounds [{} x i64], ptr {}, i64 0, i64 0\n",
                                fptr, nfields, islot
                            ));
                            self.temp_rc_scopes.push(ctemps);
                            self.emit_eval_pod_into_fields_ptr(&args[1].value, &fptr, &pod_lay)?;
                            let ctemps = self.temp_rc_scopes.pop().unwrap();
                            if self.terminated {
                                return Ok("0".into());
                            }
                            let res = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = call i64 @taut_flat_pod_list_filled(i64 {}, i64 {}, ptr {})\n",
                                res, count_v, elem_bytes, fptr
                            ));
                            self.flush_temps(&ctemps);
                            return Ok(res);
                        }
                        let elem_is_rc = expected_ty
                            .and_then(|t| self.list_elem_ty(t))
                            .is_some_and(|et| self.type_is_rc(&et))
                            || self.type_is_rc(&self.infer_expr_type(&args[1].value))
                            || self.expr_produces_rc(&args[1].value);
                        let mut ctemps = Vec::new();
                        let count_v = self.lower_expr_borrowed(&args[0].value, &mut ctemps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.temp_rc_scopes.push(ctemps);
                        let mut itemps = Vec::new();
                        let init_v = self.lower_expr_borrowed(&args[1].value, &mut itemps)?;
                        let ctemps = self.temp_rc_scopes.pop().unwrap();
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_list_filled(i64 {}, i64 {}, i64 {})\n",
                            res,
                            count_v,
                            init_v,
                            if elem_is_rc { 1 } else { 0 }
                        ));
                        let lf_pos = self.fresh_tmp();
                        let lf_exp = self.fresh_tmp();
                        let lf_nz = self.fresh_tmp();
                        let lf_obj = self.fresh_tmp();
                        let lf_lp = self.fresh_tmp();
                        let lf_len = self.fresh_tmp();
                        let lf_eq = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = icmp sgt i64 {}, 0\n  {} = select i1 {}, i64 {}, i64 0\n  {} = icmp ne i64 {}, 0\n  call void @llvm.assume(i1 {})\n  {} = inttoptr i64 {} to ptr\n  {} = getelementptr inbounds i8, ptr {}, i64 16\n  {} = load i64, ptr {}, align 8, !tbaa !8\n  {} = icmp eq i64 {}, {}\n  call void @llvm.assume(i1 {})\n",
                            lf_pos, count_v,
                            lf_exp, lf_pos, count_v,
                            lf_nz, res,
                            lf_nz,
                            lf_obj, res,
                            lf_lp, lf_obj,
                            lf_len, lf_lp,
                            lf_eq, lf_len, lf_exp,
                            lf_eq
                        ));
                        self.flush_temps(&itemps);
                        self.flush_temps(&ctemps);
                        return Ok(res);
                    }
                    if fname == "list_pop_shrink" && args.len() == 1 {
                        let xs = self.lower_expr_owned(&args[0].value, expected_ty)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @__tn_list_pop_shrink(i64 {})\n",
                            res, xs
                        ));
                        return Ok(res);
                    }
                    if fname == "__rc_tag" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rc_get_tag(i64 {})\n",
                            res, v
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "panic" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let msg = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let file_s = self.source_file_for_span(expr.span);
                        let file_p = self.emit_cstr_ptr_i64(&file_s);
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_rt_panic(i64 {}, i64 {}, i64 {})\n",
                            res, msg, file_p, expr.span.line
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "yield_val" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let v = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        self.flush_temps(&temps);
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_yield_create(i64 {})\n",
                            res, v
                        ));
                        return Ok(res);
                    }
                    if fname == "block_on" && args.len() == 1 {
                        let f = self.lower_expr_owned(&args[0].value, None)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_block_on(i64 {})\n",
                            res, f
                        ));
                        return Ok(res);
                    }
                    if fname == "async_task" && args.len() == 1 {
                        return self.lower_expr_owned(&args[0].value, None);
                    }
                    if fname == "future_poll" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let rdy = self.fresh_tmp();
                        let cmp = self.fresh_tmp();
                        let out = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_poll_frame(i64 {})\n  {} = icmp ne i64 {}, 0\n  {} = zext i1 {} to i64\n",
                            rdy, fut, cmp, rdy, out, cmp
                        ));
                        self.flush_temps(&temps);
                        return Ok(out);
                    }
                    if fname == "future_result" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let res = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_take_result(i64 {})\n",
                            res, fut
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if fname == "future_wait_hint" && args.len() == 1 {
                        let mut temps = Vec::new();
                        let fut = self.lower_expr_borrowed(&args[0].value, &mut temps)?;
                        if self.terminated {
                            return Ok("0".into());
                        }
                        let hint = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = call i64 @taut_async_wait_hint(i64 {})\n",
                            hint, fut
                        ));
                        self.flush_temps(&temps);
                        return Ok(hint);
                    }
                    if let Some(&csym) = self.syscall_map.get(fname) {
                        let tscope = self.temp_rc_scopes.len();
                        self.temp_rc_scopes.push(Vec::new());
                        let mut avals = Vec::new();
                        for a in args {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                        let temps = self.temp_rc_scopes.pop().unwrap();
                        let res = self.fresh_tmp();
                        let target_sym = match csym {
                            "taut_byte_at" => "__tn_byte_at",
                            "taut_buf_push_byte" => "__tn_buf_push_byte",
                            "taut_buf_push_str" => "__tn_buf_push_str",
                            "taut_buf_push_slice" => "__tn_buf_push_slice",
                            "taut_bytes_get" => "__tn_bytes_get",
                            "taut_bytes_len" => "__tn_bytes_len",
                            _ => csym,
                        };
                        self.code.push_str(&format!(
                            "  {} = call i64 @{}({})\n",
                            res,
                            target_sym,
                            avals.join(", ")
                        ));
                        self.flush_temps(&temps);
                        return Ok(res);
                    }
                    if let Some(&tag) = self.enum_tags.get(fname) {
                        if !self.fn_metas.contains_key(fname) {
                            let mut ptys = self
                                .enum_variants
                                .get(fname)
                                .map(|vl| vl.payload_tys.clone())
                                .unwrap_or_default();
                            if ptys.is_empty() {
                                if let Some(exp) = expected_ty {
                                    let resolved = resolve_alias_ty(exp, self.alias_bases);
                                    if let TypeExpr::Named { name: tn, args: targs, .. } = resolved {
                                        if fname == "Some" && tn == "Option" && !targs.is_empty() {
                                            ptys.push(targs[0].clone());
                                        } else if fname == "Ok" && tn == "Result" && !targs.is_empty() {
                                            ptys.push(targs[0].clone());
                                        } else if fname == "Err" && tn == "Result" && targs.len() >= 2 {
                                            ptys.push(targs[1].clone());
                                        }
                                    }
                                }
                            }
                            return self.lower_enum_ctor(tag, &ptys, args);
                        }
                    }

                    // Unboxed `Option[Scalar]` method fusion:
                    // `f(...).unwrap_or(def)`, `f(...).is_some()`, `f(...).is_none()` where:
                    //   1. `fname` is proven from its resolved `FnDecl` AST body in `opt_unboxed_methods`
                    //      (never matched by symbol name alone, so user-defined overrides are respected), and
                    //   2. `f` is in `opt_unboxed_fns` -> call `@taut_fn.<f>.opt_unboxed -> { i1, i64 }`
                    //      directly with ZERO heap allocation and ZERO RC traffic!
                    if let Some(opt_kind) = self.opt_unboxed_methods.get(fname).copied() {
                        let expected_arity = match opt_kind {
                            OptUnboxedMethodKind::IsSome | OptUnboxedMethodKind::IsNone => 1,
                            OptUnboxedMethodKind::UnwrapOr => 2,
                        };
                        if args.len() == expected_arity {
                            if let ExprKind::Call {
                                callee: inner_callee,
                                args: inner_args,
                            } = &args[0].value.kind
                            {
                                if let ExprKind::Ident(inner_fn) = &inner_callee.kind {
                                    if self.opt_unboxed_fns.contains(inner_fn) {
                                        let opt = self.emit_direct_call_common(
                                            inner_fn,
                                            inner_args,
                                            DirectCallMode::OptUnboxed,
                                        )?;
                                        if self.terminated {
                                            return Ok("0".into());
                                        }
                                        let is_some = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = extractvalue {{ i1, i64 }} {}, 0\n",
                                            is_some, opt
                                        ));
                                        match opt_kind {
                                            OptUnboxedMethodKind::UnwrapOr => {
                                                let payload = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = extractvalue {{ i1, i64 }} {}, 1\n",
                                                    payload, opt
                                                ));
                                                let mut dtemps = Vec::new();
                                                let def_v = self
                                                    .lower_expr_borrowed(&args[1].value, &mut dtemps)?;
                                                if !self.terminated {
                                                    self.flush_temps(&dtemps);
                                                }
                                                if self.terminated {
                                                    return Ok("0".into());
                                                }
                                                let res = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = select i1 {}, i64 {}, i64 {}\n",
                                                    res, is_some, payload, def_v
                                                ));
                                                return Ok(res);
                                            }
                                            OptUnboxedMethodKind::IsSome => {
                                                let res = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = zext i1 {} to i64\n",
                                                    res, is_some
                                                ));
                                                return Ok(res);
                                            }
                                            OptUnboxedMethodKind::IsNone => {
                                                let not_some = self.fresh_tmp();
                                                let res = self.fresh_tmp();
                                                self.code.push_str(&format!(
                                                    "  {} = xor i1 {}, true\n  {} = zext i1 {} to i64\n",
                                                    not_some, is_some, res, not_some
                                                ));
                                                return Ok(res);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let meta = self.fn_metas.get(fname).cloned();
                    let tscope = self.temp_rc_scopes.len();
                    self.temp_rc_scopes.push(Vec::new());
                    let mut avals = Vec::new();
                    let mut writebacks: Vec<(String, String)> = Vec::new();
                    let mut field_writebacks: Vec<(String, usize, String)> = Vec::new();
                    for (idx, a) in args.iter().enumerate() {
                        let is_inout = meta
                            .as_ref()
                            .and_then(|m| m.params_inout.get(idx).copied())
                            .unwrap_or(false);
                        let pty = meta.as_ref().and_then(|m| m.param_tys.get(idx));
                        if is_inout {
                            match &a.value.kind {
                                ExprKind::Ident(vn) => {
                                    let cur = self.load_ident_val(vn)?;
                                    self.emit_assume_unique_for_var(vn, &cur);
                                    self.slot_id += 1;
                                    let tmp_slot = format!("%io_{}_{}", self.slot_id, idx);
                                    self.entry_allocas
                                        .push_str(&format!("  {} = alloca i64, align 8\n", tmp_slot));
                                    let addr_i = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  store i64 {}, ptr {}, align 8, !tbaa !14\n  {} = ptrtoint ptr {} to i64\n",
                                        cur, tmp_slot, addr_i, tmp_slot
                                    ));
                                    avals.push(format!("i64 {}", addr_i));
                                    writebacks.push((vn.clone(), tmp_slot));
                                }
                                ExprKind::Field { target: obj, field }
                                    if matches!(&obj.kind, ExprKind::Ident(_)) =>
                                {
                                    let ExprKind::Ident(vn) = &obj.kind else {
                                        unreachable!()
                                    };
                                    let (fidx, _) = self.resolve_field_layout(obj, field)?;
                                    let cur_obj = self.load_ident_val(vn)?;
                                    let uniq_obj = if self.always_unique_vars.contains(vn)
                                        || self.cur_stack_promotable.contains(vn)
                                    {
                                        cur_obj
                                    } else {
                                        let u = self.fresh_tmp();
                                        self.code.push_str(&format!(
                                            "  {} = call i64 @__tn_rc_ensure_unique(i64 {})\n",
                                            u, cur_obj
                                        ));
                                        let vslot = self.var_ptrs[vn].clone();
                                        if self.inout_vars.contains(vn) {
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
                                    let cur_fv = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  {} = call i64 @__tn_slot_get(i64 {}, i64 {})\n",
                                        cur_fv, uniq_obj, fidx
                                    ));
                                    self.slot_id += 1;
                                    let tmp_slot = format!("%iof_{}_{}", self.slot_id, idx);
                                    self.entry_allocas
                                        .push_str(&format!("  {} = alloca i64, align 8\n", tmp_slot));
                                    let addr_i = self.fresh_tmp();
                                    self.code.push_str(&format!(
                                        "  store i64 {}, ptr {}, align 8, !tbaa !14\n  {} = ptrtoint ptr {} to i64\n",
                                        cur_fv, tmp_slot, addr_i, tmp_slot
                                    ));
                                    avals.push(format!("i64 {}", addr_i));
                                    field_writebacks.push((uniq_obj, fidx, tmp_slot));
                                }
                                _ => {
                                    self.temp_rc_scopes.pop();
                                    return Err("inout arg must be variable or record field".into());
                                }
                            }
                        } else if matches!(&a.value.kind, ExprKind::List(es) if es.is_empty())
                            && pty.is_some()
                        {
                            let lv = self.lower_expr_owned(&a.value, pty)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].push(lv.clone());
                            avals.push(format!("i64 {}", lv));
                        } else {
                            let mut atemps = Vec::new();
                            let av = self.lower_expr_borrowed(&a.value, &mut atemps)?;
                            if self.terminated {
                                self.temp_rc_scopes.pop();
                                return Ok("0".into());
                            }
                            self.temp_rc_scopes[tscope].extend(atemps);
                            avals.push(format!("i64 {}", av));
                        }
                    }
                    let temps = self.temp_rc_scopes.pop().unwrap();
                    let res = self.fresh_tmp();
                    self.code.push_str(&format!(
                        "  {} = call i64 @taut_fn_{}({})\n",
                        res,
                        sanitize(fname),
                        avals.join(", ")
                    ));
                    self.flush_temps(&temps);
                    for (vn, tmp_slot) in writebacks {
                        let updated = self.fresh_tmp();
                        let vslot = self.var_ptrs[&vn].clone();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}, align 8, !tbaa !14\n",
                            updated, tmp_slot
                        ));
                        if self.inout_vars.contains(&vn) {
                            let ai = self.fresh_tmp();
                            let ap = self.fresh_tmp();
                            self.code.push_str(&format!(
                                "  {} = load i64, ptr {}\n  {} = inttoptr i64 {} to ptr\n  store i64 {}, ptr {}, align 8, !tbaa !14\n",
                                ai, vslot, ap, ai, updated, ap
                            ));
                        } else {
                            self.code
                                .push_str(&format!("  store i64 {}, ptr {}\n", updated, vslot));
                        }
                    }
                    for (uniq_obj, fidx, tmp_slot) in field_writebacks {
                        let updated = self.fresh_tmp();
                        self.code.push_str(&format!(
                            "  {} = load i64, ptr {}, align 8, !tbaa !14\n  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                            updated, tmp_slot, uniq_obj, fidx, updated
                        ));
                    }
                    Ok(res)
                }
                _ => Err("unsupported call target in LLVM codegen".into()),
            },
            _ => Ok("0".into()),
        }
    }

    pub(super) fn lower_enum_ctor(
        &mut self,
        tag: i64,
        payload_tys: &[TypeExpr],
        args: &[CallArg],
    ) -> Result<String, String> {
        if args.is_empty() {
            return Ok(self.emit_unit_enum_const(tag));
        }
        let o = self.fresh_tmp();
        let mut rc_mask = 0u64;
        let mut rc_indices: Vec<usize> = Vec::new();
        for (i, a) in args.iter().enumerate() {
            let pty = payload_tys.get(i);
            let is_rc = pty.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(&a.value);
            if is_rc {
                rc_indices.push(i);
                if i < 64 {
                    rc_mask |= 1u64 << i;
                }
            }
        }
        if rc_indices.iter().any(|&i| i >= 64) {
            let num_words = args.len().div_ceil(64).max(1);
            let mut words = vec![0u64; num_words];
            for idx in rc_indices {
                words[idx >> 6] |= 1u64 << (idx & 63);
            }
            let gname = self.intern_rcmask_global(&words);
            let bm_ptr = self.fresh_tmp();
            self.code.push_str(&format!(
                "  {} = ptrtoint ptr @{} to i64\n  {} = call i64 @taut_rc_alloc_overflow(i64 {}, i64 {}, i64 {})\n",
                bm_ptr,
                gname,
                o,
                tag,
                args.len(),
                bm_ptr
            ));
        } else {
            self.code.push_str(&format!(
                "  {} = call i64 @taut_rc_alloc(i64 {}, i64 {})\n",
                o,
                tag,
                args.len()
            ));
            if rc_mask != 0 {
                self.code.push_str(&format!(
                    "  call void @__tn_rc_set_rc_mask(i64 {}, i64 {})\n",
                    o, rc_mask as i64
                ));
            }
        }
        self.temp_rc_scopes.push(vec![o.clone()]);
        for (i, a) in args.iter().enumerate() {
            let pty = payload_tys.get(i);
            let is_rc = pty.is_some_and(|t| self.type_is_rc(t)) || self.expr_produces_rc(&a.value);
            let av = if is_rc {
                self.lower_expr_owned(&a.value, pty)?
            } else {
                let mut temps = Vec::new();
                let v = self.lower_expr_borrowed(&a.value, &mut temps)?;
                if !self.terminated {
                    self.flush_temps(&temps);
                }
                v
            };
            if self.terminated {
                self.temp_rc_scopes.pop();
                return Ok("0".into());
            }
            self.code.push_str(&format!(
                "  call void @__tn_slot_set_prim(i64 {}, i64 {}, i64 {})\n",
                o, i, av
            ));
        }
        self.temp_rc_scopes.pop();
        Ok(o)
    }
}
